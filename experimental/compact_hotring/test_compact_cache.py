"""Host-only source/ownership oracle; not BF16 rounding or A5 performance.

Attention uses the SAME arbitrary cold inputs in both references. It does not
simulate MXFP4 quantization or claim model accuracy from synthetic activations.
"""
from dataclasses import replace
import math
import unittest

from compact_cache import CacheFault, Chunk, CompactCache, MemoryPlan, Row


def rows(start, end, offset=0.):
    return tuple(Row(pos,
        tuple(math.sin(.013 * (pos + 1) * (d + 1)) + offset for d in range(512)),
        tuple(math.cos(.019 * (pos + 1) * (d + 1)) for d in range(64)))
        for pos in range(start, end))


def fill(cache, rid, start, end):
    data = rows(start, end)
    for layer in cache.layers:
        ticket = cache.stage_layer(0, layer, {rid: Chunk(start, end, data)}, generation=(start, end))
        cache.finish_layer(ticket)
    return data


def attend(q, qr, selected):
    scores = [(sum(a*b for a, b in zip(q, row.latent)) +
               sum(a*b for a, b in zip(qr, row.rope))) / 24 for row in selected]
    maximum = max(scores)
    weights = [math.exp(score-maximum) for score in scores]
    total = sum(weights)
    return tuple(sum(weight * row.latent[d] for weight, row in zip(weights, selected)) / total
                 for d in range(512))


class LargeRingOracle:
    """Independent old write-whole-chunk/read-whole-chunk address behavior."""
    def __init__(self, max_query):
        self.capacity = ((128 + max_query - 1 + 127) // 128) * 128
        self.memory = {}

    def write(self, rid, values):
        for row in values:
            self.memory[(rid, row.position % self.capacity)] = row

    def hot(self, rid, position):
        row = self.memory[(rid, position % self.capacity)]
        if row.position != position:
            raise AssertionError("Large-ring baseline was undersized")
        return row


class CompactCacheTests(unittest.TestCase):
    def make(self, *, requests=2, layers=2, tokens=512, lanes=1):
        return CompactCache(MemoryPlan(requests, layers, tokens, lanes=lanes),
            tuple("layer"+str(i) for i in range(layers)))

    def test_global_memory_budget_not_requests_times_chunk(self):
        plan = MemoryPlan(32, 80, 32000)
        sizes = plan.payload_bytes()
        self.assertEqual(sizes["history"] / 2**20, 365)
        self.assertEqual(sizes["candidates"] / 2**20, 11.40625)
        self.assertEqual(sizes["workspace"] / 2**20, 35.15625)
        self.assertEqual(sizes["core_total"] / 2**20, 411.5625)
        self.assertEqual(plan.legacy_ring_bytes(32000) / 2**30, 89.4677734375)
        self.assertEqual(MemoryPlan(64, 80, 32000).payload_bytes()["workspace"], sizes["workspace"])

    def test_long_unequal_chunks_match_large_ring_attention_for_early_and_late_queries(self):
        cache = self.make()
        cache.acquire("a");cache.acquire("b")
        old_a = fill(cache, "a", 0, 300)
        old_b = fill(cache, "b", 0, 140)
        new_a, new_b = rows(300, 557), rows(140, 147, offset=.2)
        oracle = LargeRingOracle(257)
        oracle.write("a", old_a[-128:]);oracle.write("b", old_b[-128:])
        oracle.write("a", new_a);oracle.write("b", new_b)
        chunks = {"a": Chunk(300, 557, new_a), "b": Chunk(140, 147, new_b)}
        ticket = cache.stage_layer(0, "layer0", chunks, generation=2)
        for rid, positions in (("a", (300, 301, 428, 556)), ("b", (140, 146))):
            for qpos in positions:
                selected = (0, qpos-128, qpos-127, qpos-1, qpos)
                current_row = ticket.rows[(rid, qpos)]
                compact_rows, baseline_rows = [], []
                for k in selected:
                    kind, value = cache.select(ticket, rid, qpos, k)
                    # Fixed arbitrary dequantized cold values, identical for
                    # both paths; no quantizer is being tested here.
                    cold = Row(k, tuple(.1 + d*.0001 for d in range(512)), (0.,)*64)
                    compact_rows.append(cold if kind == "cold" else value)
                    baseline_rows.append(cold if k < qpos-127 else oracle.hot(rid, k))
                actual = attend(current_row.latent, current_row.rope, compact_rows)
                expected = attend(current_row.latent, current_row.rope, baseline_rows)
                self.assertEqual(actual, expected)
        cache.finish_layer(ticket)

    def test_history_is_frozen_until_reader_completion(self):
        cache = self.make(layers=1)
        cache.acquire("a");fill(cache, "a", 0, 200)
        old = cache.export_tail("a")
        ticket = cache.stage_layer(0, "layer0", {"a":Chunk(200, 457, rows(200, 457))}, generation=2)
        self.assertEqual(cache.select(ticket, "a", 200, 73)[1], old.layers["layer0"][1])
        with self.assertRaisesRegex(CacheFault, "active readers"):
            cache.export_tail("a")
        cache.finish_layer(ticket)
        self.assertEqual(cache.export_tail("a").end, 457)

    def test_speculative_reject_and_partial_accept_do_not_pollute_committed_history(self):
        cache = self.make()
        cache.acquire("a");fill(cache, "a", 0, 128)
        before = cache.export_tail("a")
        for layer in cache.layers:
            ticket = cache.stage_layer(0, layer, {"a":Chunk(128,132,rows(128,132,7.))},
                generation="spec", speculative=True)
            cache.finish_layer(ticket)
        with self.assertRaisesRegex(CacheFault, "Unresolved"):
            cache.export_tail("a")
        with self.assertRaisesRegex(CacheFault, "exact-generation"):
            cache.resolve_speculation("a",generation="old",materialized_end=130,accepted_positions=(128,129))
        cache.resolve_speculation("a",generation="spec",materialized_end=130,accepted_positions=(128,129))
        after = cache.export_tail("a")
        self.assertEqual((after.start, after.end),(2,130))
        self.assertEqual(after.layers["layer0"][:-2],before.layers["layer0"][2:])
        self.assertEqual(after.layers["layer0"][-1].latent,rows(129,130,7.)[0].latent)
        self.assertFalse(cache.candidates)

    def test_recomputed_overlap_can_be_rejected_without_overwriting_committed_version(self):
        cache = self.make(layers=1)
        cache.acquire("a");fill(cache,"a",0,128)
        before=cache.export_tail("a")
        ticket=cache.stage_layer(0,"layer0",{"a":Chunk(127,131,rows(127,131,100.))},
            generation="overlap",speculative=True)
        self.assertEqual(cache.select(ticket,"a",127,127)[0],"current")
        cache.finish_layer(ticket)
        cache.resolve_speculation("a",generation="overlap",materialized_end=128,accepted_positions=())
        self.assertEqual(cache.export_tail("a"),before)

    def test_bonus_output_without_materialized_kv_is_rejected(self):
        cache=self.make(layers=1)
        cache.acquire("a");fill(cache,"a",0,128)
        ticket=cache.stage_layer(0,"layer0",{"a":Chunk(128,132,rows(128,132))},generation=1,speculative=True)
        cache.finish_layer(ticket)
        with self.assertRaisesRegex(CacheFault,"KV was materialized"):
            cache.resolve_speculation("a",generation=1,materialized_end=133,accepted_positions=range(128,133))
        self.assertTrue(cache.candidates)

    def test_missing_current_row_must_not_fall_back_to_an_old_version(self):
        cache=self.make(layers=1)
        cache.acquire("a");fill(cache,"a",0,128)
        ticket=cache.stage_layer(0,"layer0",{"a":Chunk(127,129,rows(128,129))},generation=2)
        with self.assertRaisesRegex(CacheFault,"Missing current-step KV"):
            cache.select(ticket,"a",128,127)

    def test_epoch_reuse_rejects_stale_history(self):
        cache=self.make(requests=1,layers=1)
        first=cache.acquire("old");fill(cache,"old",0,10)
        stale=cache.history["layer0"][(first.bank,0)]
        cache.release("old")
        new=cache.acquire("new")
        self.assertEqual(new.bank,first.bank);self.assertGreater(new.epoch,first.epoch)
        fill(cache,"new",0,1)
        # Inject a stale physical row at a legitimately committed position;
        # admission correctness must not replace the independent tag check.
        cache.history["layer0"][(new.bank,0)]=stale
        ticket=cache.stage_layer(0,"layer0",{"new":Chunk(1,2,rows(1,2))},generation=2)
        with self.assertRaisesRegex(CacheFault,"committed BF16 history"):
            cache.select(ticket,"new",1,0)

    def test_nonzero_birth_cannot_skip_true_bf16_restore(self):
        cache=self.make(layers=1)
        cache.acquire("apc")
        with self.assertRaisesRegex(CacheFault,"real BF16 history import"):
            cache.stage_layer(0,"layer0",{"apc":Chunk(4096,4097,rows(4096,4097))},generation=1)
        self.assertEqual(cache.workspace,{})
        self.assertEqual(cache.ends["layer0"]["apc"],0)

    def test_missing_row_cannot_partially_commit_another_request_or_materialized_end(self):
        cache=self.make(layers=1)
        cache.acquire("a");cache.acquire("b")
        ticket=cache.stage_layer(0,"layer0",{
            "a":Chunk(0,2,rows(0,2)), "b":Chunk(0,2,rows(1,2))},generation=1)
        with self.assertRaisesRegex(CacheFault,"missing current KV rows"):
            cache.finish_layer(ticket)
        self.assertTrue(ticket.active)
        self.assertEqual(cache.ends["layer0"],{"a":0,"b":0})
        self.assertEqual(cache.history["layer0"],{})

    def test_pd_apc_import_rebinds_local_bank_epoch_and_exact_prefix_boundary(self):
        source=self.make(requests=1)
        source.acquire("p");fill(source,"p",0,258)
        snapshot=source.export_tail("p")
        destination=self.make(requests=2)
        destination.acquire("busy")
        first=destination.acquire("temporary");destination.release("temporary")
        lease=destination.acquire("d")
        self.assertNotEqual(lease.bank,source.requests["p"].bank)
        self.assertGreater(lease.epoch,first.epoch)
        destination.import_tail("d",snapshot)
        ticket=destination.stage_layer(0,"layer0",{"d":Chunk(258,259,rows(258,259))},generation=1)
        kind,row=destination.select(ticket,"d",258,131)
        self.assertEqual(kind,"history");self.assertEqual(row.epoch,lease.epoch)
        self.assertEqual(row.latent,snapshot.layers["layer0"][1].latent)

    def test_workspace_cannot_be_reused_before_reader_completion(self):
        cache=self.make()
        cache.acquire("a")
        chunk={"a":Chunk(0,1,rows(0,1))}
        ticket=cache.stage_layer(0,"layer0",chunk,generation=1)
        with self.assertRaisesRegex(CacheFault,"workspace still in use"):
            cache.stage_layer(0,"layer1",chunk,generation=1)
        with self.assertRaisesRegex(CacheFault,"active readers"):
            cache.release("a")
        cache.finish_layer(ticket)
        cache.stage_layer(0,"layer1",chunk,generation=1)
        with self.assertRaisesRegex(CacheFault,"released or reused"):
            cache.select(ticket,"a",0,0)

    def test_global_batch_budget_and_unreserved_lane_fail_before_mutation(self):
        cache=self.make(tokens=12,lanes=2)
        cache.acquire("a");cache.acquire("b")
        chunks={rid:Chunk(0,8,rows(0,8)) for rid in ("a","b")}
        with self.assertRaisesRegex(CacheFault,"GLOBAL"):
            cache.stage_layer(0,"layer0",chunks,generation=1)
        with self.assertRaisesRegex(CacheFault,"pre-reserved"):
            cache.stage_layer(2,"layer0",{"a":chunks["a"]},generation=1)
        self.assertEqual(cache.workspace,{})

    def test_export_rejects_partial_layer_progress_and_bad_source_tags(self):
        cache=self.make()
        cache.acquire("a")
        ticket=cache.stage_layer(0,"layer0",{"a":Chunk(0,8,rows(0,8))},generation=1)
        cache.finish_layer(ticket)
        with self.assertRaisesRegex(CacheFault,"same export boundary"):
            cache.export_tail("a")
        ticket=cache.stage_layer(0,"layer1",{"a":Chunk(0,8,rows(0,8))},generation=1)
        cache.finish_layer(ticket)
        snapshot=cache.export_tail("a")
        broken=replace(snapshot,layers={**snapshot.layers,"layer0":tuple(
            replace(row,epoch=99) for row in snapshot.layers["layer0"])})
        cache.acquire("b")
        with self.assertRaisesRegex(CacheFault,"source position/epoch"):
            cache.import_tail("b",broken)
        self.assertTrue(all(cache.ends[layer]["b"]==0 for layer in cache.layers))


if __name__=="__main__":unittest.main()
