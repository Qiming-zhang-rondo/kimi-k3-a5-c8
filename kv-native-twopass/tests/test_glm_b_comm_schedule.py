"""Host-only tests of the B schedules. No HCCL, device kernel or timing."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Barrier
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
import glm_b_overlap as overlap

try:
    import torch
except ImportError:
    torch = None


# Width-preserving row fingerprints, not a simulation of C4 quantization.
def fingerprints(kv, rope):
    return torch.cat((kv[:, :256].to(torch.uint8), rope.view(torch.uint8),
                      kv[:, -16:].to(torch.uint8)), dim=-1)


ORDERS = {
    "Bcomm": "hot wait-hot pack cold wait-cold store read commit",
    "Bhide": "hot pack wait-hot cold store read wait-cold commit",
    "Bone": "hot wait-hot store pack read commit",
}


@unittest.skipUnless(torch is not None, "CPU torch required")
class BCommunicationTests(unittest.TestCase):
    def exercise(self, world, kind, rope_dim):
        rows = 4 // world
        full = (torch.arange(4 * 576).reshape(4, 576) % 239).to(torch.bfloat16)
        if not rope_dim:
            full[:, 512:].zero_()
        expected = fingerprints(full[:, :512], full[:, 512:].contiguous())
        group = object()
        # A gather has no side effects until wait(), and each rank can send
        # only its actual local shard. A missing participant fails the test.
        ready = {key: Barrier(world, timeout=4) for key in ("hot", "cold")}
        sent = {key: [None] * world for key in ready}
        t = NS(empty=torch.empty, cat=torch.cat, bfloat16=torch.bfloat16, uint8=torch.uint8,
               npu=NS(current_stream=lambda: NS(npu_stream=7)))

        def run(rank):
            trace = []
            own = slice(rank * rows, (rank + 1) * rows)
            local = torch.full_like(full, float("nan"))
            local[own] = full[own]
            kv, rope = local[:, :512].contiguous(), local[:, 512:].contiguous()
            dst = torch.full_like(expected, 0xa5)

            def gather(result, shard, *, group, async_op):
                self.assertIs(group, team.group)
                self.assertTrue(async_op)
                key = "hot" if shard.dtype == torch.bfloat16 else "cold"
                trace.append(key)
                target = full if key == "hot" else expected
                self.assertEqual(result.shape, target.shape)
                self.assertEqual(result.dtype, target.dtype)
                self.assertTrue(shard.is_contiguous())
                self.assertTrue(torch.equal(shard, target[own]))
                self.assertIsNone(sent[key][rank])
                sent[key][rank] = shard.clone()

                def wait():
                    trace.append("wait-" + key)
                    ready[key].wait()
                    self.assertTrue(torch.equal(shard, sent[key][rank]))
                    result.copy_(torch.cat(sent[key]))

                return NS(wait=wait)

            def pack(x, r, *, out):
                trace.append("pack")
                source = full if kind == "Bone" else full[own]
                self.assertTrue(x.is_contiguous() and r.is_contiguous())
                self.assertTrue(torch.equal(x, source[:, :512]))
                self.assertTrue(torch.equal(r, source[:, 512:]))
                out.copy_(fingerprints(x, r))

            def store(stream, args, size):
                trace.append("store")
                self.assertEqual((stream, size), (7, 8))
                self.assertEqual(args[0], reader.hot4.data_ptr())
                self.assertEqual(args[1], args[0] + 1024)
                self.assertTrue(torch.equal(reader.hot4, full))
                buffers["hot"][0, -4:].copy_(reader.hot4[:, :512])
                buffers["hot_rope"][0, -4:].copy_(reader.hot4[:, 512:])
                return 0

            def read():
                trace.append("read")
                self.assertTrue((dst == 0xa5).all().item())
                if kind == "Bhide":
                    self.assertTrue((reader.cold4 == 0xa5).all().item())
                return result

            def commit(value):
                trace.append("commit")
                self.assertTrue(torch.equal(value, expected))
                dst.copy_(value)

            result = object()
            team = NS(group=group, dist=NS(all_gather_into_tensor=gather), world=world, rank=rank)
            library = NS(lib=NS(GlmBStoreGathered=Mock(side_effect=store)))
            tail = torch.arange(4)
            buffers = {name: tail for name in ("hot", "hot_rope", "tags", "epoch_tags")}
            buffers["hot"] = torch.zeros((1, 256, 512), dtype=torch.bfloat16)
            buffers["hot_rope"] = torch.zeros((1, 256, 64), dtype=torch.bfloat16)
            variant = NS(_current=(kv, rope, tail, tail), _packer=NS(cold=pack),
                         buffers=buffers, dst=NS(copy_=commit))
            reader = overlap.BReader(t, library, variant, 2, 1., kind, team)
            reader.read = read
            reader.poison()
            self.assertIs(reader.pipeline(), result)
            self.assertTrue(torch.equal(dst, expected))
            self.assertEqual(trace, ORDERS[kind].split())
            sizes = [4608] if kind == "Bone" else [4608, 1600]
            self.assertEqual(reader.details["gathered_output_bytes"], sizes)

        def init(self, t, *args):
            self.t = t

        with patch.object(overlap.Reader, "__init__", init), \
                patch.object(overlap, "check_tail", lambda t, v: v.dst), \
                ThreadPoolExecutor(max_workers=world) as pool:
            list(pool.map(run, range(world)))

    def test_rank_order_waits_and_commit(self):
        for kind in ORDERS:
            for world in (2, 4):
                for rope in (0, 64):
                    with self.subTest(kind=kind, world=world, rope=rope):
                        self.exercise(world, kind, rope)


if __name__ == "__main__":
    unittest.main()
