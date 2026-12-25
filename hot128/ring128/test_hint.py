"""CPU regression for the staged P overlay's real scheduler, APC worker and sidecars."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


class Done:
    @staticmethod
    def wait():
        pass

    @staticmethod
    def query():
        return True


class CPUBackend:
    """Use the worker's normal Torch copy/import path, with synchronous CPU receipts."""
    outside_capture = staticmethod(lambda: None)
    record_restore = staticmethod(Done)
    read_valid = staticmethod(bool)

    @staticmethod
    def validate(slot, snapshot):
        pos = torch.arange(snapshot.start, snapshot.end)
        ok = all(torch.equal(x.position_tags, pos) and
                 torch.all(x.epoch_tags == snapshot.source_epoch).item()
                 for x in snapshot.layers.values())
        return Done(), ok


class AttentionSpec:
    prefix_cacheable = True


def run(root):
    root = root.resolve()
    fw, mx = root / 'framework_integration', root / 'mx-stage/mx'
    for name in ('shared_prefill.py', 'serving_state.py', 'prefix_worker.py', 'prefix_scheduler.py'):
        assert (fw / 'sfa_recent128' / name).read_bytes() == (mx / 'sfa_recent128' / name).read_bytes(), name
    sys.path.insert(0, str(mx))
    from sfa_recent128.pd_connector import LEGACY_MODULE
    from sfa_recent128.prefix_catalog import Capture, Restore
    from sfa_recent128.prefix_scheduler import PrefixController
    from sfa_recent128.prefix_worker import PrefixWorker
    from sfa_recent128.serving_state import ServingState
    from sfa_recent128.shared_prefill import SharedPrefill, fields, enabled
    import ctypes
    from sfa_recent128 import native_writer as nw
    nw._input_metadata=lambda x,d,_:(x.shape,x.stride(),str(x.dtype),'cpu',
                                          x.shape[0],x.stride(0),x.stride(1))
    dll=ctypes.CDLL(str(root/'libcpu.so'))
    assert enabled() and Path(sys.modules[SharedPrefill.__module__].__file__).resolve().is_relative_to(mx)
    cfg = NS(additional_config={'sfa_recent128':dict(window=128, max_query_chunk=1024,
             execution='serving', reader='single_pass', single_pass_kernel='batched_kv_split4',
             prefix_cache_slots=2, diagnostics_path='.', library_dir='.', source_root='.')},
             model_config=NS(enforce_eager=True), scheduler_config=NS(max_num_seqs=32),
             speculative_config=NS(num_speculative_tokens=3), parallel_config=NS(tensor_parallel_size=1))

    # Supply the native manager's C4 hits and block hashes. All clipping, miss
    # hints, generation allocation, worker receipts and reservations are real.
    def controller():
        legacy = type('MooncakeConnector', (), {'__module__': LEGACY_MODULE})()
        legacy.connector_scheduler = NS()
        pool = NS(hash_block_size=128, _remove_cached_block_hashes=lambda b: [b], reset_prefix_cache=lambda: True)
        manager = NS(block_pool=pool, kv_cache_config=NS(kv_cache_groups=[NS(kv_cache_spec=AttentionSpec())]),
            coordinator=NS(single_type_managers=[NS(block_size=128)]), empty_kv_cache_blocks=(),
            truncate_computed_blocks=lambda blocks, end: blocks[:end//128],
            get_computed_blocks=lambda r: (r.block_hashes[:r.hit//128], r.hit, r.hit),
            get_computed_blocks_for_connector=lambda r: (r.block_hashes[:r.hit//128], r.hit, r.hit, False))
        scheduler = NS(connector=legacy, vllm_config=cfg, kv_cache_manager=manager, requests={})
        return PrefixController(scheduler, hash_extractor=lambda b: b)

    def request(c, rid, native, prompt):
        req = NS(request_id=rid, num_prompt_tokens=prompt, hit=native,
                 block_hashes=[('hash%d'%i).encode() for i in range(9)])
        c.scheduler.requests[rid] = req
        return c.manager.get_computed_blocks(req)[1]

    def schedule(c, rid, start, count):
        return c.after_schedule(NS(kv_connector_metadata=NS(), num_scheduled_tokens={rid:count},
                   scheduled_new_reqs=[NS(req_id=rid, num_computed_tokens=start)]))

    def scenario(corrupt=False):
        c = controller()
        state = ServingState(request_pool_size=32, max_tokens=32000, max_query_per_request=1024,
                             device=torch.device('cpu'), torch_module=torch, prefix_cache_slots=2, fused_routes=False)
        # Real native capture + commit bodies, with bounded CPU DMA harness.
        shared = state.shared_prefill = SharedPrefill(state, cfg, dll=dll)
        shared.stream = lambda: NS(stream_id=1, npu_stream=1)
        for layer in ('target', 'mtp'):
            state.register_layer(layer)
        assert state.capacity == 128 and not hasattr(shared,'work')
        worker = PrefixWorker(state, 2, 'pp0:pcp0:tp0', backend=CPUBackend())
        assert request(c, 'source', 512, 1152) == 0
        ops = schedule(c, 'source', 0, 1024)
        assert len(ops) == 2 and all(isinstance(op, Capture) for op in ops), ops
        captures = {op.key.end:op for op in ops}
        assert set(captures) == {512, 1024} and captures[512].slot != captures[1024].slot
        # Real runner order: capture plans arrive before a new source lease.
        worker.begin_step((captures[1024],captures[512]))
        lane = state.routing_lane('target')
        pos = torch.arange(1024)
        step = lane.bind_step(['source'], torch.zeros_like(pos), pos, num_actual_tokens=1024,
                              request_starts={'source':0})
        source, = step.leases
        b = source.bank
        expected = {}
        for i, (key, ring) in enumerate(state.layers.items()):
            # Distinct, position-dependent contents for every field and layer.
            data = torch.randn(1024, 576, generator=torch.Generator().manual_seed(42+i)).bfloat16()
            expected[key] = data
            values = (data[:, :512], data[:, 512:], pos, torch.full_like(pos, source.epoch))
            shared.begin(lane,key,lane.binding(key),values[0],values[1],ring)
            shared.finish(key)
            if corrupt and i == 1:
                state.prefix_layers[key].epoch_tags[captures[512].slot,16]=source.epoch+1
        for dst in state.layers.values():
            for v in fields(dst): v.fill_(-1)
        with patch('sfa_recent128.shared_prefill._LOG.info') as marker:
            worker.capture_after_producers()
            marker.assert_called_once_with('HOT128_SHARED_P_EARLY_APC enqueued end=%d frontier=%d',512,1024)
        assert shared.early_copies==2
        receipt = worker.poll()
        c.accept_receipts(receipt)
        if corrupt:
            assert [op.key.end for op in receipt.readykeys] == [1024], receipt
            assert len(receipt.failures) == 1 and receipt.failures[0].plan == captures[512], receipt
            assert request(c, 'unsafe', 512, 513) == 0
            return

        assert set(receipt.readykeys) == set(ops) and not receipt.failures, receipt
        # A repeated, already-acknowledged capture is not a second device copy.
        worker.begin_step((captures[512],))
        worker.capture_after_producers()
        again = worker.poll()
        assert again.readykeys == (captures[512],) and not again.failures
        c.accept_receipts(again)
        assert state.release_request('source')
        for ring in state.layers.values():
            for value in fields(ring):
                value.fill_(-1)

        restores = {}
        for end in (512, 1024):
            rid = 'reused-' + str(end)
            assert request(c, rid, end, end+1) == end
            plan, = schedule(c, rid, end, 1)
            assert isinstance(plan, Restore) and plan.generation == captures[end].generation
            assert plan.slot == captures[end].slot and plan.key == captures[end].key
            restores[end] = plan
            worker.begin_step((plan,))
            receipt = worker.poll()
            assert receipt.restoredkeys == (plan,) and not receipt.failures
            c.accept_receipts(receipt)
            lease = state.requests[rid]
            assert lease.bank == b and lease.epoch != source.epoch and lease.tail_ready
            assert lease.tail_source == 'prefix' and lease.committed_end == end
            idx = torch.arange(end-128, end)
            for key, ring in state.layers.items():
                restored = [v[b, idx % state.capacity] for v in fields(ring)]
                assert torch.equal(torch.cat(restored[:2], dim=-1), expected[key][idx]), (key,end)
                assert torch.equal(restored[2], idx)
                assert torch.equal(restored[3], torch.full_like(idx, lease.epoch))
            assert state.release_request(rid)
        c.manager.block_pool._remove_cached_block_hashes(captures[512].key.native_hash)
        drop, = c.catalog.drain_drops()
        assert drop.generation == captures[512].generation
        worker.begin_step((drop,))
        assert not worker.poll().failures
        assert request(c, 'after-drop', 512, 513) == 0
        stale = replace(restores[512], request_id='stale', reservation=100)
        worker.begin_step((stale,))
        failed = worker.poll()
        assert len(failed.failures) == 1 and failed.failures[0].plan == stale and 'stale' not in state.requests
        assert request(c, 'later', 1024, 1025) == 1024

    scenario()
    scenario(corrupt=True)
    print('PASS APC miss at 512, recompute through 1024, both BF16 layers restored exactly, '
          'idempotent generation, drop and stale epoch rejection')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    if not __debug__:
        parser.error('Tests require Python assertions')
    os.environ.update(SFA_SHARED_P='1',SFA_HOT128_DIRECT_CHUNK='1', REQUEST_PD_ROLE='prefill')
    torch.set_num_threads(1)
    run(parser.parse_args().root)
