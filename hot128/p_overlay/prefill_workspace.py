"""Bound transient Hot128 workspace on the eager P worker at step boundaries.

Only the private fixed-history P bundle installs this module. A repeated
prefill step may reuse one working set, but never routing values or history.
Keep the original drain on layout changes, growth or an unsafe transition.
"""
import logging
from numbers import Integral
import os
import time

_LOG = logging.getLogger(__name__)
_MIB = 1024 * 1024

def account_native(state, plan):
    if plan.layout.tp_size <= 1:
        return
    # Two BF16 [rows,576] CP tensors, exclusive to this producer plan.
    size = (plan.layout.local_rows + plan.layout.num_tokens_pad)*576*2
    state._hot_cp_bytes = getattr(state, '_hot_cp_bytes', 0) + size

def account_reader(state, reader):
    # Shared query/output/indices and C++ output. Count a lower bound once
    # per distinct scratch, regardless of the number of layer aliases.
    seen = getattr(state, '_hot_scratch', None)
    if seen is None:
        seen = state._hot_scratch = set()
    for s in reader.prepared.values():
        if id(s) in seen:
            continue
        seen.add(id(s))
        if s.get("lean_p"):
            # output aliases direct_plans[0].output(). Count exactly once,
            # and track late fallback bytes through a shared scalar cell.
            size = s['output'].numel()*s['output'].element_size()
            if not hasattr(state, '_p_fallback_bytes'):
                state._p_fallback_bytes = []
            state._p_fallback_bytes.append(s['fallback_bytes'])
        else:
            size = sum(s[k].numel()*s[k].element_size() for k in ('query','indices','output'))
            size += s['query'].shape[1]*64*512*2*(len(s['plans'])+len(s.get('direct_plans',())))
        state._hot_reader_bytes = getattr(state, '_hot_reader_bytes', 0) + size

def _batch_key(state, scheduled, n):
    """Return only CPU scheduler metadata. Routing and KV are rebound by the worker."""
    shared = getattr(state, 'shared_prefill', None)
    if (shared is None or getattr(state, 'capacity', None) != 128 or
            getattr(shared, 'exchange', None) is not None or
            getattr(shared, 'lease', None) is not None or
            os.environ.get('REQUEST_PD_ROLE') != 'prefill' or n <= 8):
        return None
    counts = getattr(scheduled, 'num_scheduled_tokens', None)
    cached = getattr(scheduled, 'scheduled_cached_reqs', None)
    drafts = getattr(scheduled, 'scheduled_spec_decode_tokens', None)
    if (not isinstance(counts, dict) or not counts or
            getattr(scheduled, 'finished_req_ids', None) or
            getattr(scheduled, 'preempted_req_ids', None) or
            getattr(cached, 'resumed_req_ids', None) or
            (drafts is not None and (not isinstance(drafts, dict) or
             any(not isinstance(v, (list, tuple)) or len(v) for v in drafts.values())))):
        return None
    if any(isinstance(v, bool) or not isinstance(v, Integral) or not 0 < v <= 1024
           for v in counts.values()):
        return None
    rows = tuple((r, int(size)) for r, size in counts.items())
    if sum(size for _, size in rows) != n:
        return None
    # The stream handle accessor can flush the command queue. Never use it here.
    stream_id = getattr(shared.stream(), 'stream_id', None)
    if type(stream_id) is not int:
        return None
    return (n, rows, stream_id)


def before_step(state, runner, scheduled):
    if not getattr(runner.vllm_config.model_config, 'enforce_eager', False):
        raise RuntimeError('Prefill workspace eviction requires enforce_eager')
    exchange = getattr(getattr(state, 'shared_prefill', None), 'exchange', None)
    if exchange is not None:
        exchange.reset()
    n=int(getattr(scheduled,'total_num_scheduled_tokens',0))
    cp = getattr(state, '_hot_cp_bytes',0)
    rd = getattr(state, '_hot_reader_bytes',0) + sum(c[0] for c in getattr(state,'_p_fallback_bytes',()))
    budget = int(os.environ['SFA_EAGER_P_WORKSPACE_MIB'])*_MIB
    if n <= 0 and not getattr(scheduled, 'finished_req_ids', None):
        return
    batch = _batch_key(state, scheduled, n)
    previous = getattr(state, '_hot_reuse_key', None)
    entered = getattr(state, '_hot_reuse_entry', None)
    current = (cp, rd, len(getattr(state, '_hot_scratch', ())))
    state._hot_reuse_key = batch
    if cp + rd < budget:
        state._hot_reuse_entry = current
        return
    import torch
    if getattr(torch.npu,'is_current_stream_capturing',lambda:False)():
        raise RuntimeError('Refuse eviction in graph capture')
    # A cold step builds its first large plan after before_step returns.
    # Comparing its bytes to zero would evict it on every subsequent step.
    # Only admit that first build after a clean boundary. Later increments
    # in either counter or number of plans force a real drain.
    unchanged = batch is not None and previous == batch
    if unchanged and rd > 0 and entered in ((0, 0, 0), current):
        state._hot_reuse_entry = current
        hits = state._hot_reuse_hits = getattr(state, '_hot_reuse_hits', 0) + 1
        if hits == 1:
            _LOG.info('HOT128_P_REUSE first_hit=1 tokens=%d reader_mib=%.1f', n, rd/_MIB)
        return
    reason = ('not_eligible' if batch is None else
              'batch_or_stream_changed' if not unchanged else
              'no_reader' if not rd else 'working_set_changed')
    state._hot_reuse_key = None
    started = time.perf_counter()
    from .serving_reader import _LOCK, _PLANS
    # Only at the boundary of two execute_model invocations. Finish all
    # outstanding readers, writers and TP gathers before dropping references.
    if exchange is None:
        torch.npu.synchronize(state.device)
    else:
        stream = exchange.order_eviction()
    after_sync = time.perf_counter()
    with _LOCK:
        scratches = {id(s):s for r in state.runtime_readers for s in r.prepared.values()}
        faults = {}
        for s in scratches.values():
            for p in s['plans'] + s.get('direct_plans',()):
                faults[id(p)] = p.faults()
        if exchange is not None and not faults:
            stream.synchronize()
        # Preserve sticky error semantics. Never discard an unchecked fault.
        if faults and any(torch.cat(list(faults.values())).cpu().tolist()):
            raise RuntimeError('Hot128 sticky device fault on P before workspace eviction')
        after_faults = time.perf_counter()
        for key, s in list(_PLANS.items()):
            if id(s) in scratches:
                del _PLANS[key]
        for r in state.runtime_readers:
            r.prepared.clear()
            r._query_packers.clear()
            r.last_faults = ()
        for layer in state.runtime_layers:
            controller = getattr(layer, 'native_controller', None)
            if controller is not None:
                controller._written_plans.clear()
                controller._plans.clear()
        if hasattr(state, 'shared_prefill'):
            state.shared_prefill.evict_cp()
        state._p_fallback_bytes=[]
        state._hot_scratch=set()
        state._hot_cp_bytes=state._hot_reader_bytes=0
    state._hot_reuse_key = batch
    state._hot_reuse_entry = (0, 0, 0)
    _LOG.info('HOT128_P_DRAIN cp_mib=%.1f reader_min_mib=%.1f buckets=%d fault_checks=%d next_tokens=%d '
              'reuse_total=%d sync_ms=%.3f drain_ms=%.3f fault_phase_ms=%.3f reason=%s',
              cp/_MIB,rd/_MIB,len(scratches),len(faults),n, getattr(state, '_hot_reuse_hits', 0),
              1000*(after_sync-started), 1000*(time.perf_counter()-started),
              1000*(after_faults-after_sync), reason)
