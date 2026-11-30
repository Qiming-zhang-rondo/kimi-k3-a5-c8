# Independent PD publication capacity and asynchronous tail copies

Status: design only. **NOT_YET_INTEGRATED.** This document does not change the
serving path, launch settings, installed operator, native C4 transfer, or vendor
package. Host models can check ownership rules; they cannot establish NPU stream
ordering, registration correctness, service correctness, or performance.

## Goal and scope

Separate two owners with different lifetimes:

1. The attention history owner keeps the BF16 rows needed by active queries.
2. The PD publication owner keeps an immutable final BF16 tail until every
   authorized remote reader has finished and native C4 transmission is complete.

A completed P request must not keep its large computation history merely because
D is slow. A publication slot must not be overwritten merely because the model
has finished. The original MXFP4 cache and native C4 transport remain unchanged.

The attention history capacity should be defined by the compact-history design,
not by the publication pool. This design exports only the committed interval
`[max(0, end - 128), end)`, after speculative acceptance is resolved. It does not
change TopK selection or add tokens to the selected set.

## Current implementation and the gap

The current `Arena` already supplies an aligned, process-lifetime, registered byte
allocation and bounded per-publication views. Its `release()` recycles a slot;
it does not unregister memory. `PublicationTracker` requires native completion
and all issued exact reader ACKs before release. The sender completion adapter
observes native completion without draining the scheduler's finished set.

Today the slot count is derived from the computation request pool. The runner
calls `pin_finished_tails()` before releasing finished history banks and before
entering the original `execute_model()`. `LegacyTailBridge.pin()` waits for a
free slot, synchronizes producers, constructs a snapshot, copies it, validates
device tags through host reads, and synchronizes again. These are actual costs,
not an asynchronous publication path.

`max_num_seqs` bounds active computation. It does not bound completed requests
whose native sends or remote BF16 reads are still in flight. Increasing it can
increase both history memory and publication memory without fixing this
lifecycle mismatch. Waiting only at completion can also block the original
execute path that normally polls native expiry.

Relevant current code: `pd_arena.py`, `pd_lifetime.py`, `pd_send_progress.py`,
`pd_mooncake.py`, `pd_connector.py`, `pd_worker.py`, and `serving_runner.py` under
`framework_integration/sfa_recent128/`.

## Memory budgets

Use independent explicit source and receive budgets, called `source_slots` and
`receive_slots` here. **These are proposed names, not accepted additional-config
fields.** They must not silently fall back to `max_num_seqs`.

For the current 512-dimensional BF16 latent, 64-dimensional BF16 RoPE, and two
INT64 tags, an all-layer 128-token slot costs:

```text
bytes_per_token_per_layer = (512 + 64) * 2 + 2 * 8 = 1168
slot_bytes = local_layer_count * 128 * 1168
registered_bytes = align_up(slot_count * slot_bytes, 2 MiB)
backing_bytes <= registered_bytes + 2 MiB - 1
```

For 80 local layers, one source slot is 11.40625 MiB; four are 45.625 MiB of
payload and 46 MiB registered, plus backing alignment slack. This is independent
of the maximum query chunk. Source and destination budgets are additive when a
worker serves both roles. Other latent/RoPE layouts require their own verified
format contract; these constants do not establish support for another layout.

Both budgets must enter the worker memory plan before allocating the remaining
native KV cache. Pre-register each final region on the actual shared transfer
engine before its first peer client/link is created. Reuse the existing
preconnect mechanism and original first-caller engine policy. Do not register
per-request clones, construct a second engine, or use an unavailable disconnect
API. **Budget reservation before native KV sizing is NOT_YET_INTEGRATED**;
current late allocation must not be presented as already budgeted memory.

## Reserve source credits before completion

One credit represents one future immutable all-layer source slot. It is acquired
when a remote-decode P request is admitted for its first computation, not when
its last step finishes. Its identity includes the scheduler request identity and
a fresh lifecycle generation. A retry of the same admission is idempotent.

```text
free + reserved_for_active_PD + copying + published_or_quarantined = source_slots
```

The scheduler admits a new PD request only when its complete worker/TP cohort
has a credit. Reserve one logical cohort credit atomically; do not admit on a
single rank's local free count. Workers validate the reservation before first
compute. Each reserved credit maps to one stable pre-registered slot on each
participating source worker. A rank or worker failure fails the cohort; it does
not permit partial source publication.

This can limit active PD requests below `max_num_seqs` when `source_slots` is
small. That is bounded backpressure rather than accidental completion-time
failure. Non-PD computation does not consume publication credits. A FIFO pending
admission queue has an explicit item bound and deadline; full queues return a
retryable admission outcome through the real request owner. They do not allocate
more device slots, busy-loop inside a layer, or silently drop BF16 delivery.

No unreserved PD request may reach the final-step dispatch. Admission metadata
carries a reservation generation and the worker verifies it before executing the
batch. Existing serving sessions must be drained or given explicit initial
credits during rollout; a finish-time allocation is not an adequate fallback.
An unexpected reservation mismatch stops that request before further computation
with a precise lifecycle error.

**Scheduler admission gate, cohort credit return, bounded queue, reservation
metadata, and pre-dispatch worker validation are NOT_YET_INTEGRATED.** Current
`MooncakeConnectorScheduler.request_finished()` is too late to supply this gate.
`update_state_after_alloc()` is an observed native hook, but already follows KV
allocation; a connector-only monkey patch there is not proof of correct scheduler
admission or rollback. The actual pinned scheduler scheduling/notification
interfaces must be verified before implementing this control plane.

With credits reserved at admission, a final frame containing many completed
requests already owns all of its destination slots. `pin_finished_tails()` no
longer needs to wait sequentially for new capacity before original execute.
It only validates reservations and submits bounded copy jobs. Completed requests
may outlive active computation, but their total remains bounded by `source_slots`.

## Source state machine and exact release gates

```text
FREE -> RESERVED -> COPYING -> READY -> RETIRING -> FREE
                         \-> QUARANTINED
```

The ownership record holds: lifecycle generation, slot generation, committed
end, original history bank/epoch until copy completion, copy event, publication
nonce, native completion status, and exact reader subscriptions. Request strings
alone are insufficient when an ID can be reused.

Native callbacks currently carry only the native request ID. Keep that ID bound
to its retained lifecycle until native tracking and all sidecar readers are
quiescent; reject premature reuse. A late native callback cannot be assigned to
whichever generation happens to be current. Cross-process credit notifications
also carry their exact reservation generation and are idempotent.

- `RESERVED`: a credit is held but no descriptor or readable pointer is exposed.
- `COPYING`: immutable destination views exist and device copies are enqueued;
  the old history bank is retained until the copy completion event is ready.
- `READY`: copy and validation succeeded. The control thread may issue a
  descriptor and record a reader subscription atomically under the bridge lock.
- `RETIRING`: native completion has closed new subscriptions. Exact duplicate
  requests from an already subscribed reader remain idempotent. New readers
  cannot obtain a fresh descriptor for an expired/canceled publication.
- `QUARANTINED`: completion or remote-read quiescence is uncertain. Keep the
  slot and its backing registered. A timeout is evidence to surface, not proof
  that a remote DMA has stopped.

The source slot and credit return only when all are true:

```text
copy is complete
AND native completion has been observed for this lifecycle
AND each issued reader has an exact successful import ACK
    OR a protocol-confirmed cancellation proving that reader quiescent
```

Native completion alone never substitutes for BF16 reader completion. BF16 ACK
alone never substitutes for native C4 completion. Source model completion,
elapsed time, socket closure, and request-name hints are not additional release
conditions. A no-reader native-completed publication can retire after local
copy work is quiescent and subscriptions are closed.

## Asynchronous copy ordering

Remove global NPU synchronization from publication, while preserving explicit
dependencies:

1. At the actual end of the final committed producer dispatch, record a producer
   event on the stream that orders **all** relevant layer writes and any
   collective/prolog work. If several streams contribute, first join their
   actual completion events. A Python return is not completion evidence.
2. The worker's dedicated copy stream waits for that event on device. Gather the
   chronological committed tail directly into its reserved registered slot;
   avoid intermediate all-layer clones. Copy values and tags, then record a
   copy-done event after the last write and validation result.
3. A host progress owner checks event readiness without `event.synchronize()`
   or device-wide synchronization. Before readiness, control replies
   `NOT_READY`; it cannot expose a readable descriptor. When ready and valid,
   change `COPYING` to `READY` atomically.
4. Only then release the old attention-history bank. Until that point scheduler
   admission must account for the bank as unavailable. This may briefly delay
   computation; it cannot reuse a bank while copy reads are outstanding.

The event must follow actual ACLGraph replay work, not the warmup or capture
event. Allocation, copy-job construction, event polling, and source publication
run outside the captured attention graph. The progress owner must set the exact
worker device/context before using its stream or event; another thread's
current device cannot be assumed. Registered storage and event owners stay
alive through completion. No background thread waits while holding the global
bridge lock or native task-tracker lock.

Current `WorkerTailRegistry.export_request()`/`validate_tail()` performs
synchronous host tag reads and therefore cannot simply be called from this
proposed fast path. Preserve tag checking through an asynchronous device check
and a small completion/error record copied to pinned host memory, ordered before
the published-ready event. Host validation of the full tags can remain an
explicit diagnostic path. Do not synthesize valid tags over stale/missing rows.

**Producer-event capture, dedicated stream ownership, direct copy kernel,
asynchronous tag-validation record, nonblocking progress owner, and deferred
history-bank release are NOT_YET_INTEGRATED.** The exact available `torch_npu`
event query/stream wait and pinned-copy contracts must be checked on the pinned
deployment before coding this path. Existing `_complete()`, `completion()`, and
`release_request()` do not implement these semantics.

## Receive-side credits and completion

Reserve a receive staging credit before enqueueing its native worker pull. Queue
excess receives at the actual connector work owner with a bounded queue and
deadline. Do not block a shared transfer executor while holding the bridge lock;
older reads/imports/ACKs must continue to make progress.

RDMA READ continues to use the verified ABI:

```text
batch_transfer_sync_read(session, LOCAL_D_buffers, REMOTE_P_addresses, lengths)
```

The current installed API is synchronous. Running it on its existing executor
can avoid blocking model submission, but it does not eliminate network latency
or make the transport call asynchronous. It must retain the exact initialized
engine/device context. After a successful read, import into the D history with
explicit stream dependencies and hold staging storage until import copies
complete. ACK each issued source subscription only after import completion.
The native receive-complete signal remains after BF16 readiness, so the scheduler
cannot run a nonzero-start request before its required tail is available.

**Independent receive credit admission and asynchronous import are
NOT_YET_INTEGRATED.** Existing RDMA and import control flow remains the baseline;
a failed read retains its slot when transport quiescence is uncertain.

## Cancellation and native expiry without stealing events

- Cancel before copy submission: cancel the reservation only after the actual
  scheduler/native owner confirms no future computation or send can reference
  it. No descriptor has been issued.
- Cancel during copy: retain the history bank and slot until the copy event is
  complete, then apply native closure and reader gates.
- Cancel after descriptor issue: require each reader's completed ACK or explicit
  cancel ACK emitted only after that reader's transfer/import work is quiescent.
  A disconnected reader stays quarantined unless the real transport can prove
  its DMA operations stopped. No unverified abort API is assumed.
- Native unused-replica completion follows its real native tracker event. It
  can close a publication with no subscribers; it does not authorize dropping
  an existing BF16 reader.

The reviewed native c09 tracker publishes successful completion from
`update_done_task_count()` and unused completion from
`add_not_transfer_request()`. Current wrappers call the original method first,
then observe its finished set outside the native lock. Keep these callbacks and
the original framework drain behavior.

Native expiry currently occurs inside `get_and_clear_finished_requests()`.
Removing completion-time waits prevents one known starvation cycle, but progress
must also exist when normal execute polling is idle. A pinned-version adapter
could, under `done_task_lock`, call the real `_retrieve_expired_requests()` and
merge its returned IDs into `finished_requests` **before unlocking**. Then notify
the sidecar outside the native lock. The original next
`get_and_clear_finished_requests()` still receives those same completion IDs;
nothing has been consumed or omitted. The native timeout, original timestamp,
aggregation rules, and logging remain authoritative. This is a proposed private
adapter, **NOT_YET_INTEGRATED**, not a documented portable Mooncake API. It needs
exact-version tests and an explicit supported-interface decision. Do not merely
peek at age and free memory independently of native state.

An expired native source closes new subscriptions but still waits for existing
reader quiescence. A local timeout may complete an admission with a visible
failure while retaining quarantined memory; it must not claim successful PD.
Shutdown must stop admission, drain or quarantine jobs, and preserve registered
storage until the real transfer engine is quiescent.

## Integration sequence and acceptance

1. Implement a host ownership/credit state machine with fake event readiness and
   separate source/destination registries. Check multiple batches, slot
   exhaustion, reused IDs, duplicate ACKs, cancellation at each state, callbacks
   racing with poll/drain, and native-expiry delivery exactly once to the
   original framework. No device correctness claim follows from these tests.
2. Integrate scheduler admission/credit return and worker reservation validation
   against the exact framework source. Prove a final batch never requests
   unreserved slots and new PD admissions stop while old publications are live.
3. Budget and pre-register the independent pools before first peer links; verify
   original engine identity, existing C4 transfers, and exact local-first READ
   arguments. Check mixed connector child orders.
4. Integrate producer events, direct copy, tag validation, deferred bank release,
   and receive/import readiness on A5. Test chunk boundaries, wraparound,
   speculative acceptance, APC/PD nonzero starts, Graph replay, and TP/PCP/DCP
   routing. Keep old synchronous behavior as an isolated correctness control.
5. Measure same-build, same-shape paired request latency, throughput, admission
   wait, copy time, publication lifetime, live-slot high-water mark, and peak
   HBM. Verify sequential and concurrent P/D requests actually produce
   READ/IMPORT/ACK/RELEASE evidence and reuse slots repeatedly. A P-only chunk
   run is not this acceptance test.

Copying a tail still consumes device bandwidth; immutable slots still consume
memory; admission credits can constrain throughput when D is slow; network
transfer and import still take time. This design bounds and schedules those
costs and avoids coupling them to a large active history bank. It does not
promise zero PD latency or a particular service-speed improvement.

## Primary native contract examined

The source contract above is pinned to public vllm-ascend commit
`c09d3e20b9c45c80b34ae3781440d90904a44023`,
[`mooncake_connector.py`](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py):
`KVCacheTaskTracker`, sender `run_busy_loop`, scheduler
`update_state_after_alloc`/`request_finished`/`build_connector_meta`, and worker
`start_load_kv`. In particular, source task tracking starts during allocation,
native aggregate DONE and unused completion publish finished IDs, and the
destructive drain also retrieves expired requests. Different framework or
transport versions require a fresh contract check.
