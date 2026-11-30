"""Official cold births vs cached/APC/PD lifecycle boundaries, host only."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.scheduler_lifecycle import observe_scheduler_step, describe_requests
from sfa_recent128.serving_state import ServingState
from test_serving_state_lifecycle import HostTorch


class SchedulerLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.state = ServingState(request_pool_size=4, max_tokens=16,
            max_query_per_request=4, device="npu:0", torch_module=HostTorch())
        self.runner = SimpleNamespace()

    def output(self, new=(), cached=(), resumed=(), finished=(), scheduled=None):
        return SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id=rid,num_computed_tokens=start)
            for rid,start in new], scheduled_cached_reqs=SimpleNamespace(
                req_ids=[rid for rid,start in cached], num_computed_tokens=[start for rid,start in cached],
                resumed_req_ids=set(resumed)), finished_req_ids=set(finished),
                num_scheduled_tokens=dict(scheduled or {}))

    def observe(self, output):
        return observe_scheduler_step(self.state, output, runner=self.runner)

    def test_official_cold_birth_admitted_before_mutable_cpu_start_advances(self):
        output=self.output(new=(("private-request-id",0),),scheduled={"private-request-id":4})
        observed=self.observe(output)
        self.assertTrue(self.state.requests["private-request-id"].tail_ready)
        report=describe_requests(observed,("private-request-id",),self.state,{"private-request-id":4096})
        row=report["requests"][0]
        self.assertEqual(row["official_new_start"],0)
        self.assertEqual(row["metadata_cpu_start"],4096)
        self.assertFalse(row["boundary_had_lease"])
        self.assertTrue(row["admitted_at_step_boundary"])
        self.assertNotIn("private-request-id",json.dumps(report))

    def test_true_cached_continuation_keeps_bank_epoch_and_original_lease(self):
        self.observe(self.output(new=(("r",0),),scheduled={"r":4}))
        lease=self.state.requests["r"];identity=(lease.bank,lease.epoch)
        observed=self.observe(self.output(cached=(("r",4096),),scheduled={"r":4}))
        self.assertIs(self.state.requests["r"],lease)
        self.assertEqual((lease.bank,lease.epoch),identity)
        row=describe_requests(observed,("r",),self.state,{"r":4096})["requests"][0]
        self.assertEqual(row["birth_kind"],"official_cached_continuation")
        self.assertTrue(row["boundary_had_lease"])
        self.assertFalse(row["admitted_at_step_boundary"])

    def test_nonzero_apc_new_never_gets_fake_cold_lease(self):
        observed=self.observe(self.output(new=(("apc",4096),),scheduled={"apc":4}))
        self.assertNotIn("apc",self.state.requests)
        row=describe_requests(observed,("apc",),self.state,{"apc":4096})["requests"][0]
        self.assertEqual(row["birth_kind"],"official_new_nonzero_restore_required")
        self.assertFalse(row["current_has_lease"])

    def test_existing_import_lease_is_untouched(self):
        lease=self.state.acquire_request("pd",initial_position=4096)
        lease.tail_ready=True;lease.tail_source="pd"
        observed=self.observe(self.output(new=(("pd",4096),),scheduled={"pd":4}))
        self.assertIs(self.state.requests["pd"],lease)
        self.assertEqual((lease.committed_end,lease.tail_source),(4096,"pd"))
        self.assertEqual(observed.admitted_ids,frozenset())

    def test_missing_cached_or_resumed_lease_is_not_recreated(self):
        observed=self.observe(self.output(cached=(("cached",1024),("resume",1024)),
            resumed=("resume",),scheduled={"cached":4,"resume":4}))
        self.assertEqual(self.state.requests,{})
        rows=describe_requests(observed,("cached","resume"),self.state,{})["requests"]
        self.assertEqual([row["birth_kind"] for row in rows],
            ["official_cached_continuation","official_resumed"])
        self.assertTrue(all(not row["current_has_lease"] for row in rows))

    def test_root_release_then_same_id_cold_rebirth_uses_new_epoch(self):
        old=self.state.acquire_request("r");old_epoch=old.epoch
        self.state.release_request("r")  # Root owns finish/release order.
        observed=self.observe(self.output(new=(("r",0),),finished=("r",),scheduled={"r":1}))
        self.assertGreater(self.state.requests["r"].epoch,old_epoch)
        row=describe_requests(observed,("r",),self.state,{"r":100})["requests"][0]
        self.assertTrue(row["finished_same_output"])
        self.assertFalse(row["boundary_had_lease"])

    def test_absent_fields_dummy_and_unscheduled_new_are_inert(self):
        self.observe(SimpleNamespace())
        self.observe(self.output(new=(("dummy",0),),scheduled={"dummy":0}))
        self.observe(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="incomplete")],
            num_scheduled_tokens={"incomplete":4}))
        self.assertEqual(self.state.requests,{})

    def test_failure_report_is_bounded_and_empty_observation_is_explicit(self):
        ids=tuple("request-"+str(i) for i in range(12))
        report=describe_requests(None,ids,self.state,{})
        self.assertFalse(report["observed"])
        self.assertEqual(len(report["requests"]),8)
        self.assertEqual(report["request_count"],12)
        self.assertTrue(report["truncated"])
        json.dumps(report,allow_nan=False)


if __name__=="__main__":unittest.main()
