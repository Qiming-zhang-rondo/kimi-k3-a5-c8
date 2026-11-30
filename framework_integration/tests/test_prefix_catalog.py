"""Bounded all-worker prefix pairing and stale-generation protection."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.prefix_catalog import (Catalog, PrefixKey, Capture, Restore,
    Receipt, Failure, PrefixCatalogError)


class PrefixCatalogTests(unittest.TestCase):
    workers = frozenset(("tp0", "tp1"))

    def key(self, end=128, label=None, namespace="model:mxfp4:hot128"):
        return PrefixKey(namespace, (label or "prefix-"+str(end)).encode(), end)

    def ready(self, catalog, key, rid="source"):
        capture = catalog.reserve_capture(key, rid, key.end)
        self.assertIsInstance(capture, Capture)
        for worker in self.workers:
            catalog.reconcile(Receipt(worker, readykeys=(capture,)))
        return capture

    def test_readiness_requires_every_exact_worker_and_generation(self):
        catalog = Catalog(2, self.workers)
        key = self.key();capture = catalog.reserve_capture(key,"s",128)
        catalog.reconcile(Receipt("foreign",readykeys=(capture,)))
        catalog.reconcile(Receipt("tp0",readykeys=(capture,)))
        self.assertIsNone(catalog.reserve_restore("r",(key,),native_h=128))
        catalog.reconcile(Receipt("tp1",readykeys=(replace(capture,generation=capture.generation+1),)))
        self.assertFalse(catalog.ready_keys())
        catalog.reconcile(Receipt("tp1",readykeys=(capture,)))
        self.assertEqual(catalog.ready_keys(),frozenset((key,)))

    def test_longest_joint_hit_within_native_boundary_and_zero_miss(self):
        catalog = Catalog(4,self.workers)
        keys = tuple(self.key(end) for end in (128,256,384))
        for key in keys:self.ready(catalog,key)
        plan = catalog.reserve_restore("r",keys,native_h=300)
        self.assertEqual(plan.key.end,256)
        self.assertIsInstance(plan,Restore)
        self.assertIsNone(catalog.reserve_restore("zero",keys,native_h=0))
        self.assertIsNone(catalog.reserve_restore("miss",(self.key(512),),native_h=512))

    def test_lru_cannot_evict_restoring_entry_until_all_restore_acks(self):
        catalog = Catalog(1,self.workers)
        key = self.key();old=self.ready(catalog,key)
        restore=catalog.reserve_restore("r",(key,),native_h=128)
        catalog.reconcile(Receipt("tp0",restoredkeys=(restore,)))
        self.assertIsNone(catalog.reserve_capture(self.key(256),"new",256,priority=True))
        catalog.reconcile(Receipt("tp1",restoredkeys=(restore,)))
        new=catalog.reserve_capture(self.key(256),"new",256)
        self.assertEqual(new.slot,old.slot)
        self.assertGreater(new.generation,old.generation)
        self.assertEqual(catalog.drain_drops()[0].generation,old.generation)
        catalog.reconcile(Receipt("tp0",readykeys=(old,)))
        self.assertFalse(catalog.ready_keys())

    def test_same_request_same_cache_generation_restore_has_fresh_ticket(self):
        catalog = Catalog(1,self.workers);key=self.key();self.ready(catalog,key)
        first=catalog.reserve_restore("same",(key,),native_h=128)
        self.assertEqual(catalog.reserve_restore("same",(key,),native_h=128),first)
        for worker in self.workers:catalog.reconcile(Receipt(worker,restoredkeys=(first,)))
        second=catalog.reserve_restore("same",(key,),native_h=128)
        self.assertEqual(second.generation,first.generation)
        self.assertGreater(second.reservation,first.reservation)
        for worker in self.workers:catalog.reconcile(Receipt(worker,restoredkeys=(first,)))
        self.assertIsNone(catalog.reserve_capture(self.key(256),"other",256))

    def test_failed_capture_cannot_become_ready_and_waits_for_other_workers(self):
        catalog=Catalog(1,self.workers);key=self.key()
        plan=catalog.reserve_capture(key,"s",128)
        catalog.reconcile(Receipt("tp0",failures=(Failure(plan,"missing BF16 tags"),)))
        catalog.reconcile(Receipt("tp0",readykeys=(plan,)))
        self.assertFalse(catalog.ready_keys())
        self.assertIsNone(catalog.reserve_capture(self.key(256),"later",256))
        catalog.reconcile(Receipt("tp1",readykeys=(plan,)))
        self.assertEqual(catalog.snapshot()["occupied"],0)
        self.assertEqual(catalog.drain_failures()[0][1].plan,plan)
        self.assertEqual(catalog.drain_drops()[0].key,key)

    def test_native_hash_invalidation_withdraws_hit_but_waits_for_restore(self):
        catalog=Catalog(1,self.workers);key=self.key();self.ready(catalog,key)
        plan=catalog.reserve_restore("r",(key,),native_h=128)
        self.assertEqual(catalog.invalidate_hashes((key.native_hash,)),1)
        self.assertFalse(catalog.ready_keys())
        self.assertIsNone(catalog.reserve_restore("other",(key,),native_h=128))
        self.assertIsNone(catalog.reserve_capture(self.key(256),"s2",256))
        for worker in self.workers:catalog.reconcile(Receipt(worker,restoredkeys=(plan,)))
        self.assertEqual(catalog.snapshot()["occupied"],0)

    def test_namespace_end_and_hash_are_all_part_of_identity(self):
        catalog=Catalog(3,self.workers);key=self.key();self.ready(catalog,key)
        for other in (self.key(128,namespace="other-model"),self.key(256,label="prefix-128"),
                      self.key(128,label="other-prefix")):
            self.assertIsNone(catalog.reserve_restore("r",(other,),native_h=512))
        self.assertEqual(catalog.invalidate_hashes((key.native_hash,),namespace="other-model"),0)
        self.assertEqual(catalog.ready_keys(),frozenset((key,)))

    def test_pending_captures_are_not_lru_victims_and_duplicates_do_not_reset(self):
        catalog=Catalog(1,self.workers);key=self.key()
        plan=catalog.reserve_capture(key,"s",128)
        catalog.reconcile(Receipt("tp0",readykeys=(plan,)))
        self.assertIsNone(catalog.reserve_capture(key,"same-content-other-source",128))
        self.assertIsNone(catalog.reserve_capture(self.key(256),"new",256,priority=True))
        catalog.reconcile(Receipt("tp1",readykeys=(plan,)))
        self.assertEqual(catalog.ready_keys(),frozenset((key,)))

    def test_capture_boundary_cannot_exceed_materialized_frontier(self):
        catalog=Catalog(1,self.workers)
        with self.assertRaisesRegex(PrefixCatalogError,"frontier"):
            catalog.reserve_capture(self.key(256),"s",128)
        self.assertEqual(catalog.snapshot()["occupied"],0)

    def test_restore_failure_retains_other_worker_until_terminal_and_then_unpins(self):
        catalog=Catalog(1,self.workers);key=self.key();self.ready(catalog,key)
        restore=catalog.reserve_restore("r",(key,),native_h=128)
        catalog.reconcile(Receipt("tp0",failures=(restore,)))
        self.assertEqual(catalog.snapshot()["restores_pending"],1)
        self.assertIsNone(catalog.reserve_capture(self.key(256),"s2",256))
        catalog.reconcile(Receipt("tp1",restoredkeys=(restore,)))
        self.assertEqual(catalog.snapshot()["restores_pending"],0)
        self.assertEqual(catalog.drain_failures()[0][1].plan,restore)

    def test_cancel_needs_real_quiescence_and_exact_ticket(self):
        catalog=Catalog(1,self.workers);key=self.key();self.ready(catalog,key)
        plan=catalog.reserve_restore("r",(key,),native_h=128)
        with self.assertRaisesRegex(PrefixCatalogError,"quiescent"):
            catalog.cancel_restore("r",plan.reservation)
        self.assertFalse(catalog.cancel_restore("r",plan.reservation+1,quiescent=True))
        self.assertTrue(catalog.cancel_restore("r",plan.reservation,quiescent=True))

    def test_restore_bookkeeping_is_bounded_joint_miss_is_nonfatal(self):
        catalog=Catalog(1,self.workers,max_restore_reservations=1);key=self.key();self.ready(catalog,key)
        self.assertIsNotNone(catalog.reserve_restore("r",(key,),native_h=128))
        self.assertIsNone(catalog.reserve_restore("queued",(key,),native_h=128))

    def test_reset_withdraws_all_without_releasing_live_readers(self):
        catalog=Catalog(2,self.workers);key=self.key();self.ready(catalog,key)
        restore=catalog.reserve_restore("r",(key,),native_h=128)
        second=catalog.reserve_capture(self.key(256),"source2",256)
        catalog.reset()
        self.assertFalse(catalog.ready_keys())
        self.assertEqual(catalog.snapshot()["occupied"],2)
        for worker in self.workers:catalog.reconcile(Receipt(worker,readykeys=(second,)))
        self.assertEqual(catalog.snapshot()["occupied"],1)
        for worker in self.workers:catalog.reconcile(Receipt(worker,restoredkeys=(restore,)))
        self.assertEqual(catalog.snapshot()["occupied"],0)

    def test_atomic_undispatched_upgrade_keeps_local_pin_when_external_pair_missing(self):
        catalog=Catalog(2,self.workers);local=self.key();self.ready(catalog,local)
        old=catalog.reserve_restore("r",(local,),native_h=128)
        kept=catalog.upgrade_restore("r",(self.key(256),),native_h=256,undispatched=True)
        self.assertEqual(kept,old)
        self.assertEqual(catalog.restore_for("r"),old)
        self.ready(catalog,self.key(256))
        upgraded=catalog.upgrade_restore("r",(self.key(256),),native_h=256,undispatched=True)
        self.assertEqual(upgraded.key.end,256)
        self.assertGreater(upgraded.reservation,old.reservation)
        for worker in self.workers:catalog.reconcile(Receipt(worker,restoredkeys=(old,)))
        self.assertEqual(catalog.restore_for("r"),upgraded)

    def test_undrained_drop_outbox_and_duplicate_failure_evidence_stay_bounded(self):
        catalog=Catalog(1,self.workers)
        for end in range(128,128*10,128):
            self.ready(catalog,self.key(end))
        self.assertLessEqual(len(catalog.drain_drops()),catalog.slot_count)
        restore=catalog.reserve_restore("r",(self.key(128*9),),native_h=128*9)
        for _ in range(10):catalog.reconcile(Receipt("tp0",failures=(restore,)))
        self.assertFalse(catalog.ready_keys())
        self.assertEqual(len(catalog.drain_failures()),1)

    def test_stale_drop_failure_does_not_poison_newer_ready_capture(self):
        catalog=Catalog(1,self.workers);self.ready(catalog,self.key(128))
        newer=catalog.reserve_capture(self.key(256),"new",256)
        old_drop=catalog.drain_drops()[0]
        for worker in self.workers:catalog.reconcile(Receipt(worker,readykeys=(newer,)))
        catalog.reconcile(Receipt("tp0",failures=(Failure(old_drop,"stale Drop rejected before mutation"),)))
        self.assertEqual(catalog.ready_keys(),frozenset((self.key(256),)))
        self.assertEqual(catalog.drain_failures()[0][1].plan,old_drop)


if __name__=="__main__":unittest.main()
