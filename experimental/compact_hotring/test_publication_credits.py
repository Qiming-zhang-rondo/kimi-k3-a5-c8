"""Host ownership tests; no Mooncake/NPU correctness claim."""
from dataclasses import replace
import unittest

from publication_credits import CreditPool


class Event:
    def __init__(self):
        self.ready = False

    def is_set(self):
        return self.ready

    def wait(self, *args):
        raise AssertionError("host wait is forbidden")


class CreditTests(unittest.TestCase):
    def ready(self, pool, request="r"):
        token, event = pool.try_reserve(request), Event()
        pool.begin_copy(token, event)
        event.ready = True
        self.assertTrue(pool.publish(token))
        return token, event

    def test_capacity_backpressure_retry_and_generation(self):
        pool = CreditPool(1)
        first, event = self.ready(pool)
        self.assertIsNone(pool.try_reserve("next"))
        self.assertEqual(pool.try_reserve("r"), first)
        descriptor = pool.describe(first, "D")
        pool.ack(descriptor, "D")
        pool.native_done(first)
        second = pool.try_reserve("r")
        self.assertEqual(first.slot, second.slot)
        self.assertGreater(second.generation, first.generation)
        self.assertFalse(pool.ack(descriptor, "D"))
        self.assertFalse(pool.native_done(first))
        self.assertEqual(pool.free_slots, 0)

    def test_no_descriptor_or_bank_release_until_copy_ready(self):
        pool, event = CreditPool(2), Event()
        token = pool.try_reserve("r")
        pool.begin_copy(token, event)
        self.assertFalse(pool.publish(token))
        self.assertIsNone(pool.describe(token, "D"))
        self.assertFalse(pool.status(token)["source_bank_released"])
        event.ready = True
        pool.refresh(token)
        self.assertTrue(pool.status(token)["source_bank_released"])
        self.assertEqual(pool.free_slots, 1)  # publication still owns its slot

    def test_both_completion_orders_and_exact_receiver_nonce(self):
        for native_first in (True, False):
            with self.subTest(native_first=native_first):
                pool = CreditPool(1)
                token, _ = self.ready(pool)
                descriptor = pool.describe(token, "D1")
                self.assertEqual(pool.describe(token, "D1"), descriptor)
                self.assertEqual(pool.describe(token, "D2"), descriptor)
                self.assertFalse(pool.ack(replace(descriptor, nonce="stale"), "D1"))
                self.assertFalse(pool.ack(descriptor, "unsubscribed"))
                if native_first:
                    pool.native_done(token)
                    self.assertIsNone(pool.describe(token, "late-D"))
                pool.ack(descriptor, "D1")
                self.assertIsNone(pool.describe(token, "D1"))
                self.assertEqual(pool.free_slots, 0)
                pool.ack(descriptor, "D2")
                if not native_first:
                    self.assertEqual(pool.free_slots, 0)
                    pool.native_done(token)
                self.assertEqual(pool.free_slots, 1)

    def test_cancel_and_expiry_cannot_free_unacknowledged_reader(self):
        pool = CreditPool(1)
        token, _ = self.ready(pool)
        descriptor = pool.describe(token, "D")
        pool.cancel(token)
        pool.native_expire(token)
        self.assertEqual(pool.status(token)["awaiting_ack"], 1)
        self.assertIsNone(pool.try_reserve("next"))
        self.assertIsNone(pool.describe(token, "new-D"))
        self.assertTrue(pool.ack(descriptor, "D"))
        self.assertIsNotNone(pool.try_reserve("next"))

    def test_no_reader_cancel_still_requires_native_closure(self):
        pool = CreditPool(1)
        token = pool.try_reserve("r")
        pool.cancel(token)
        self.assertEqual(pool.free_slots, 0)
        with self.assertRaises(ValueError):
            pool.begin_copy(token, Event())
        pool.native_expire(token)
        self.assertEqual(pool.free_slots, 1)

    def test_actual_native_expiry_reclaims_ready_no_reader_publication(self):
        pool = CreditPool(1)
        token, _ = self.ready(pool)
        self.assertEqual(pool.free_slots, 0)
        pool.native_expire(token)
        self.assertIsNone(pool.status(token))
        self.assertIsNotNone(pool.try_reserve("next"))

    def test_cancel_during_copy_keeps_bank_and_slot_until_event_ready(self):
        pool, event = CreditPool(1), Event()
        token = pool.try_reserve("r")
        pool.begin_copy(token, event)
        pool.cancel(token)
        pool.native_done(token)
        self.assertFalse(pool.status(token)["source_bank_released"])
        self.assertEqual(pool.free_slots, 0)
        event.ready = True
        self.assertTrue(pool.refresh(token))
        self.assertEqual(pool.free_slots, 1)


if __name__ == "__main__":
    unittest.main()
