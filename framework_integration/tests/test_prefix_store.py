"""Native Store gate host tests; no external BF16 persistence is fabricated."""
from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.prefix_context import controller_scope, current_controller
from sfa_recent128.prefix_store import install_store_hooks, validate_store_scheduler


@dataclass
class LoadSpec:
    vllm_cached_tokens: int
    kvpool_cached_tokens: int
    can_load: bool
    kvpool_store_skip_tokens: int | None = None
    token_len: int = 0
    native_opaque: str = "unchanged"


def native_module():
    class Scheduler:
        def __init__(self, layerwise=False):
            self.load_specs, self.calls = {}, []
            self.use_layerwise, self.cache_transfer_granularity = layerwise, 128
            self.native_h, self.skip, self.enable_prefix_caching = 1024, 1152, False
            self.native_result = None

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            self.calls.append((request, num_computed_tokens))
            self.load_specs[request.request_id] = LoadSpec(
                num_computed_tokens, self.native_h, self.use_layerwise, self.skip)
            self.native_result = (max(0, self.native_h-num_computed_tokens), not self.use_layerwise)
            return self.native_result

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            spec = self.load_specs[request.request_id]
            if num_external_tokens:
                assert num_external_tokens == spec.kvpool_cached_tokens-spec.vllm_cached_tokens
                spec.can_load = True
            else:
                spec.can_load = self.use_layerwise and (spec.kvpool_cached_tokens > 0 or bool(spec.kvpool_store_skip_tokens))
    return SimpleNamespace(KVPoolScheduler=Scheduler, LoadSpec=LoadSpec)


class Controller:
    def __init__(self, end):
        self.end, self.calls = end, []

    def choose_external(self, request, local_h, native_h, alignment):
        self.calls.append((request, local_h, native_h, alignment))
        return self.end


class PrefixStoreTests(unittest.TestCase):
    def setUp(self):
        self.module, self.request = native_module(), SimpleNamespace(request_id="r")
        install_store_hooks(self.module)
        self.store = self.module.KVPoolScheduler()

    def test_disabled_delegates_original_object_and_all_native_fields(self):
        result = self.store.get_num_new_matched_tokens(self.request, 128)
        self.assertIs(result, self.store.native_result)
        self.assertEqual(self.store.load_specs["r"], LoadSpec(128,1024,False,1152))
        self.assertIsNone(current_controller())

    def test_paired_hit_clips_delta_spec_and_raw_skip_apc_off(self):
        controller = Controller(512)
        with controller_scope(controller):
            result = self.store.get_num_new_matched_tokens(self.request, 128)
        self.assertEqual(result, (384, True))
        spec = self.store.load_specs["r"]
        self.assertEqual((spec.vllm_cached_tokens,spec.kvpool_cached_tokens,spec.kvpool_store_skip_tokens), (128,512,512))
        self.assertEqual((spec.native_opaque,spec.token_len,spec.can_load), ("unchanged",0,False))
        self.store.update_state_after_alloc(self.request, None, result[0])
        self.assertTrue(spec.can_load)
        self.assertEqual(controller.calls, [(self.request,128,1024,128)])
        self.assertFalse(self.store.enable_prefix_caching)

    def test_unpaired_cold_hit_is_joint_miss_and_store_stays_enabled(self):
        with controller_scope(Controller(0)):
            self.assertEqual(self.store.get_num_new_matched_tokens(self.request, 128), (0,False))
        self.assertNotIn("r", self.store.load_specs)
        self.assertEqual(len(self.store.calls), 1)
        self.assertEqual(self.store.native_h, 1024)
        with controller_scope(Controller(1024)):
            self.assertEqual(self.store.get_num_new_matched_tokens(self.request, 128), (896,True))

    def test_layerwise_keeps_only_paired_exact_local_boundary(self):
        self.store.use_layerwise = True
        for end, kept in ((128,True),(0,False),(256,True)):
            with self.subTest(end=end), controller_scope(Controller(end)):
                result = self.store.get_num_new_matched_tokens(self.request, 128)
                self.assertEqual(result, (max(end-128,0),False))
                self.assertEqual("r" in self.store.load_specs, kept)
                if kept:
                    self.store.update_state_after_alloc(self.request, None, result[0])
                    self.assertTrue(self.store.load_specs["r"].can_load)

    def test_layerwise_uses_actual_spec_boundary_not_local_plus_return(self):
        self.store.use_layerwise, self.store.native_h = True,128
        controller = Controller(0)
        with controller_scope(controller):
            self.assertEqual(self.store.get_num_new_matched_tokens(self.request,256),(0,False))
        self.assertEqual(controller.calls,[(self.request,256,128,128)])
        self.assertNotIn("r",self.store.load_specs)

    def test_unknown_static_schema_fails_before_replacing_method(self):
        module = native_module()
        method = module.KVPoolScheduler.get_num_new_matched_tokens
        module.LoadSpec = object
        with self.assertRaisesRegex(RuntimeError,"LoadSpec differs"):
            install_store_hooks(module)
        self.assertIs(module.KVPoolScheduler.get_num_new_matched_tokens,method)

    def test_bad_controller_boundary_and_preflight_fail_clearly(self):
        for end in (-128,129,1152,True):
            with self.subTest(end=end), controller_scope(Controller(end)):
                with self.assertRaisesRegex(RuntimeError,"RECENT128_PREFIX_STORE_UNSUPPORTED"):
                    self.store.get_num_new_matched_tokens(self.request, 0)
        for name,value in (("cache_transfer_granularity",0),("num_speculative_blocks_by_group",{0:1}),
                           ("layerwise_offload",True),("use_layerwise",None)):
            store = self.module.KVPoolScheduler()
            setattr(store,name,value)
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError,"UNSUPPORTED"):
                validate_store_scheduler(store)

    def test_context_reset_nested_scope_and_install_idempotence(self):
        first,second = Controller(128),Controller(256)
        method = self.module.KVPoolScheduler.get_num_new_matched_tokens
        install_store_hooks(self.module)
        self.assertIs(method,self.module.KVPoolScheduler.get_num_new_matched_tokens)
        with controller_scope(first):
            with self.assertRaises(ValueError), controller_scope(second):
                self.assertIs(current_controller(),second)
                raise ValueError("test")
            self.assertIs(current_controller(),first)
        self.assertIsNone(current_controller())


if __name__ == "__main__":
    unittest.main()
