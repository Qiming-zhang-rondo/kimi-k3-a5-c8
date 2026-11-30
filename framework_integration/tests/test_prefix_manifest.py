"""Metadata-only tests; all tensor-like value access is forbidden."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sfa_recent128.prefix_manifest import verify_prefix_layer_manifest


def fixture():
    impl_type = type("AscendSFAImpl",(),{"__module__":"vllm_ascend.attention.sfa_v1"})
    state = NS(prefix_cache_slots=2,layers={"target":object(),"draft":object()},
               prefix_layers={"target":object(),"draft":object()},runtime_layers=[])
    context = {}
    for key in ("target","draft"):
        impl = impl_type()
        impl._recent128_config = NS(enabled=True,execution="serving",prefix_cache_slots=2)
        runtime = NS(impl=impl,state=state,layer_key=key)
        impl._recent128_runtime = runtime
        state.runtime_layers.append(runtime)
        context[key] = NS(impl=impl)
    context["indexer"] = NS(impl=object())
    return NS(compilation_config=NS(static_forward_context=context)),state


class ManifestTests(unittest.TestCase):
    def test_target_and_draft_covered_indexer_excluded(self):
        config,state = fixture()
        result = verify_prefix_layer_manifest(config,state)
        self.assertEqual(result["layer_keys"],("draft","target"))
        self.assertEqual(result["layer_count"],2)

    def test_draft_other_owner_or_absent_overlay_fails(self):
        for change in ("owner","overlay","runtime"):
            config,state = fixture()
            impl = config.compilation_config.static_forward_context["draft"].impl
            if change == "owner":
                impl._recent128_runtime.state = NS()
            elif change == "overlay":
                impl._recent128_config.enabled = False
            else:
                impl._recent128_runtime = None
            with self.subTest(change=change),self.assertRaisesRegex(RuntimeError,"PREFIX_LAYER_MANIFEST"):
                verify_prefix_layer_manifest(config,state)

    def test_missing_prefix_storage_or_extra_registered_layer_fails(self):
        for change in ("storage","registry","extra"):
            config,state = fixture()
            if change == "storage":
                state.prefix_layers.pop("draft")
            elif change == "registry":
                state.runtime_layers.pop()
            else:
                state.layers["unregistered"] = object()
            with self.subTest(change=change),self.assertRaisesRegex(RuntimeError,"PREFIX_LAYER_MANIFEST"):
                verify_prefix_layer_manifest(config,state)

    def test_missing_complete_registry_does_not_claim_success(self):
        config,state = fixture()
        config.compilation_config.static_forward_context = {}
        with self.assertRaisesRegex(RuntimeError,"complete loaded"):
            verify_prefix_layer_manifest(config,state)


if __name__ == "__main__":
    unittest.main()
