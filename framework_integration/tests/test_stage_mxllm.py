"""Static staging tests. Do not load MXLLM, vLLM or any NPU modules."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stage_mxllm as staging
from stage_mxllm import overlay

HELPER = b"""def _mxfp4_custom_kv_rmsnorm_rope(impl, raw):
    k_nope = norm(raw)
    k_rope = rope(raw)
    prefix_shape = k_nope.shape
    return npu_dynamic_mx_quant(k_nope)
"""
WORKER = b"from ascend_vllm.patch.worker import patch_sfa_v1_mxfp4\n"
PLATFORM = b"# Synthetic platform\n"


class StageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src, self.out = Path(temp.name)/"src", Path(temp.name)/"out"
        self.pins = [overlay.sha(v) for v in (HELPER, WORKER, PLATFORM)]
        for (rel, _), data in zip(staging.BLOCKS, (HELPER, WORKER, PLATFORM)):
            p = self.src/rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        (self.src/"ascend_vllm/__init__.py").write_text("raise AssertionError()\n")
        self.old = self.src/"sfa_recent128"
        self.old.mkdir()
        (self.old/"old.py").write_bytes(b"do not replace")

    def snapshot(self):
        return {p: p.read_bytes() for p in self.src.rglob("*") if p.is_file()}

    def test_old_runtime_untouched(self):
        before = self.snapshot()
        with patch.dict(overlay.SOURCE_PROFILES, {"fixture": self.pins}):
            result = staging.stage(self.src, self.out)
        self.assertEqual(result["profile"], "fixture")
        self.assertEqual(before, self.snapshot())
        self.assertFalse((self.out/"mx/sfa_recent128/old.py").exists())
        with self.assertRaisesRegex(ValueError, "nonexistent"):
            staging.stage(self.src, self.out, self.pins)

    def test_markerless_existing_tap_only_once(self):
        for (rel,_), fn in zip(staging.BLOCKS, (overlay.patch_source, overlay.worker_source,
                                                overlay.patch_platform_source)):
            path = self.src/rel
            path.write_bytes(b"".join(line for line in fn(path.read_bytes()).splitlines(True)
                                      if b"SFA_RECENT128_" not in line))
        before = self.snapshot()
        result = staging.stage(self.src, self.out, self.pins)
        self.assertEqual(set(result["source_hooks"].values()), {"manual"})
        for rel, block in staging.BLOCKS:
            self.assertEqual((self.out/"mx"/rel).read_text().count(block), 1)
        self.assertEqual(before, self.snapshot())

    def test_wrong_boundary_and_duplicate(self):
        for code in (HELPER.replace(b"    prefix_shape", b"    other()\n    prefix_shape"),
                     overlay.patch_source(HELPER).replace(overlay.TAP.encode(), overlay.TAP.encode()*2)):
            (self.src/overlay.PATCH).write_bytes(code)
            with self.assertRaisesRegex(ValueError, "tap lines"):
                staging.stage(self.src, self.out, self.pins)
            self.assertFalse(self.out.exists())

    def test_link_and_nested_dest(self):
        with self.assertRaisesRegex(ValueError, "independent"):
            staging.stage(self.src, self.src/"tmp", self.pins)
        (self.src/"ascend_vllm/alias").symlink_to(self.old)
        with self.assertRaisesRegex(ValueError, "linked"):
            staging.stage(self.src, self.out, self.pins)

    def test_do_not_adopt_unreviewed_hooks(self):
        modified = overlay.patch_source(HELPER)
        (self.src/overlay.PATCH).write_bytes(modified)
        with self.assertRaisesRegex(ValueError, "Residual hook"):
            staging.stage(self.src, self.out, [overlay.sha(modified), *self.pins[1:]])
