"""Verify regular EP8 JIT instantiations without loading CANN or an NPU."""

import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


def emit(directory, **overrides):
    env = {k: v for k, v in os.environ.items() if not k.startswith('W2_PROBE_')}
    env.update(W2_PROBE_REGULAR='1', W2_PROBE_EMIT_ONLY='1')
    env.update(overrides)
    return subprocess.run(['bash', str(ROOT / 'tests/compile_probe.sh'), str(ROOT / 'deepgemm'), directory],
                          env=env, capture_output=True, text=True, timeout=30)


class TestRegularProbe(unittest.TestCase):
    def test_ep1_uses_local_capacity_and_experts(self):
        with TemporaryDirectory() as directory:
            run = emit(directory, W2_PROBE_EP='1', W2_PROBE_CAPACITY='256',
                       W2_PROBE_VARIANTS='zip4,w4,w8')
            self.assertEqual(run.returncode, 0, run.stderr)
            summary, = Path(directory).glob('w2-probe-*/summary.json')
            meta = json.loads(summary.read_text())
            self.assertEqual((meta['ep'], meta['num_experts'], meta['max_progress_blocks']), (1, 20, 37))
            self.assertEqual(len(meta['cases']), 3)
            for case in meta['cases']:
                args = case['template_args']
                self.assertEqual(args[:9], [1, 20, 1, 256, 8, 5120, 1536, True, 37])
                self.assertEqual(args[24], 41 if case['label'] == 'regular_zip4' else 0)
        for ep, regular in [('4', '1'), ('1', '0')]:
            with TemporaryDirectory() as directory:
                run = emit(directory, W2_PROBE_EP=ep, W2_PROBE_REGULAR=regular)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn('EP1', run.stderr)

    def test_glm_ep8_templates(self):
        # Progress covers the maximum routed blocks, twenty local experts
        # and shared blocks. The second case exercises non-aligned capacity.
        for capacity, progress, extra in ((4096, 2084, False), (257, 151, False), (4096, 2084, True)):
            with self.subTest(capacity=capacity), TemporaryDirectory() as directory:
                variants = dict(paired=27, w4=0, w8=0)
                if extra:
                    variants.update(mul4=32, twice4=33, zip4=41, zipi=42, zipflow=43)
                opts = dict(W2_PROBE_VARIANTS=','.join(variants)) if extra else {}
                result = emit(directory, W2_PROBE_CAPACITY=str(capacity), **opts)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn('PASS', result.stdout)
                run, = Path(directory).glob('w2-probe-*')
                meta = json.loads((run / 'summary.json').read_text())
                self.assertTrue(meta['regular'] and meta['emit_only'] and meta['compile_only'])
                self.assertEqual(meta['activation'], 'swiglu')
                self.assertEqual(meta['max_progress_blocks'], progress)
                cases = {row['label']: row for row in meta['cases']}
                self.assertEqual(len(meta['cases']), len(variants))
                self.assertEqual(set(cases), {'regular_' + v for v in variants})
                for name, row in cases.items():
                    variant = variants[name.removeprefix('regular_')]
                    expected = [8, 160, 1, capacity, 8, 5120, 1536, True, progress, 'bfloat16_t',
                                False, False, False, False, False, False, False, name == 'regular_w8',
                                False, False, False, False, 0xc0b04030 if variant else 0, False,
                                variant, 3072]
                    self.assertEqual(row['status'], 'EMITTED')
                    self.assertEqual(row['template_args'], expected)
                    # Check the actual CANN source, including unsigned LUT and variant literals.
                    source = (run / name / 'kernel.asc').read_text()
                    args, = re.findall(r'mega_moe_impl<([^>]+)>', source)
                    literals = [str(v).lower() + ('u' if i in (22, 24, 25) else '')
                                for i, v in enumerate(expected)]
                    self.assertEqual([x.strip() for x in args.split(',')], literals)
                self.assertFalse(list(run.rglob('*.o')))

    def test_projected_options_rejected(self):
        for opts, reason in [({'W2_PROBE_VARIANTS': 'front2'}, 'Regular EP8'),
                             ({'W2_PROBE_VARIANTS': 'mul4_balance'}, 'Regular EP8'),
                             ({'W2_PROBE_VARIANTS': 'twice4_balance'}, 'Regular EP8'),
                             ({'W2_PROBE_MODEL_HIDDEN': '5120'}, 'M2-only')]:
            with self.subTest(opts=opts), TemporaryDirectory() as directory:
                result = emit(directory, **opts)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
                self.assertFalse(list(Path(directory).rglob('kernel.asc')))


if __name__ == '__main__':
    unittest.main()
