from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import importlib.util
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sfa_recent128.contract import Recent128Config,ContractError
from sfa_recent128.serving_reader import serving_split_count
from sfa_recent128.serving_runtime import state_key

class ServingSplitSelectionTests(unittest.TestCase):
    def config(self,kernel):
        return Recent128Config(window=128,execution='serving',reader='single_pass',single_pass_kernel=kernel,
            source_root='/isolated/source',library_dir='/isolated/library',diagnostics_path='/isolated/report')
    def test_select_by_padded_total_rows_and_keep_large_batch_native(self):
        self.assertEqual([serving_split_count(t,8192) for t in (1,2,3,4,5,8,9,16,32,1024)],
                         [4,4,4,4,2,2,1,1,1,1])
        self.assertEqual(serving_split_count(4,1024),1)
        self.assertEqual(serving_split_count(4,2048),4)
        for t in (0,-1,True,1.0):
            with self.assertRaises(RuntimeError):serving_split_count(t,8192)
    def test_explicit_candidate_preserves_old_default_and_geometry(self):
        old,new=self.config('batched_v4'),self.config('batched_kv_split4')
        self.assertEqual(old.capacity,new.capacity)
        self.assertEqual(old.preprocess,new.preprocess)
        with self.assertRaises(ContractError):replace(new,execution='accuracy_eager')
    def test_different_readers_cannot_alias_the_same_persistent_state_key(self):
        vc=NS(model_config=NS(model='same'),scheduler_config=NS(max_num_seqs=8,max_num_batched_tokens=32))
        self.assertNotEqual(state_key(vc,self.config('batched_v4'),'npu:0'),
                            state_key(vc,self.config('batched_kv_split4'),'npu:0'))

    def test_old_library_still_works_for_old_reader_but_cannot_silently_be_split(self):
        source=Path(__file__).resolve().parents[1]/'serving_preflight.py'
        spec=importlib.util.spec_from_file_location('split_capability_preflight_test',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        def constant(value):
            def function():return value
            return function
        def forbidden():raise AssertionError('Capability probe must not launch a device kernel')
        old=NS(QsfaBatchedServingAbiVersion=constant(1),QsfaBatchedServingBuffersBytes=constant(160),
               QsfaBatchedServingLaunch=forbidden)
        with patch.object(module.ctypes,'CDLL',return_value=old):
            self.assertIn('ABI1',module._probe_library('/not-loaded-here'))
            with self.assertRaisesRegex(RuntimeError,'QSFA_BUILD_BATCHED_KV_SPLIT=ON') as error:
                module._probe_library('/not-loaded-here','batched_kv_split4')
            self.assertIn('/not-loaded-here',str(error.exception))
            self.assertIn('QsfaBatchedKvSplitLaunch',str(error.exception))
        old.QsfaBatchedKvSplitAbiVersion=constant(2)
        old.QsfaBatchedKvSplitBuffersBytes=constant(160)
        old.QsfaBatchedKvSplitTilingBytes=constant(112)
        old.QsfaBatchedKvSplitLaunch=forbidden
        with patch.object(module.ctypes,'CDLL',return_value=old):
            self.assertIn('ABI2',module._probe_library('/not-loaded-here','batched_kv_split4'))
            del old.QsfaBatchedKvSplitLaunch
            with self.assertRaisesRegex(RuntimeError,'lacks exports: QsfaBatchedKvSplitLaunch'):
                module._probe_library('/not-loaded-here','batched_kv_split4')
            old.QsfaBatchedKvSplitLaunch=forbidden
            old.QsfaBatchedKvSplitTilingBytes=constant(72)
            with self.assertRaises(RuntimeError):module._probe_library('/not-loaded-here','batched_kv_split4')

if __name__=='__main__':unittest.main()
