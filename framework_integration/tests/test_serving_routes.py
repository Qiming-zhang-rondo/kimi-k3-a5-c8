"""Execute the actual Triton route body under a NumPy memory shim, not NPU QA."""
from pathlib import Path
import os
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128 import serving_routes as routes
from sfa_recent128.serving_state import ServingState, ServingStateError
from test_serving_state_lifecycle import HostTorch, Tensor


class Vector(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype).view(Vector)


def vector(value):
    return np.asarray(value).view(Vector)


class Pointer:
    def __init__(self, array, offset=0):
        self.array, self.offset = array, offset

    @classmethod
    def tensor(cls, value):
        array = value.data
        base = array
        while isinstance(base.base, np.ndarray):
            base = base.base
        offset = (array.ctypes.data-base.ctypes.data)//array.itemsize
        return cls(base.reshape(-1), offset)

    def __add__(self, offset):
        return Pointer(self.array, self.offset+offset)


class Kernel:
    def __init__(self, body, language, options):
        self.body, self.language, self.options = body, language, options
        self.launches = 0

    def __getitem__(self, grid):
        def launch(*args, **constants):
            args = tuple(Pointer.tensor(value) if isinstance(value, Tensor) else value for value in args)
            for block in range(grid[0]):
                self.language.block = block
                self.body(*args, **constants)
            self.launches += 1
        return launch


def real_body_kernel():
    """Decorate the production kernel with a CPU launcher and memory ops."""
    language = types.ModuleType("triton.language")
    language.constexpr, language.int32, language.int64 = object, np.int32, np.int64
    language.program_id = lambda axis: language.block
    language.arange = lambda low,high: vector(np.arange(low,high,dtype=np.int64))
    language.full = lambda shape,value,dtype: vector(np.full(shape,value,dtype=dtype))
    language.static_range = range
    language.where = lambda mask,left,right: vector(np.where(mask,left,right))
    language.minimum = lambda a,b: vector(np.minimum(a,b))
    language.maximum = lambda a,b: vector(np.maximum(a,b))
    def load(pointer, *, mask, other):
        mask = np.asarray(mask,bool)
        indices = np.asarray(pointer.offset,np.int64)
        selected = indices[mask]
        assert np.all((selected>=0)&(selected<len(pointer.array))), "Unmasked out-of-bounds load"
        safe = np.where(mask,indices,0)
        return vector(np.where(mask,pointer.array[safe],other))
    def store(pointer, value, *, mask):
        mask = np.asarray(mask,bool)
        indices = np.asarray(pointer.offset,np.int64)
        selected = indices[mask]
        assert np.all((selected>=0)&(selected<len(pointer.array))), "Unmasked out-of-bounds store"
        pointer.array[selected] = np.broadcast_to(value,indices.shape)[mask]
    language.load, language.store = load, store
    triton = types.ModuleType("triton")
    triton.language = language
    def jit(function=None, **options):
        decorate = lambda body: Kernel(body,language,options)
        return decorate(function) if function is not None else decorate
    triton.jit = jit
    routes._default_kernel_factory.cache_clear()
    try:
        with patch.dict(sys.modules,{"triton":triton,"triton.language":language}):
            return routes._default_kernel_factory()
    finally:
        routes._default_kernel_factory.cache_clear()


class ServingRoutesTests(unittest.TestCase):
    def setUp(self):
        self.stride_patch = patch.object(Tensor,"stride",
            lambda value: tuple(step//value.data.itemsize for step in value.data.strides),create=True)
        self.stride_patch.start()
        self.addCleanup(self.stride_patch.stop)
        self.kernel = real_body_kernel()
        self.torch = HostTorch()
        self.capture = False
        self.torch.npu = types.SimpleNamespace(is_current_stream_capturing=lambda:self.capture)

    def prepared(self, requests, capacity=512):
        table_capacity = max(requests+2,4)
        t = self.torch
        banks = t.full((table_capacity,),-1,dtype=t.int32,device="npu:0")
        epochs = t.full((table_capacity,),-1,dtype=t.int64,device="npu:0")
        banks.data[:requests] = np.arange(requests,dtype=np.int32)[::-1]
        epochs.data[:requests] = 2**40+np.arange(requests)
        outputs = [t.full((capacity,),111,dtype=dtype,device="npu:0")
                   for dtype in (t.int32,t.int64,t.int64,t.bool,t.int64)]
        prepared = routes.PreparedServingRoutes(torch_module=t,request_banks=banks,request_epochs=epochs,
            banks=outputs[0],positions=outputs[1],epochs=outputs[2],valid=outputs[3],indices=outputs[4],
            kernel_factory=lambda:self.kernel)
        return prepared,outputs,banks,epochs

    @staticmethod
    def strided(values,dtype,stride=2):
        values = np.asarray(values)
        backing = np.empty(len(values)*stride,dtype=values.dtype)
        backing[::stride] = values
        return Tensor(backing[::stride],dtype)

    def assert_reference(self, prepared, outputs, tables, inputs, requests, count):
        pos = inputs["positions"].data.astype(np.int64)
        direct = inputs["token_to_req"]
        index = (direct.data.astype(np.int64) if direct is not None else
                 np.searchsorted(inputs["query_start_loc"].data[1:],np.arange(count),side="right"))
        active = (index>=0)&(index<requests)&(pos>=0)
        if inputs["valid"] is not None:
            active &= inputs["valid"].data
        if inputs["num_actual_tokens"] is not None:
            active &= np.arange(count)<inputs["num_actual_tokens"]
        clamped = np.clip(index,0,prepared.table_capacity-1)
        expected = (np.where(active,tables[0].data[clamped],-1),np.where(active,pos,-1),
                    np.where(active,tables[1].data[clamped],-1),active,clamped)
        for value,reference in zip(outputs,expected):
            np.testing.assert_array_equal(value.data[:count],reference)

    def test_actual_kernel_matches_independent_reference_across_shapes_masks_and_strides(self):
        rng = np.random.default_rng(41)
        count = 257  # Three blocks exercise the final masked partial block.
        for requests in (0,1,3,8,16):
            ends = np.r_[0,np.cumsum(rng.integers(0,17,requests))].astype(np.int32)
            for direct in (False,True):
                for has_valid in (False,True):
                    for actual in (None,0,129):
                        with self.subTest(requests=requests,direct=direct,valid=has_valid,actual=actual):
                            prepared,outputs,banks,epochs = self.prepared(requests)
                            inputs = dict(positions=self.strided(rng.integers(-2,200,count),self.torch.int64),
                                query_start_loc=None if direct else self.strided(ends,self.torch.int32),
                                token_to_req=self.strided(rng.integers(-2,requests+3,count),self.torch.int32) if direct else None,
                                valid=self.strided(rng.integers(0,2,count).astype(bool),self.torch.bool,3) if has_valid else None,
                                num_actual_tokens=actual)
                            tail = tuple(value.data[count:].copy() for value in outputs)
                            prepared.build(**inputs,requests=requests,count=count)
                            self.assert_reference(prepared,outputs,(banks,epochs),inputs,requests,count)
                            for value,original in zip(outputs,tail):
                                np.testing.assert_array_equal(value.data[count:],original)

    def test_warmed_capture_consumes_changed_values_and_actual_count_without_respecialization(self):
        prepared,outputs,banks,epochs = self.prepared(2)
        inputs = dict(positions=self.strided([9,8,7,6,5,4,3],self.torch.int64),
            query_start_loc=self.strided([0,3,6],self.torch.int32),token_to_req=None,
            valid=self.strided([True]*7,self.torch.bool),num_actual_tokens=7)
        self.capture = True
        with self.assertRaisesRegex(routes.RouteBuildError,"Warm this"):
            prepared.build(**inputs,requests=2,count=7)
        self.assertEqual(self.kernel.launches,0)
        self.capture = False
        prepared.build(**inputs,requests=2,count=7)
        self.capture = True
        inputs["positions"].data[:] = [1,-1,2,30,29,28,27]
        inputs["query_start_loc"].data[:] = [0,0,5]
        inputs["valid"].data[3] = False
        for actual in (0,1,5):
            inputs["num_actual_tokens"] = actual
            prepared.build(**inputs,requests=2,count=7)
            self.assert_reference(prepared,outputs,(banks,epochs),inputs,2,7)
        self.assertEqual(len(prepared.warmed),1)
        self.assertEqual(self.kernel.options["do_not_specialize"],["NumActual"])

    def test_prefill_sized_routes_match_reference_with_32_requests_and_strided_inputs(self):
        for count in (1024,8192):
            with self.subTest(tokens=count,requests=32):
                requests = 32
                prepared,outputs,banks,epochs = self.prepared(requests,capacity=count+17)
                boundaries = np.linspace(0,count,requests+1,dtype=np.int32)
                boundaries[5] = boundaries[4]  # An interior empty request.
                positions = np.arange(count,dtype=np.int64)
                positions[::17] = -1
                valid = np.ones(count,dtype=bool)
                valid[::23] = False
                inputs = dict(positions=self.strided(positions,self.torch.int64),
                    query_start_loc=self.strided(boundaries,self.torch.int32),
                    token_to_req=None,valid=self.strided(valid,self.torch.bool,3),
                    num_actual_tokens=count-7)
                tails = tuple(value.data[count:].copy() for value in outputs)
                # Execute the actual production body across8/64 blocks, rather
                # than a second implementation of its binary-search logic.
                prepared.build(**inputs,requests=requests,count=count)
                self.assert_reference(prepared,outputs,(banks,epochs),inputs,requests,count)
                for value,tail in zip(outputs,tails):
                    np.testing.assert_array_equal(value.data[count:],tail)

    def make_state(self, enabled):
        return ServingState(request_pool_size=4,max_tokens=32,max_query_per_request=8,
            device="npu:0",torch_module=self.torch,fused_routes=enabled,
            route_kernel_factory=lambda:self.kernel)

    def test_state_routes_match_original_and_keep_lane_storage_and_scheduler_validation(self):
        old,new = self.make_state(False),self.make_state(True)
        for state in (old,new):
            state.register_layer("layer")
        positions = self.torch.tensor([4,3,2,-1,8,7])
        boundaries = self.torch.tensor([0,2,5],dtype=self.torch.int32)
        valid = self.torch.tensor([True,False,True,True,True,True],dtype=self.torch.bool)
        kwargs = dict(positions=positions,query_start_loc=boundaries,valid=valid,
                      num_actual_tokens=5,request_starts={"a":0,"b":0})
        allocation_count = self.torch.allocations
        expected,actual = old.bind_step(("a","b"),**kwargs),new.bind_step(("a","b"),**kwargs)
        for name in ("token_ring_slots","token_positions","token_request_epochs","token_valid"):
            np.testing.assert_array_equal(getattr(actual,name).data,getattr(expected,name).data)
        self.assertEqual(self.torch.allocations,allocation_count)
        lane = new.routing_lane("draft")
        self.assertTrue(lane.fused_routes)
        self.assertIs(lane.requests,new.requests)
        self.assertFalse(np.shares_memory(lane.token_positions.data,new.token_positions.data))
        lane.bind_step(("a","b"),**kwargs)
        self.assertTrue(new.route_configuration()["enabled"])
        self.assertEqual(new.route_configuration()["kernel_launches_per_build"],1)
        before = self.kernel.launches
        with self.assertRaises(ServingStateError):
            new.bind_step(("nonzero",),positions=self.torch.tensor([3]),
                query_start_loc=self.torch.tensor([0,1]),request_starts={"nonzero":3})
        self.assertEqual(self.kernel.launches,before)

    def test_environment_is_read_once_and_lanes_inherit_the_owner_choice(self):
        with patch.dict(os.environ,{"SFA_RECENT128_FUSED_ROUTES":"1"}):
            state = ServingState(request_pool_size=2,max_tokens=8,max_query_per_request=4,
                device="npu:0",torch_module=self.torch,route_kernel_factory=lambda:self.kernel)
        with patch.dict(os.environ,{"SFA_RECENT128_FUSED_ROUTES":"0"}):
            lane = state.routing_lane("target")
        self.assertTrue(state.fused_routes)
        self.assertTrue(lane.fused_routes)
        with patch.dict(os.environ,{"SFA_RECENT128_FUSED_ROUTES":"0"}), \
             patch.object(routes,"_default_kernel_factory",side_effect=AssertionError("OFF imported Triton")):
            default = ServingState(request_pool_size=2,max_tokens=8,max_query_per_request=4,
                device="npu:0",torch_module=self.torch)
        self.assertFalse(default.fused_routes)

    def test_preflight_checks_optional_compiler_api_without_device_work(self):
        from sfa_recent128 import serving_runtime
        config = types.SimpleNamespace(source_root="/source",library_dir="/library",
                                       single_pass_kernel="batched_kv_split4")
        for setting in ("0","1"):
            with self.subTest(setting=setting), patch.dict(os.environ,{"SFA_RECENT128_FUSED_ROUTES":setting}), \
                 patch.object(routes,"_default_kernel_factory",return_value=object()) as factory, \
                 patch.object(serving_runtime,"_preflight_serving",return_value=({"checked":True},None)):
                self.assertEqual(serving_runtime.preflight_serving(config),{"checked":True})
                self.assertEqual(factory.call_count,int(setting))
        with patch.dict(os.environ,{"SFA_RECENT128_FUSED_ROUTES":"invalid"}), \
             patch.object(serving_runtime,"_preflight_serving") as cached:
            with self.assertRaisesRegex(RuntimeError,"must be 0 or 1"):
                serving_runtime.preflight_serving(config)
            cached.assert_not_called()


if __name__ == "__main__":
    unittest.main()
