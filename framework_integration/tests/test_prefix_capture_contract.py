"""Host-only pointer/geometry/fault contracts; no device imports or launches."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.prefix_capture import (
    CaptureLaunch, RestoreLaunch, POINTER_COLUMNS, PreparedPrefixCapture, PrefixCaptureError, capture_grid,
)


class Tensor:
    next_pointer = 0x10000000
    def __init__(self, shape, dtype, *, device="npu:0", values=None):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.values = values
        self.pointer = Tensor.next_pointer
        Tensor.next_pointer += 0x10000000
        self.contiguous = True
    def is_contiguous(self):return self.contiguous
    def data_ptr(self):return self.pointer


class HostTorch:
    int64, int32 = "torch.int64", "torch.int32"
    def tensor(self, values, *, dtype, device):
        return Tensor((len(values),len(values[0])),dtype,device=device,values=values)
    def zeros(self, shape, *, dtype, device):
        return Tensor(shape,dtype,device=device,values=[0]*shape[0])


class Kernel:
    def __init__(self):self.calls=[]
    def __getitem__(self, grid):
        def launch(*args, **kwargs):self.calls.append((grid,args,kwargs))
        return launch


def ring(pools, capacity):
    return SimpleNamespace(latent=Tensor((pools,capacity,512),"torch.bfloat16"),
        rope=Tensor((pools,capacity,64),"torch.bfloat16"),
        position_tags=Tensor((pools,capacity),"torch.int64"),
        epoch_tags=Tensor((pools,capacity),"torch.int64"))


def prepared(*, layers=2, block_rows=16, check_is_capture=None, restore_kernel_factory=None):
    sources={"layer"+str(i):ring(2,256) for i in range(layers)}
    destinations={key:ring(3,128) for key in sources}
    kernel=Kernel()
    capture=PreparedPrefixCapture(sources,destinations,slots=3,block_rows=block_rows,
        torch_module=HostTorch(),kernel_factory=lambda:kernel,
        restore_kernel_factory=restore_kernel_factory or Kernel,check_is_capture=check_is_capture)
    return capture,kernel,sources,destinations


def atomic_interleavings(initial, base, failures):
    """Every interleaving preserving each program's max-before-or ordering."""
    states=[0]*len(failures)
    def visit(word):
        if all(step==2 for step in states):
            yield word
            return
        for program,step in enumerate(states):
            if step==2:continue
            states[program]+=1
            updated=max(word,base) if step==0 else word | int(failures[program])
            yield from visit(updated)
            states[program]-=1
    return tuple(visit(initial))


class PrefixCaptureContractTests(unittest.TestCase):
    def test_import_is_lazy_and_geometry_covers_fixed_128_rows(self):
        code="import sys;sys.path.insert(0,"+repr(str(Path(__file__).resolve().parents[1]))+");" \
             "import sfa_recent128.prefix_capture;assert 'torch' not in sys.modules;assert 'triton' not in sys.modules"
        subprocess.run([sys.executable,"-c",code],check=True,capture_output=True)
        self.assertEqual(capture_grid(80),(80,8))
        self.assertEqual(capture_grid(2,32),(2,4))
        for bad in (0,3,64,True):
            with self.assertRaises(PrefixCaptureError):capture_grid(1,bad)

    def test_eight_column_pointer_table_and_one_launch_no_per_capture_zero(self):
        capture,kernel,sources,destinations=prepared()
        self.assertEqual(len(POINTER_COLUMNS),8)
        self.assertEqual(capture.pointers.shape,(2,8))
        for row,key in zip(capture.pointers.values,capture.layer_keys):
            actual=[getattr(owner,field).data_ptr() for owner in (sources[key],destinations[key])
                for field in ("latent","rope","position_tags","epoch_tags")]
            self.assertEqual(row,actual)
        faults=capture.faults
        proof=capture.capture(slot=2,source_bank=1,source_epoch=19,start=251,count=128)
        self.assertEqual(proof,CaptureLaunch(2,1,19,251,128,1))
        self.assertEqual(len(kernel.calls),1)
        grid,args,kwargs=kernel.calls[0]
        self.assertEqual(grid,(2,8))
        self.assertEqual(args[2:],(1,19,251,128,2,2))
        self.assertEqual(kwargs,{"CAPACITY":256,"BLOCK_ROWS":16})
        second=capture.capture(slot=2,source_bank=0,source_epoch=20,start=0,count=1)
        other=capture.capture(slot=0,source_bank=0,source_epoch=21,start=1,count=127)
        self.assertEqual((second.expected_fault_word,other.expected_fault_word),(4,2))
        self.assertIs(capture.faults,faults)
        self.assertEqual(faults.values,[0,0,0])

    def test_invalid_host_bounds_never_launch(self):
        capture,kernel,_,_=prepared()
        good=dict(slot=0,source_bank=0,source_epoch=1,start=0,count=128)
        for key,bad in (("slot",3),("source_bank",2),("source_epoch",0),("start",-1),
                        ("count",0),("count",129),("count",True),("start",1<<63),("source_epoch",1<<63)):
            with self.subTest(key=key,bad=bad):
                args=dict(good);args[key]=bad
                with self.assertRaises(PrefixCaptureError):capture.capture(**args)
        self.assertEqual(kernel.calls,[])

    def test_layer_shape_dtype_layout_and_alias_contracts(self):
        for defect in ("missing_layer","rope_width","dtype","contiguous","alias"):
            with self.subTest(defect=defect):
                sources={"layer":ring(2,256)};destinations={"layer":ring(3,128)}
                if defect=="missing_layer":destinations={}
                elif defect=="rope_width":sources["layer"].rope.shape=(2,256,32)
                elif defect=="dtype":destinations["layer"].latent.dtype="torch.float16"
                elif defect=="contiguous":sources["layer"].position_tags.contiguous=False
                elif defect=="alias":destinations["layer"].latent.pointer=sources["layer"].latent.pointer+2
                with self.assertRaises(PrefixCaptureError):
                    PreparedPrefixCapture(sources,destinations,slots=3,torch_module=HostTorch(),
                        kernel_factory=Kernel)

    def test_graph_lifecycle_and_serial_exhaustion_are_explicit(self):
        capture,kernel,_,_=prepared()
        capture._check_is_capture=lambda:True
        with self.assertRaisesRegex(PrefixCaptureError,"outside Graph"):
            capture.capture(slot=0,source_bank=0,source_epoch=1,start=0,count=1)
        capture._check_is_capture=lambda:False
        capture._serials[0]=(1<<30)-1
        with self.assertRaisesRegex(PrefixCaptureError,"serial exhausted"):
            capture.capture(slot=0,source_bank=0,source_epoch=1,start=0,count=1)
        self.assertEqual(kernel.calls,[])

    def test_fault_interleavings_never_clear_bad_or_keep_previous_generation_bad(self):
        for initial in (0,2,3,14,15):
            for failures in ((False,), (True,), (False,False), (False,True),
                             (True,False,True), (False,False,False)):
                results=atomic_interleavings(initial,16,failures)
                self.assertTrue(results)
                self.assertEqual(set(results),{16|int(any(failures))})
        proof=CaptureLaunch(0,0,1,0,128,8)
        self.assertTrue(proof.valid_fault_word(16))
        for wrong in (15,17,18,True,16.0):self.assertFalse(proof.valid_fault_word(wrong))

    def test_restore_is_one_launch_with_same_table_and_no_capture_fault_or_source_reset(self):
        factories=[]
        restore_kernel=Kernel()
        def factory():
            factories.append("restore")
            return restore_kernel
        capture,capture_kernel,sources,destinations=prepared(restore_kernel_factory=factory)
        self.assertEqual(factories,[])
        self.assertIsNone(capture._restore_kernel)
        proof=capture.capture(slot=2,source_bank=1,source_epoch=19,start=251,count=128)
        pointers,faults=capture.pointers,capture.faults
        pointer_values=[list(row) for row in pointers.values]
        serials=list(capture._serials)
        launch=capture.restore(slot=2,destination_bank=0,destination_epoch=91,
            start=251,count=128,source_epoch=19)
        self.assertEqual(launch,RestoreLaunch(2,0,91,251,128,19))
        self.assertEqual(factories,["restore"])
        self.assertEqual(len(restore_kernel.calls),1)
        grid,args,kwargs=restore_kernel.calls[0]
        self.assertEqual(grid,(2,8))
        self.assertIs(args[0],pointers)
        self.assertEqual(args[1:],(0,91,251,128,2,19))
        self.assertEqual(kwargs,{"CAPACITY":256,"BLOCK_ROWS":16})
        self.assertEqual(len(capture_kernel.calls),1)
        self.assertIs(capture.pointers,pointers)
        self.assertIs(capture.faults,faults)
        self.assertEqual(pointers.values,pointer_values)
        self.assertEqual(faults.values,[0,0,0])
        self.assertEqual(capture._serials,serials)
        self.assertEqual(proof.expected_fault_word,2)
        capture.restore(slot=0,destination_bank=1,destination_epoch=92,
            start=0,count=1,source_epoch=20)
        self.assertEqual(len(restore_kernel.calls),2)
        self.assertEqual(factories,["restore"])

    def test_restore_invalid_bounds_never_prepare_or_launch_kernel(self):
        factories=[]
        capture,capture_kernel,_,_=prepared(restore_kernel_factory=lambda:factories.append("called"))
        good=dict(slot=0,destination_bank=0,destination_epoch=1,start=0,count=128,source_epoch=1)
        for key,bad in (("slot",3),("slot",-1),("slot",True),("destination_bank",2),
                ("destination_bank",-1),("destination_bank",True),("destination_epoch",0),
                ("destination_epoch",True),("destination_epoch",1<<63),("source_epoch",0),
                ("source_epoch",True),("source_epoch",1<<63),("start",-1),("start",1<<63),
                ("start",True),("count",0),("count",129),("count",True),("count",1.0)):
            with self.subTest(key=key,bad=bad):
                kwargs=dict(good);kwargs[key]=bad
                with self.assertRaises(PrefixCaptureError):capture.restore(**kwargs)
        self.assertEqual(factories,[])
        self.assertEqual(capture_kernel.calls,[])
        self.assertIsNone(capture._restore_kernel)

    def test_restore_graph_and_overlapping_ring_contract_fail_before_lazy_factory(self):
        factories=[]
        capture,_,_,_=prepared(restore_kernel_factory=lambda:factories.append("called"))
        good=dict(slot=0,destination_bank=0,destination_epoch=1,start=0,count=128,source_epoch=1)
        capture._check_is_capture=lambda:True
        with self.assertRaisesRegex(PrefixCaptureError,"outside Graph"):
            capture.restore(**good)
        sources={"layer":ring(2,256)};destinations={"layer":ring(3,128)}
        sources["layer"].rope.pointer=sources["layer"].latent.pointer+2
        capture=PreparedPrefixCapture(sources,destinations,slots=3,torch_module=HostTorch(),
            kernel_factory=Kernel,restore_kernel_factory=lambda:factories.append("called"))
        with self.assertRaisesRegex(PrefixCaptureError,"Restore ring storage overlaps"):
            capture.restore(**good)
        self.assertEqual(factories,[])


if __name__=="__main__":unittest.main()
