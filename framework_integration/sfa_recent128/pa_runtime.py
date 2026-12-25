"""Opt-in split NoPack mapper. No CPU tensor value reads in the NPU graph."""
import ctypes as ct
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path('/opt/hot128-pa')
LIB = ROOT / "libs/candidate"
PINS = {"libqsfa_recent128_direct.so": "c06efbedc7d8078f969420b5a83656e6a0554c054dce2a15fc986615bf590e0d",
        "libphysical.so":"ce8775e00a45b281c96d0208390445f04ff92f95c0567b17cbf59cdb25801c6f",
        "libbatch.so":"d5bebd318ff5e235102f6c47ad169a941eade87840931484543995a8c4f9fb8e"}


def eligible(enabled, heads, t, b, pages, columns):
    return (enabled and heads == 64 and 1 <= b <= t <= 8 and 16 <= pages <= 1 << 24
            and 1 <= columns <= min(4096, pages)
            and (b == 1 or (b,t) in ((2,8),(8,8),(4,4),(3,6))))


def record(label, obj):
    directory = Path('/work/diag')
    path = directory / ('pa-%s-%d.json' % (label, os.getpid()))
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,sort_keys=True,indent=2))
    os.replace(temp,path)


@lru_cache(None)
def libraries():
    from .serving_reader import load_bridge
    for name,sha in PINS.items():
        if hashlib.sha256((LIB/name).read_bytes()).hexdigest()!=sha:
            raise RuntimeError('Unexpected PA file '+name)
    bridge=load_bridge(str(ROOT),str(LIB),'_batched_kv_split_nopack')
    reader=ct.CDLL(str(LIB/'libqsfa_recent128_direct.so'))
    ext=ct.CDLL(bridge.__file__, mode=os.RTLD_LOCAL|os.RTLD_NOW)
    sym='QsfaBatchedKvSplitLaunchNoPack'
    lhs=ct.cast(getattr(ext,sym),ct.c_void_p).value
    rhs=ct.cast(getattr(reader,sym),ct.c_void_p).value
    if (not lhs or lhs!=rhs or reader.QsfaPhysicalReaderVersion()!=1
        or reader.QsfaBatchedKvSplitNoPackAbiVersion()!=3
        or hasattr(reader,'QsfaMxQkVersion') or hasattr(reader,'QsfaLogicalPairVersion')):
        raise RuntimeError('PA reader symbol, ABI or variant mismatch')
    funcs=[]
    for name,symbol,ptrs,sizes in [('libphysical.so','Hot128Physical',5,2),
                                    ('libbatch.so','Hot128PhysicalBatched',6,3)]:
        fn=getattr(ct.CDLL(str(LIB/name)),symbol)
        fn.argtypes=[ct.c_void_p]*ptrs+[ct.c_int64]*sizes
        fn.restype=ct.c_int
        funcs.append(fn)
    record('loaded',dict(paths=str(LIB),pins=PINS,abi=3,physical=1,same_address=True,
                         bridge=bridge.__file__,pid=os.getpid()))
    return bridge, funcs


class Mapping:
    def __init__(self, torch, device, t, b, columns):
        self.bridge,funcs=libraries()
        self.t, self.b, self.columns=t,b,columns
        self.launch=funcs[int(b>1)]
        self.out=torch.full((t,1,2048), -1, device=device, dtype=torch.int32)
        self.positions=torch.empty(t,device=device,dtype=torch.int64)
        self.calls=0

    def map(self, torch, raw, positions, table, qcum):
        if not positions.is_contiguous() or positions.dtype != torch.int64:
            self.positions.copy_(positions)
            positions=self.positions
        stream=torch.npu.current_stream(raw.device).npu_stream
        if self.b==1:
            rc=self.launch(stream,raw.data_ptr(),positions.data_ptr(),table.data_ptr(),
                           self.out.data_ptr(),self.t,self.columns)
        else:
            rc=self.launch(stream,raw.data_ptr(),positions.data_ptr(),table.data_ptr(),
                           qcum.data_ptr(),self.out.data_ptr(),self.t,self.b,self.columns)
        if rc:
            raise RuntimeError('Physical TopK launcher failed: '+str(rc))
        self.calls+=1
        return self.out


# Read each graph scratch once on explicit requests. No query or generated text is stored.
_checks=0
def snapshot(state):
    global _checks
    if _checks >= 6:
        return
    _checks += 1
    if _checks not in (3,6):
        return
    import torch
    if torch.npu.is_current_stream_capturing():
        return
    torch.npu.synchronize(state.device)
    rows, seen = [],set()
    for reader in state.runtime_readers:
        for scratch in reader.prepared.values():
            mapper=scratch.get("pa_mapper")
            if mapper is None or id(mapper) in seen:
                continue
            seen.add(id(mapper))
            buf=mapper.out.detach().cpu()
            rows.append(dict(t=mapper.t,b=mapper.b,columns=mapper.columns,dispatches=mapper.calls,
                             physical=int((buf>=0).sum()),hot=int((buf<=-2).sum()),
                             padding=int((buf==-1).sum()),
                             fault=any(bool(p.faults().cpu().any()) for p in scratch["direct_plans"])))
    record('sample%d'%_checks,dict(pid=os.getpid(),buckets=rows))
