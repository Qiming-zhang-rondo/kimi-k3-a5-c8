"""Compile or verify the two P extensions without opening an NPU device."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

ROOT = Path('/bundle')
LIB = ROOT / 'reader/candidate'
KEYS = ('_batched_kv_split_nopack','batched_kv_split4')


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build',type=Path,help='A new folder, omit for verification only')
    args = ap.parse_args()
    if list(Path('/dev').glob('davinci*')):
        raise RuntimeError('Use a CPU-only container')
    os.environ.update(REQUEST_PD_ROLE='prefill',SFA_SHARED_P='1',SFA_HOT128_DIRECT_CHUNK='1',
                      SFA_HOT128_PREFILL_FAST='1',SFA_RECENT128_DIRECT_QUERY='1',
                      SFA_SHARED_P_LIBDIR=str(LIB))
    import torch
    import torch_npu
    import torch.utils.cpp_extension as cpp
    from sfa_recent128 import serving_reader as reader
    print('serving source',reader.__file__, flush=True)
    for entry in ('libhot128_chunk.so','libhot128_chunk_queue.so'):
        lib=ctypes.CDLL(str(LIB/entry),mode=ctypes.RTLD_LOCAL)
        expected=('Hot128FixedCaptureQueue','Hot128FixedCommitQueue') if '_queue.' in entry else (
            'Hot128PrefillLaunchNoPack','Hot128ChunkLaunchNoPack','Hot128ChunkLaunchPacked',
            'Hot128ChunkLaunchNoPackSplit','Hot128ChunkLaunchPackedSplit')
        for name in expected:
            getattr(lib,name)
        print('RESOLVED',entry,fingerprint(LIB/entry),flush=True)
    env=dict(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
             python=sys.implementation.cache_tag, cxx11=bool(torch._C._GLIBCXX_USE_CXX11_ABI))
    print('ABI',env,flush=True)
    results={}
    if args.build:
        args.build.mkdir(exist_ok=False)
    for key in KEYS:
        if args.build:
            obj=reader.load_bridge(str(ROOT),str(LIB),key)
        else:
            # Exercise the installed VA path. Compiling here would hide a cache miss.
            with patch.object(cpp,'load',side_effect=RuntimeError('Unexpected JIT')):
                obj=reader.load_bridge(str(ROOT),str(LIB),key)
        info=dict(obj._serving_build_identity)
        meta=info.pop('configuration')
        if key==KEYS[0] and not meta.get('large_t_direct_query'):
            raise RuntimeError('No large T support')
        if info.get('chunk_library_sha256')!=fingerprint(LIB/'libhot128_chunk.so'):
            raise RuntimeError('Wrong selected library')
        name='qsfa_serving_'+hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:20]
        so=Path(obj.__file__).resolve()
        if so.name!=name+'.so':
            raise RuntimeError('Different bridge '+str(so))
        if args.build:
            shutil.copyfile(so,args.build/so.name)
        elif so.parent != LIB/'pfast':
            raise RuntimeError('Unexpected module location')
        results[key]=dict(name=name,sha256=fingerprint(so),identity=info)
        print('BRIDGE',key,'ABI',meta['abi_version'],'source',str(so),'sha256',fingerprint(so),flush=True)
    if not args.build:
        from types import SimpleNamespace
        from sfa_recent128.serving_runtime import preflight_serving
        cfg = SimpleNamespace(source_root=str(ROOT),library_dir=str(LIB),single_pass_kernel=KEYS[1])
        env_flags = dict(SFA_RECENT128_EXPECT_B_READER='1',SFA_RECENT128_FUSED_ROUTES='1',
                         SFA_RECENT128_FUSED_QUERY_PACK='1',
                         SFA_RECENT128_EXPECT_LIBRARY_SHA256=fingerprint(LIB/'libqsfa_recent128_direct.so'))
        with patch.dict(os.environ,env_flags),patch.object(cpp,'load',side_effect=RuntimeError('Unexpected VA JIT')):
            match=preflight_serving(cfg)
        if match['direct_query_configuration']['abi_version']!=3 or not match['direct_query_configuration']['large_t_direct_query']:
            raise RuntimeError('VA did not report the large T separate query ABI')
        print('PASS VA preflight, B reader, ABI3 NoPack, large T, full P flags',flush=True)
    if torch.npu.is_initialized():
        raise RuntimeError('Unexpected NPU initialization')
    record=json.dumps(dict(env=env,bridges=results),sort_keys=True,indent=2)+'\n'
    if args.build:
        (args.build/'manifest.json').write_text(record)
    elif record!=(LIB/'pfast/manifest.json').read_text():
        raise RuntimeError('Loaded modules differ from build')
    print('PASS','build' if args.build else 'loaded without JIT','NPU initialized = False',flush=True)


if __name__=='__main__':
    main()
