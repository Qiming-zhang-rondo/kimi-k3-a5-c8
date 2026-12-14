"""Single-host EP8 HCCL + SymmBuffer initialization only, without weights or MegaMoE kernel launches.

DG_HCCL_TRACE=1 torchrun --standalone --nproc-per-node=8 tests/hccl_init.py --buffers reuse
Use a fresh --output-dir per run. Success requires eight rank files with status "ok".
An interrupted process leaves its last stage. SymmBuffer itself barriers on fresh leases.
"""
import argparse
import ctypes
import json
import os
import re
import sys
import time
from pathlib import Path

from ep8_comm import make_buffer, warmup

MMA = {'w8': 'fp8xfp8+fp8xfp8', 'w2': 'fp8xmxfp2+fp8xmxfp2'}
FLAGS = ('DG_HCCL_TRACE', 'HCCL_BUFFSIZE', 'HCCL_EXEC_TIMEOUT', 'HCCL_CONNECT_TIMEOUT',
         'HCCL_OP_BASE_FFTS_MODE_ENABLE', 'HCCL_DETERMINISTIC', 'ASCEND_LAUNCH_BLOCKING')


def hcomm_version():
    # HCCL's channel setup checks the hcomm package version using the same API.
    # Keep this query informational to allow comparison with the actual acquire result.
    try:
        query = ctypes.CDLL('libascendcl.so').aclsysGetVersionStr
        query.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        query.restype = ctypes.c_int
        version = ctypes.create_string_buffer(1024)
        rc = query(ctypes.create_string_buffer(b'hcomm'), version)
        value = version.value.decode('ascii', errors='replace')
        return dict(rc=rc, version=value if rc == 0 and re.fullmatch(r'[0-9][.0-9A-Za-z-]{1,47}', value) else None)
    except (AttributeError, OSError) as exc:
        return dict(unavailable=type(exc).__name__)


def has_wait_symbol():
    # Inspect the library *already loaded* by this worker. Do not open the GE plugin.
    try:
        stdlib = ctypes.CDLL("libstdc++.so.6", mode=os.RTLD_NOLOAD)
        lookup = ctypes.CDLL(None).dlvsym
        lookup.restype = ctypes.c_void_p
        lookup.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p)
        symbol = b'_ZNSt18condition_variable4waitERSt11unique_lockISt5mutexE'
        return bool(lookup(stdlib._handle, symbol, b'GLIBCXX_3.4.30'))
    except (AttributeError, OSError):
        return None


def error_summary(exc):
    # Keep only known API names and short error codes. No raw exception,
    # traceback, data pointers, paths, peer addresses or communicator names.
    text = str(exc)
    api = re.search(r'\b(?:Hccl|aclrt)[A-Za-z0-9_]{1,64}(?=\s*\()', text)
    code = re.search(r'(?i)\b(?:failed|error code|ret(?:urn)?|result)\s*[:=]\s*(-?\d{1,8})\b', text)
    tags = [tag for tag in ('UBMEM', 'out of memory', 'timeout', 'undefined symbol', 'HCCL_E_',
                            'single-host EP8', 'one-hot sum mismatch', 'Dry run', 'Unexpected lease sharing')
            if tag.lower() in text.lower()]
    return dict(type=type(exc).__name__, api=api[0] if api else None, code=code[1] if code else None, tags=tags)


def run(args):
    rank = int(os.environ['RANK'])
    local = int(os.environ['LOCAL_RANK'])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f'rank-{rank}.json'
    start = time.monotonic()
    flags = {k: os.environ[k] for k in FLAGS if re.fullmatch(r'\d{1,8}', os.getenv(k, ''))}
    flags['DG_HCCL_DESC'] = 'full'
    for key, choices in [('DG_HCCL_DESC', ('full', 'legacy', 'minimal')),
                         ('HCCL_OP_EXPANSION_MODE', ('HOST', 'AI_CPU', 'AIV', 'CCU_MS', 'CCU_SCHED'))]:
        if os.getenv(key) in choices:
            flags[key] = os.environ[key]
    ports = os.getenv('HCCL_NPU_SOCKET_PORT_RANGE')
    flags['npu_ports'] = 'unset' if not ports else ('auto' if ports == 'auto' else 'explicit')
    report = dict(transport=args.transport, warmup=args.warmup, rank=rank, local_rank=local,
                  capacity=args.capacity, buffers=args.buffers, flags=flags, status='running',
                  stages=[], versions={'python': sys.version.split()[0]})
    for key in ('W2_SOURCE_ID', 'W2_REVISION'):
        value = os.getenv(key, '')
        if re.fullmatch(r'[0-9a-f]{7,64}|archive', value):
            report[key] = value

    def log(stage, **details):
        event = dict(stage=stage, elapsed_ms=round((time.monotonic() - start) * 1000, 2), **details)
        report['stages'].append(event)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2) + '\n')
        tmp.replace(path)
        print(f'HCCL_INIT rank={rank} {json.dumps(event)}', flush=True)

    try:
        log('check_ep8')
        if int(os.environ['WORLD_SIZE']) != 8 or int(os.environ['LOCAL_WORLD_SIZE']) != 8 or rank != local:
            raise ValueError('Expected single-host EP8')
        log('import_torch')
        import torch
        import torch.distributed as dist
        import torch_npu

        report['versions'].update(torch=torch.__version__, torch_npu=getattr(torch_npu, '__version__', None),
                                  cann=getattr(torch.version, 'cann', None))
        report['versions'].update(hcomm=hcomm_version(), has_wait_3_4_30=has_wait_symbol())
        log('bind_device')
        torch.set_num_threads(1)
        torch.npu.set_device(local)
        log('init_hccl')
        dist.init_process_group('hccl')
        if args.warmup:
            log('all_reduce')
            warmup(torch, dist, rank)
            log('all_reduce_ok')

        log('import_deep_gemm')
        import deep_gemm as dg

        report['versions']['deep_gemm'] = getattr(dg, '__version__', None)
        if dg._C.get_dry_run():
            raise RuntimeError('Dry run cannot validate registration')
        owners = []
        if args.buffers in ('bare', 'tiny'):
            log('comm_name')
            group = dist.group.WORLD
            name = group._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
            if args.buffers == 'bare':
                log('acquire_bare')
                count = dg._C._probe_aiv_channels(name, rank, 8)
                if count != 7:
                    raise RuntimeError('Unexpected UBMEM channel count')
                log('channels_ok', peers=count)
            else:
                size = 2 * 1024 * 1024
                log('register_tiny', requested_bytes=size)
                handle = dg._C.SymmBuffer(rank, 8, name, size)
                # The C++ constructor validates the tag, size and address of each peer.
                log('mapped_tiny', peers=7)
            torch.npu.synchronize()
            dist.barrier()
            if args.buffers == 'tiny':
                del handle
            order = ()
        else:
            order = ('w8', 'w2') if args.buffers in ('both', 'reuse') else (args.buffers,)
        for index, name in enumerate(order, 1):
            base = owners[0] if index == 2 and args.buffers == 'reuse' else None
            meta = dict(index=index, name=name, mma_type=MMA[name], reuse=base is not None)
            log('layout', **meta)
            size, _ = dg._C.get_symm_buffer_size_for_mega_moe(
                8, 512, args.capacity, 12, 1536, 1536, MMA[name], 'situglu', 1, False, True)
            log('create_buffer', requested_bytes=size, **meta)
            buf = make_buffer(dg, dist.group.WORLD, args.capacity, MMA[name], base=base, transport=args.transport)
            if index == 2 and (owners[0].handle is buf.handle) != (base is not None):
                raise RuntimeError('Unexpected lease sharing')
            owners.append(buf)
            log('buffer_ok', allocated_bytes=buf.num_bytes, **meta)

        log('release_buffers')
        torch.npu.synchronize()
        for buf in reversed(owners):
            buf.destroy()
        log('destroy_group')
        dist.destroy_process_group()
        report['status'] = 'ok'
        log('complete')
        return 0
    except Exception as exc:
        # One failed registration may strand peers inside the constructor.
        # Let torchrun tear down the group without another collective.
        report['status'] = 'failed'
        log('failed', during=report['stages'][-1]['stage'], error=error_summary(exc))
        return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--buffers', choices=['w2', 'w8', 'both', 'reuse', 'bare', 'tiny'], default='reuse',
                        help='both keeps W8 live through W2 allocation, reuse borrows W8 storage for W2')
    parser.add_argument('--no-warmup', action='store_false', dest='warmup',
                        help='Skip all-reduce to reproduce the original initialization order')
    parser.add_argument('--transport', choices=['hccl', 'ipc'], default='hccl',
                        help='Use AIV HCCL channels or single-node ACL IPC for the workspace')
    parser.add_argument('--capacity', type=int, default=4096)
    parser.add_argument('--output-dir', type=Path, default=Path('results/hccl-init'))
    args = parser.parse_args()
    if args.transport == 'ipc' and args.buffers in ('bare', 'tiny'):
        parser.error('bare and tiny probe HCCL channels only')
    if not 1 <= args.capacity <= 4096:
        parser.error('--capacity must be in [1, 4096]')
    sys.exit(run(args))
