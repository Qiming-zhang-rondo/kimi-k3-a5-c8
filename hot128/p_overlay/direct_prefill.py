"""Direct Hot128 P reader lifecycle. The owning SharedPrefill serializes streams."""
import ctypes
import logging
import os
from pathlib import Path

_LOG = logging.getLogger(__name__)


def enabled():
    return (os.environ.get('SFA_HOT128_DIRECT_CHUNK') == '1' and
            os.environ.get('REQUEST_PD_ROLE') == 'prefill' and
            os.environ.get('SFA_SHARED_P') == '1')


class ChunkSource:
    def __init__(self, owner, dll):
        self.owner = owner
        self.pending = None
        self.reads = self.commits = self.small = self.early = self.other = 0
        self.aborted = self.store_only = 0
        self.seen = set()
        if dll is None:
            path = Path(os.getenv('SFA_SHARED_P_LIBDIR', '/bundle/reader/candidate'))
            dll = ctypes.CDLL(str(path/('libhot128_chunk_queue.so' if owner.enqueue else
                                        'libhot128_chunk.so')), mode=ctypes.RTLD_LOCAL)
        self.dll = dll
        self.launch = dll.Hot128FixedCommitQueue if owner.enqueue else dll.Hot128FixedCommit
        self.launch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)] + [ctypes.c_uint32]*5
        self.launch.restype = ctypes.c_int
        self.copy = dll.Hot128FixedCaptureQueue if owner.enqueue else dll.Hot128FixedCapture
        self.copy.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)] + [ctypes.c_uint32]*7
        self.copy.restype = ctypes.c_int
        _LOG.info('HOT128_CHUNK_ACTIVE window=128 history=128 max_chunk=1024 work=0 local_T_min=1')

    def capture(self, dest, commands):
        x,y,route,h,rows,ls,rs,_=self.pending
        slots,width=dest.position_tags.shape
        jobs=int(commands.shape[0])
        if width not in (4,128) or not 0<jobs<=slots or tuple(commands.shape)!=(jobs,4):
            raise RuntimeError("Invalid APC/MTP snapshot descriptors")
        tensors=(x,y,route,h.latent,h.rope,h.position_tags,h.epoch_tags,
                 dest.latent,dest.rope,dest.position_tags,dest.epoch_tags,commands)
        stream=self.owner.stream()
        for v in tensors:
            if v.device!=x.device:
                raise RuntimeError("Snapshot device mismatch")
            if self.stream!=self.owner.stream_id(stream):
                v.record_stream(stream)
        ptrs=(ctypes.c_void_p*12)(*(v.data_ptr() for v in tensors))
        rc=self.copy(None if self.owner.enqueue else stream.npu_stream,ptrs,
                     self.owner.pools,rows,ls,rs,jobs,slots,width)
        if rc:
            raise RuntimeError(f"Hot128 snapshot rejected ({rc})")

    def begin(self, lane, local, x, y, route, history, rows, ls, rs, active):
        if self.pending is not None:
            raise RuntimeError('Previous P chunk still live')
        if local<=0 or history.latent.shape[1]!=128:
            raise RuntimeError("Fixed P input geometry mismatch")
        if not local <= rows <= 32000:
            raise RuntimeError('Bad local/global chunk size')
        # Views, never reshape/copy. Keep strong references through final commit.
        self.pending = (x.view(rows,512), y.view(rows,64), route, history, rows, ls, rs, active)
        self.was_read = False
        self.local = local
        self.stream = self.owner.stream_id(self.owner.previous)
        return True

    def read_inputs(self, t):
        if self.pending is None:
            return None
        if t != self.local:
            raise RuntimeError('P DSACP query view changed before read')
        x,y,route,h,*_ = self.pending
        return h.latent,h.rope,h.position_tags,h.epoch_tags,x,y,route

    def complete_read(self, entry):
        if self.pending is None or entry not in ('qsfa_recent128_chunk','qsfa_recent128_chunk_nopack','qsfa_recent128_chunk_prefill_nopack',
            'qsfa_recent128_chunk_split','qsfa_recent128_chunk_split_nopack'):
            raise RuntimeError('Direct P launch missing')
        self.was_read = True
        self.reads += 1
        if entry not in self.seen:
            self.seen.add(entry)
            _LOG.info('HOT128_CHUNK_READ entry=%s local_T=%d global_T=%d',entry,self.local,self.pending[4])

    def finish(self, success):
        if self.pending is None:
            return
        x,y,route,h,rows,ls,rs,active = self.pending
        try:
            if not success:
                self.aborted += 1
                return
            stream = self.owner.stream()
            self.owner._order(stream)
            tensors = (x,y,route,h.latent,h.rope,h.position_tags,h.epoch_tags)
            if self.stream != self.owner.stream_id(stream):
                for v in tensors:
                    v.record_stream(stream)
            self.owner.capture_destinations()
            ptrs = (ctypes.c_void_p*7)(*(v.data_ptr() for v in tensors))
            rc = self.launch(None if self.owner.enqueue else stream.npu_stream, ptrs,
                             self.owner.pools, rows, ls, rs, active)
            if rc:
                raise RuntimeError(f'Hot128 history commit rejected ({rc})')
            self.commits += 1
            self.store_only += int(not self.was_read)
            if self.commits == 1:
                _LOG.info('HOT128_CHUNK_COMMIT entry=hot128_commit_history rows=%d',rows)
        finally:
            self.pending = None

    def report(self):
        return dict(chunk_history=128,chunk_work=0,chunk_apc=self.owner.early_copies,
                    chunk_mtp_undo=self.owner.undo_count,chunk_reads=self.reads, chunk_commits=self.commits,
                    chunk_entries=sorted(self.seen), chunk_store_only=self.store_only,
                    chunk_fallback_small=self.small, chunk_fallback_apc=self.early,
                    chunk_fallback_other=self.other, chunk_aborted=self.aborted)
