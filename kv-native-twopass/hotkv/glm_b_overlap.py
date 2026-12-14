"""Fixed-input GLM BF16 Recent-128 schedules. All buffers live until replay ends."""
import ctypes as ct

from glm_ascend_reader import Reader
from glm_device import GateError

SERIAL = ("Bstore", "Bearly", "Bdirect")
DUAL = ("Bdual", "Bfull")
COMM = ("Bcomm", "Bhide", "Bone")


def check_tail(t, variant):
    """Prove the writer and the deferred cold publication have valid destinations."""
    b = variant.buffers
    keys = b["cold"].shape[0] * 128
    if variant.name != "B" or keys not in (4096, 8192) or len(variant.records) != 5:
        raise GateError("Hot-store requires B with K4096/8192")
    kv, rope, pos, epochs = variant._current
    for x, shape, dtype in ((kv, (4, 512), t.bfloat16), (rope, (4, 64), t.bfloat16),
                            (pos, (4,), t.int64), (epochs, (4,), t.int64)):
        if (x.device != b["cold"].device or tuple(x.shape) != shape or x.dtype != dtype
                or not x.is_contiguous() or x.data_ptr() % 32):
            raise GateError("Invalid current KV source")
    tail = list(range(keys - 4, keys))
    epoch = b["epochs"].item()
    pages = b["table"][0].cpu().tolist()
    if (sorted(pages) != list(range(keys // 128)) or pos.cpu().tolist() != tail
            or b["positions"].cpu().tolist() != tail or b["valid"].cpu().tolist() != [True] * 4
            or b["banks"].item() != 0 or b["qcum"].item() != 4 or b["kvlen"].item() != keys
            or epoch < 0 or epochs.cpu().tolist() != [epoch] * 4):
        raise GateError("Requires four live consecutive tail rows in bank 0 with one epoch")
    start = pages[-1] * 128 + 124
    for i, (cache, slots) in enumerate(variant.records):
        offset = 252 if i else start
        field = ("cold", "hot", "hot_rope", "tags", "epoch_tags")[i]
        if (cache.data_ptr() != b[field].data_ptr() or slots.cpu().tolist() != list(range(offset, offset + 4))):
            raise GateError("Current KV rows do not match the physical page/ring mapping")
    return variant.records[0][0].narrow(0, start, 4)


class BReader(Reader):
    """Single bank, Q4. A full pipeline always returns with both caches committed."""
    def __init__(self, t, library, variant, splits, scale, kind, team=None):
        if kind not in (COMM if team is not None else SERIAL + DUAL):
            raise GateError("Unknown B schedule or mismatched communication group")
        super().__init__(t, library, variant, splits, scale)
        self.kind, self.team = kind, team
        self.cold_dst = check_tail(t, variant)
        self.mode = 1 if kind in ("Bstore", "Bdual") else 3
        self.side = t.npu.Stream() if kind in DUAL else None
        self.pack = variant._packer.cold
        kv, rope, pos, epochs = variant._current
        device = kv.device
        self.kv, self.rope = kv, rope
        self.staging = []
        rows = 4
        if team is not None:
            rows = 4 // team.world
            self.kv = kv.narrow(0, rows * team.rank, rows)
            self.rope = rope.narrow(0, rows * team.rank, rows)
            self.msg = t.empty((rows, 576), dtype=t.bfloat16, device=device)
            self.hot4 = t.empty((4, 576), dtype=t.bfloat16, device=device)
            self.staging.extend((self.msg, self.hot4))
            kv, rope = self.hot4[:, :512], self.hot4[:, 512:]
            if kind == "Bone":
                # The fused store has already deinterleaved the gathered shard.
                # Read its contiguous outputs without duplicating those two DMAs.
                self.all_kv = variant.buffers["hot"][0, -4:]
                self.all_rope = variant.buffers["hot_rope"][0, -4:]
                rows = 4
        if kind != "Bdirect":
            self.packed = t.empty((rows, 400), dtype=t.uint8, device=device)
            self.staging.append(self.packed)
        if rows != 4:
            self.cold4 = t.empty((4, 400), dtype=t.uint8, device=device)
            self.staging.append(self.cold4)
        dst = [variant.buffers[key] for key in ("hot", "hot_rope", "tags", "epoch_tags")]
        self.store_args = (ct.c_void_p * 8)(*(x.data_ptr() for x in (kv, rope, pos, epochs, *dst)))
        self.store_kernel = library.lib.GlmBStore if team is None else library.lib.GlmBStoreGathered
        self.store_kernel.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_uint32]
        self.store_kernel.restype = ct.c_int32
        self.details = dict(writer="Ascend C BF16 hot-store, private C4 staging, contiguous commit",
                            reader_mode=self.mode, side_stream=self.side is not None,
                            schedule=kind, hccl_world=team.world if team else 1,
                            gathered_output_bytes=[] if not team else [4608] if kind == "Bone" else [4608, 1600])

        if kind == "Bdirect":
            self.details["writer"] = "Ascend C BF16 hot-store, C4 packed directly to destination"

    def poison(self):
        for tensor in self.staging:
            tensor.view(self.t.uint8).fill_(165)

    def store(self):
        stream = self.t.npu.current_stream().npu_stream
        rc = self.store_kernel(stream, self.store_args, len(self.store_args))
        if rc:
            raise GateError(f"BF16 hot-store rejected launch ({rc})")

    def pipeline(self):
        if self.team is not None:
            return self._distributed()
        if self.kind == "Bdirect":
            # Last four page slots are contiguous. Complete the pack before reading.
            self.pack(self.kv, self.rope, out=self.cold_dst)
            self.store()
            return self.read()
        # Same writer, reader and memory traffic for each serial/dual pair.
        if self.side is None:
            self.pack(self.kv, self.rope, out=self.packed)
            self.store()
            out = self.read()
        else:
            main = self.t.npu.current_stream()
            self.side.wait_stream(main)
            try:
                with self.t.npu.stream(self.side):
                    self.pack(self.kv, self.rope, out=self.packed)
                self.store()
                out = self.read()
            finally:
                main.wait_stream(self.side)
        # The reader may prefetch C4 even on a hot hit. No concurrent KV writes.
        self.cold_dst.copy_(self.packed)
        return out

    def _gather(self, result, shard):
        return self.team.dist.all_gather_into_tensor(result, shard, group=self.team.group, async_op=True)

    def _distributed(self):
        # Keep collective order and bytes identical in Bcomm and Bhide.
        self.t.cat((self.kv, self.rope), dim=-1, out=self.msg)
        hot = self._gather(self.hot4, self.msg)
        if self.kind == "Bone":
            # One BF16 gather suffices if every rank repacks all four C4 rows.
            hot.wait()
            self.store()
            self.pack(self.all_kv, self.all_rope, out=self.packed)
            out = self.read()
            self.cold_dst.copy_(self.packed)
            return out
        overlap = self.kind == "Bhide"
        if not overlap:
            hot.wait()
        self.pack(self.kv, self.rope, out=self.packed)
        if overlap:
            hot.wait()
        cold = self._gather(self.cold4, self.packed)
        if not overlap:
            cold.wait()
        self.store()
        out = self.read()
        if overlap:
            cold.wait()
        self.cold_dst.copy_(self.cold4)
        return out
