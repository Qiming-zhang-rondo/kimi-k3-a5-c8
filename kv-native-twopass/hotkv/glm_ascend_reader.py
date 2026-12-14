"""Private fixed-shape Ascend C launcher for Recent-128 algorithm comparisons."""
import ctypes as ct
import hashlib
import importlib
from pathlib import Path

import numpy as np

from glm_device import GateError

ABI = 0x474C4D01
MODES = {"A": 0, "B": 1, "C": 2}
U32 = ct.c_uint32


class Library:
    def __init__(self, path):
        path = Path(path).resolve(strict=True)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.lib = ct.CDLL(str(path), mode=ct.RTLD_LOCAL)
        self.lib.GlmRecentAbi.argtypes = []
        self.lib.GlmRecentAbi.restype = U32
        if self.lib.GlmRecentAbi() != ABI:
            raise GateError("Not a GLM Recent-128 standalone library")
        self.masked = bool(self.lib.GlmRecentFp8Masked())
        self.fp8_load_rows = self.lib.GlmRecentFp8Rows()
        if self.fp8_load_rows not in (16, 32):
            raise GateError("Unexpected C8 gather geometry")
        self.lib.GlmRecentPlan.argtypes = [ct.c_void_p, U32, U32, ct.c_float]
        self.lib.GlmRecentPlan.restype = U32
        self.lib.GlmRecentRun.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), U32, U32, U32]
        self.lib.GlmRecentRun.restype = ct.c_int32

    def plan(self, splits, scale, keys=8192):
        if splits not in (2, 4) or not 0 < scale < float('inf'):
            raise GateError("Invalid split count or attention scale")
        raw = np.empty(112, np.uint8)
        if keys == 8192:
            size = self.lib.GlmRecentPlan(raw.ctypes.data, raw.size, splits, scale)
        elif keys == 4096:
            plan = self.lib.GlmRecentPlanK
            plan.argtypes = [ct.c_void_p, U32, U32, ct.c_float, U32]
            plan.restype = U32
            size = plan(raw.ctypes.data, raw.size, splits, scale, keys)
        else:
            raise GateError("Unexpected KV length")
        if size != 4 * splits * 64 * (512 + 2) * 4:
            raise GateError("Invalid FP32 partial workspace")
        return raw, size


def layout(t, mode, keys=8192):
    # Insertion order is the GlmRecentRun pointer ABI.
    return dict(q_nope=(t.bfloat16, (4, 64, 512)), q_rope=(t.bfloat16, (4, 64, 64)),
                cold=(t.int8, (keys // 128, 128, 1, 400)), indices=(t.int32, (4, 1, 2048)),
                table=(t.int32, (1, keys // 128)), qcum=(t.int32, (1,)), kvlen=(t.int32, (1,)),
                hot=(t.uint8, (1, 256, 544)) if mode == "C" else (t.bfloat16, (1, 256, 512)),
                hot_rope=(t.bfloat16, (1, 256, 64)), tags=(t.int64, (1, 256)),
                positions=(t.int64, (4,)), banks=(t.int32, (1,)), epochs=(t.int64, (1,)),
                epoch_tags=(t.int64, (1, 256)), valid=(t.bool, (4,)))


class Reader:
    """Own every pointer (including scratch) for the lifetime of the graph."""
    def __init__(self, t, library, variant, splits, scale):
        self.t, self.variant, self.library = t, variant, library
        self.splits, self.mode = splits, MODES[variant.name]
        keys = variant.buffers["cold"].shape[0] * 128
        raw, size = library.plan(splits, scale, keys)
        device = t.device("npu", t.npu.current_device())
        pointers = []
        for name, (dtype, shape) in layout(t, variant.name, keys).items():
            x = variant.buffers[name]
            if (x.device != device or x.dtype != dtype or tuple(x.shape) != shape
                    or not x.is_contiguous() or x.data_ptr() % 32):
                raise GateError(f"Invalid {name} data type, device, shape or alignment")
            pointers.append(x.data_ptr())
        self.faults = t.zeros(4, dtype=t.int32, device=device)
        self.output = t.empty((4, 64, 512), dtype=t.bfloat16, device=device)
        self.workspace = t.empty(size, dtype=t.uint8, device=device)
        self.tiling = t.from_numpy(raw).to(device)
        pointers.extend(x.data_ptr() for x in (self.faults, self.output, self.workspace, self.tiling))
        self.args = (ct.c_void_p * len(pointers))(*pointers)

    def read(self):
        # Graph capture may use a different stream than warmup. Resolve here.
        stream = self.t.npu.current_stream().npu_stream
        rc = self.library.lib.GlmRecentRun(stream, self.args, len(self.args), self.mode, self.splits)
        if rc:
            raise GateError(f"GlmRecentRun rejected launch ({rc})")
        return self.output

    def pipeline(self):
        self.variant.write()
        return self.read()

    def check_faults(self):
        faults = self.faults.cpu().tolist()
        if any(faults):
            raise GateError(f"Missing hot slot, bad mapping or stale epoch {faults}")

    def verify_route(self, expect_hot):
        # Stale epochs must trigger a fault exactly on queries that hit a hot
        # row. A silent C4 fallback could otherwise pass a low-hit L2 gate.
        tags = self.variant.buffers["epoch_tags"]
        saved = tags.clone()
        try:
            tags.fill_(-1)
            self.faults.zero_()
            self.read()
            observed = self.faults.cpu().numpy() != 0
            expected = np.asarray(expect_hot, dtype=bool) & (self.mode != 0)
            if not np.array_equal(observed, expected):
                raise GateError(f"Stale epoch fault mask {observed} != {expected}")
            return observed.tolist()
        finally:
            tags.copy_(saved)
            self.faults.zero_()


class InstalledC4:
    """External W0 control. Same prepacked query, bytes, page map and TopK."""
    def __init__(self, t, variant, scale):
        if variant.name != "A":
            raise ValueError("Installed control requires pure C4")
        self.variant = variant
        importlib.import_module("cann_ops_transformer.ops")
        self.op = importlib.import_module("cloud_ops_turbo").cloud_kv_quant_sparse_flash_attention
        b = variant.buffers
        one = t.ones(1, dtype=t.float32, device=b["cold"].device)
        self.kw = dict(query=b["query"], key=b["cold"], value=b["cold"],
                       key_dequant_scale=one, value_dequant_scale=one, key_quant_mode=2,
                       value_quant_mode=2, quant_scale_repo_mode=1, tile_size=128,
                       rope_head_dim=64, sparse_indices=b["indices"], block_table=b["table"],
                       actual_seq_lengths_query=b["qcum"], actual_seq_lengths_kv=b["kvlen"],
                       scale_value=float(scale), sparse_block_size=1, layout_query="TND",
                       layout_kv="PA_BSND", sparse_mode=0, attention_mode=2, return_softmax_lse=False)

    def read(self):
        x = self.op(**self.kw)
        return x[0] if isinstance(x, (tuple, list)) else x

    def pipeline(self):
        self.variant.write()
        return self.read()
