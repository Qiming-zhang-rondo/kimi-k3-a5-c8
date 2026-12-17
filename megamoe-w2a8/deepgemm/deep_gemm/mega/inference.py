import math
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist

from .. import _C
from .w2 import _shape as _w2_shape, transform_w2a8_weights

W2A8 = "fp8xint2+fp8xint2"  # Keep the existing signed mode for compatibility.
MXFP2_W2A8 = "fp8xmxfp2+fp8xmxfp2"
# Order is the JIT specialization ID. The default is the validated EP8 implementation.
_FRONT_VARIANTS = ('front2', 'front3', 'push8', 'direct8', 'frontpipe256')
_MUL_VARIANTS = ('mul4', 'twice4', 'mul4_balance', 'twice4_balance')
_ZIP_BASE_VARIANTS = ('zip4', 'zipi', 'zipflow')
_ZIP_BITS_VARIANTS = ('zipbits', 'zipahead', 'zipa8')
_ZIP_LUT_VARIANTS = ('ziplut', 'ziplut6', 'zipnative', *_ZIP_BITS_VARIANTS)
_ZIP_DECODE_VARIANTS = ('zip6', 'zipauto', 'zipwide', 'zipd', *_ZIP_LUT_VARIANTS)
_ZIP_VARIANTS = _ZIP_BASE_VARIANTS + _ZIP_DECODE_VARIANTS
_W2_VARIANTS = ('base', 'lut', 'pair', 'ahead', 'stripe', 'overlap', 'double', 'compact', 'scales', 'combo', 'peer',
                'fix', 'dispatch', 'reduce', 'send', 'early', 'comm', 'unroll2', 'unroll4', 'bits', 'fifo', 'pipe', 'arith', 'mask', 'flow', 'table', 'wide', 'paired', 'hybrid', 'mask3', 'hybrid8', 'balance',
                *_MUL_VARIANTS, *_FRONT_VARIANTS, *_ZIP_BASE_VARIANTS, 'six', *_ZIP_DECODE_VARIANTS)
_W2_FORMATS = {W2A8: "int2", MXFP2_W2A8: "mxfp2"}
_W4_FORMATS = ('fp8xfp4', 'fp8xfp4+fp8xfp4')

BLOCK_N = _C._mega_moe_block_n


def _select_w2_variant(mma_type, rows, variant, burst, model_hidden=3072):
    # A local choice only. The collective template, route metadata and final
    # retirement handshake are identical across all automatic choices.
    if variant == 'six':
        raise ValueError('six requires regular W4A8 without M2 projection')
    if variant in _ZIP_VARIANTS:
        raise ValueError(f'{variant} requires regular W2 without M2 projection')
    if variant in _FRONT_VARIANTS:
        limit = 8 if variant in ('front2', 'front3', 'frontpipe256') else 2
        if mma_type != MXFP2_W2A8 or model_hidden != 5120 or not 0 <= rows <= limit or burst:
            raise ValueError(f'{variant} requires MXFP2, H=5120, M=0..{limit} and no burst')
    if variant in _MUL_VARIANTS:
        if mma_type != MXFP2_W2A8 or burst or model_hidden != 5120 or not 0 <= rows <= 64:
            raise ValueError('mul decoding requires MXFP2, H=5120, M=0..64 and no burst')
        # The projected and low-level entry points both resolve this ID.
        if 5 <= rows <= 8:
            return variant.removesuffix('_balance') + '_balance'
        if variant.endswith('_balance'):
            raise ValueError('balanced mul decoding requires M=5..8')
        return variant
    if variant in ('hybrid', 'mask3', 'hybrid8', 'balance') and mma_type != MXFP2_W2A8:
        raise ValueError('hybrid, hybrid8, mask3 and balance require MXFP2 weights')
    if variant == 'balance' and (model_hidden != 5120 or rows > 8):
        raise ValueError('balance requires H=5120 and M<=8')
    if variant != 'auto':
        return variant
    if mma_type != MXFP2_W2A8 or burst:
        return 'base'
    if rows > 1024:
        # Above 1024 the ordinary return protocol is retained. The activation
        # table still avoids evaluating SiTUGLU for every routed row.
        return 'table' if model_hidden == 5120 and rows <= 4096 else 'base'
    # Zero local rows can still mean many expert rows from other ranks.
    if rows == 0:
        return 'wide'
    # Keep the four cores with an extra shared task off the first two waves.
    if model_hidden == 5120 and 2 <= rows <= 8:
        return 'front2'
    return 'mask' if rows <= 64 else ('table' if rows < 512 else 'wide')


def _check_w2_layout(variant, l1, l2):
    # All layouts have equal byte counts and scales. Disambiguate the tiles
    # before enqueueing projections. The native boundary checks exact sizes.
    if variant in _ZIP_BITS_VARIANTS:
        tile, layout = (512, 32), 'zip_bits'
    elif variant == 'zipnative':
        tile, layout = (256, 64), 'zip_native'
    elif variant in _ZIP_VARIANTS:
        tile, layout = (128, 128), 'zip_lut' if variant in _ZIP_LUT_VARIANTS else 'zip4'
    elif variant in _MUL_VARIANTS:
        tile, layout = (64, 256), 'mul'
    else:
        tile = None
    for pair in (l1, l2):
        if tile is not None:
            if not pair or pair[0].ndim != 5 or pair[0].shape[-2:] != tile:
                raise ValueError(f"{variant} requires both weights packed with layout='{layout}'")
        elif pair and pair[0].ndim == 5:
            raise ValueError(f"{variant} requires both weights packed with layout='striped'")


def _mma_formats(mma_type: str) -> tuple[bool, bool]:
    """Native FP4 MMA selection for Linear1 and Linear2, respectively."""
    if mma_type in _W2_FORMATS or mma_type in _W4_FORMATS or mma_type == 'fp8xfp8+fp8xfp8':
        return False, False
    if mma_type in ('fp4xfp4+fp8xfp4', 'fp4xfp4+fp4xfp4'):
        return True, mma_type == 'fp4xfp4+fp4xfp4'
    raise ValueError(f'Unsupported MegaMoE mma_type: {mma_type}')


def _open_local_ipc(group, num_bytes):
    """Exchange only fixed-length metadata on the already initialized EP8 group."""
    rank = group.rank()
    if (group is not dist.group.WORLD or group.size() != 8 or int(os.getenv('LOCAL_WORLD_SIZE', '0')) != 8
            or int(os.getenv('LOCAL_RANK', '-1')) != rank or torch.npu.current_device() != rank):
        raise ValueError('IPC requires single-host EP8 with one torchrun process per device')
    if not 0 < num_bytes < 2**31:
        raise ValueError('IPC requires a positive buffer size below 2 GiB')

    def gather(row):
        x = torch.tensor(row, dtype=torch.int32, device='npu')
        out = [torch.empty_like(x) for _ in range(8)]
        dist.all_gather(out, x, group=group)
        return torch.stack(out).cpu().tolist()

    info = gather([rank, _C._Ep8IpcWindow.pid(), num_bytes])
    if any(r != i or n != num_bytes for i, (r, _, n) in enumerate(info)):
        raise RuntimeError('IPC rank or workspace size mismatch')
    window = _C._Ep8IpcWindow(rank, num_bytes, [pid for _, pid, _ in info])
    keys = gather(window.key())
    try:
        window.map_peers(keys)
    except Exception:
        # Other ranks may already be importing our window. Keep our export
        # alive until process exit on abort. Never retry in this process.
        window.close_peers()
        raise
    return window


class SymmBuffer:
    """Shared storage for MegaMoE UBMEM pull/push.

    mma_type selects routed Linear1 + Linear2. The default fp8xfp4 aliases
    fp8xfp4+fp8xfp4. The fp4xfp4+fp8xfp4 and fp4xfp4+fp4xfp4 modes
    take packed FP4 x and, by default, packed FP4 weights for all experts.
    With shared_w8a8=True, supply FP8 weights for both shared layers and write
    local E4M3 input and packed UE8M0 scales to shared_l1_acts and
    shared_l1_acts_sf before each call. Routed x and x_sf still take packed FP4.
    prepare_fp4_fp8_inputs can populate both input views from BF16.
    Use the same mma_type in transform_weights_for_mega_moe.

    fp8xfp8+fp8xfp8 takes routed E4M3 weights and E4M3 inputs for both layers.
    For M2 EP8 decode, fp8xfp4+fp8xfp4 takes two E2M1 weights per int8 byte
    (low nibble first), K32 UE8M0 scales and an unchanged W8A8 shared expert.
    Use low_latency=True on every rank.
    fp8xmxfp2+fp8xmxfp2 uses project-specific W2 codes (+0.5,+2,-0.5,-2).
    fp8xint2+fp8xint2 uses signed INT2 codes (0,+1,-2,-1). Both require
    K32 UE8M0 scales, E4M3 inputs, one W8A8 shared expert and explicit
    low_latency=True. Packed uint8 does not identify its codebook.
    In addition to projected M2, MXFP2 supports regular 5120/1536 SwiGLU
    with 20 local experts per rank, Top-8, one shared expert and paired, mul4,
    twice4 or zip decoding. Regular INT2 supports ziplut and ziplut6 with
    layout='zip_lut', zipnative with layout='zip_native' and zipbits,
    zipahead or zipa8 with layout='zip_bits'.
    Set hidden=5120 and leave the M2-only model_hidden at its default.
    The M2 projected layer uses one shared expert and defaults to SiTUGLU.
    Other buffer configurations default to SwiGLU.

    Routed input, intermediate and output buffers use separate rings with the same block capacity

    Each topk_idx entry is an expert in [0, num_experts) or -1 for an ignored route.
    Ignored routes do not contribute, regardless of their topk_weights value.
    Shape and capacity attributes describe the C++ layout and must not be modified.
    Registered allocations stay in the pool until process exit; destroy() does not free HBM.
    Allocation order and buffer/handle owner lifetimes must match across ranks.
    Use base to share one allocation across sequential configurations.
    local_ipc=True is experimental for single-host M2 EP8. Drop every borrowed
    view first, then call destroy() on the owning buffer collectively on all ranks.
    Data views borrow memory: keep a SymmBuffer owner alive until all accesses complete.
    Views become invalid when the last owner releases its lease, even if the views are retained
    """

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'fp8xfp4',
                 activation: str | None = None,
                 base: 'SymmBuffer | None' = None, *, shared_w8a8: bool = False, m2_projected: bool = False,
                 local_ipc: bool = False, model_hidden: int = 3072):
        if model_hidden not in (3072, 5120) or (not m2_projected and model_hidden != 3072):
            raise ValueError('model_hidden must be 3072 or 5120 for projected M2')
        self.model_hidden = model_hidden
        self.linear1_fp4, self.linear2_fp4 = _mma_formats(mma_type)
        if activation is None:
            activation = 'situglu' if m2_projected else 'swiglu'
        if activation not in ('situglu', 'swiglu'):
            raise ValueError(f'Unsupported activation: {activation}')
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.shared_w8a8 = shared_w8a8
        self.m2_projected = m2_projected
        self.activation = activation

        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, mma_type, activation, num_shared_experts, shared_w8a8, m2_projected, model_hidden)
        self._ipc_owner = None
        if local_ipc and (base is not None or not m2_projected):
            raise ValueError('Use local_ipc only on the owning M2 buffer')
        if base is None:
            rank_idx = group.rank()
            if local_ipc:
                self._ipc_owner = _open_local_ipc(group, num_bytes)
                self.handle = _C.SymmBuffer(self._ipc_owner)
            else:
                comm = group._get_backend(torch.device('npu')).get_hccl_comm_name(rank_idx)
                self.handle = _C.SymmBuffer(rank_idx, group.size(), comm, num_bytes)
            self.buffer = self.handle.buffer
            torch.npu.synchronize()
            dist.barrier(group)
        else:
            assert base.buffer is not None and base.handle is not None and base.group is group, 'Cannot reuse an invalid symmetric buffer'
            assert num_bytes <= base.buffer.nbytes, f'Requires {num_bytes} bytes, but the base buffer has {base.buffer.nbytes}'
            # Shared scratch must be used in order, with inputs refilled for each layout
            self.buffer = base.buffer
            self.handle = base.handle

        (self.x, self.x_sf, self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf, self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf, self.l2_acts, self.l2_acts_sf,
         self._expert_recv_count) = slice_input_buffers(self.handle)

    def prepare_fp4_fp8_inputs(self, x: torch.Tensor, *, fp4_scale_alg: int = 0, fp8_scale_alg: int = 1) -> None:
        """Quantize local BF16 tokens into routed FP4 and shared FP8 storage on the current stream.

        Uses CANN DynamicMxQuantV3 with 32-element groups, rint rounding and native
        scale algorithms. Select the algorithms used by the model's input quantizer.
        The caller supplies top-k indices and weights before running MegaMoE.
        """
        if self.handle is None or not (self.linear1_fp4 and self.shared_w8a8 and self.num_shared_experts):
            raise ValueError("expected a live FP4-routed buffer with FP8 shared experts")
        if x.ndim != 2 or x.size(1) != self.hidden or x.size(0) > self.num_max_tokens_per_rank:
            raise ValueError("expected input [M, hidden] within the registered token capacity")
        if x.device != self.x.device or x.dtype != torch.bfloat16:
            raise ValueError("expected BF16 input on the buffer's NPU")
        if fp4_scale_alg not in (0, 2) or fp8_scale_alg not in (0, 1):
            raise ValueError("expected FP4 scale algorithm 0 or 2 and FP8 scale algorithm 0 or 1")
        m = x.size(0)
        if m:
            x = x.contiguous()
            _C._dynamic_mx_quant_into(x, self.x[:m], self.x_sf[:m], fp4_scale_alg)
            _C._dynamic_mx_quant_into(x, self.shared_l1_acts[:m], self.shared_l1_acts_sf[:m], fp8_scale_alg)

    def destroy(self) -> None:
        """Drop this owner's references; views require another live owner of the allocation."""
        if self._ipc_owner is not None:
            torch.npu.synchronize()
            dist.barrier(group=self.group)
        self.handle = None
        self.buffer = None
        self.x = self.x_sf = None
        self.topk_idx = self.topk_weights = None
        self.shared_l1_acts = self.shared_l1_acts_sf = None
        self.shared_l2_acts = self.shared_l2_acts_sf = None
        self.l1_acts = self.l1_acts_sf = None
        self.l2_acts = self.l2_acts_sf = None
        self._expert_recv_count = None
        if self._ipc_owner is not None:
            self._ipc_owner.close_peers()
            dist.barrier(group=self.group)
            # Every peer has closed its import before any export is released.
            torch.npu.synchronize()
            self._ipc_owner.close_local()
            self._ipc_owner = None
        self.group = None

    @property
    def expert_recv_count(self) -> torch.Tensor:
        return self._expert_recv_count

    @property
    def num_bytes(self) -> int:
        return self.buffer.nbytes


def _transform_weight_nz(t: torch.Tensor, native_fp4: bool) -> torch.Tensor:
    # Weights expanded on AIV use K32 groups. Native NZ uses 32-byte fragments.
    shape = t.shape
    num_packed_cols = 16 if t.dtype == torch.int8 and not native_fp4 else 32
    blocks = t.view(torch.uint8).reshape(
        *shape[:-2], shape[-2], shape[-1] // num_packed_cols, num_packed_cols)
    return blocks.transpose(-3, -2).contiguous().view(shape).view(t.dtype)


def _interleave_weights(t: torch.Tensor) -> torch.Tensor:
    # Gate/up pairs occupy one BLOCK_N block in both weight data and scale factors
    assert t.dim() in (2, 3)
    dtype = t.dtype
    if dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    *batch, n, k = t.shape
    half = n // 2
    gran = BLOCK_N // 2
    assert n % 2 == 0 and half % gran == 0
    num_n_blocks = half // gran
    gate = t[..., :half, :].reshape(*batch, num_n_blocks, gran, k)
    up = t[..., half:, :].reshape(*batch, num_n_blocks, gran, k)
    return torch.stack((gate, up), dim=-3).reshape(*batch, num_n_blocks, BLOCK_N, k).view(dtype)


def _reshape_weights(t: torch.Tensor) -> torch.Tensor:
    assert t.dim() in (2, 3)
    *batch, n, k = t.shape
    assert n % BLOCK_N == 0
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k)


def _scale_fp4_weight_sf(sf: torch.Tensor) -> torch.Tensor:
    # Internal dequant emits FP4 values divided by 64, so compensate once in the weight layout
    exponent_bias = 6
    max_finite_exponent = 254
    exponent = sf.view(torch.uint8)
    valid = (exponent <= max_finite_exponent - exponent_bias) | (exponent == 255)
    if not valid.all().item():
        raise ValueError('FP4 weight scale exponent must be 0..248 or 255')
    # Exponent 0 represents 2^-127; only 255 is a special value
    exponent = torch.where(exponent == 255, exponent, exponent + exponent_bias)
    return exponent.contiguous().view(torch.int16)


def transform_weights_for_mega_moe(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = 'swiglu',
    mma_type: str = 'fp8xfp4',
    *, w2_variant: str = 'base'
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Pack routed or shared (weight, scale) pairs for the given SymmBuffer MMA mode.

    For regular W4A8 Decode with w2_variant='six', pack both routed layers
    from the original E2M1 checkpoint. Native FP4 uses 32-byte NZ fragments
    and the original UE8M0 exponents. Keep shared experts on the W8 path.
    """
    if w2_variant not in ('base', 'six'):
        raise ValueError("Weight packing accepts 'base' or 'six'")
    six = w2_variant == 'six'
    if six and (mma_type not in _W4_FORMATS or activation != 'swiglu'):
        raise ValueError("six requires W4A8 routed weights and SwiGLU")
    assert activation in ('swiglu', 'situglu'), f'Unsupported activation: {activation}'
    if mma_type in _W2_FORMATS:
        return transform_w2a8_weights(l1_weights, l2_weights, weight_format=_W2_FORMATS[mma_type])
    assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), 'Ascend MegaMoE requires FP4/FP8 weight-scale pairs'
    assert len(l1_weights) == len(l2_weights) == 2
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    if six and any(w.dtype != torch.int8 or w.ndim != 3 for w in (l1_w, l2_w)):
        raise ValueError("six requires raw int8 E2M1 weights [experts, N, K/2] for both layers")
    assert l1_w.shape[:-2] == l1_sf.shape[:-2] and l1_w.size(-2) == l1_sf.size(-2)
    assert l2_w.shape[:-2] == l2_sf.shape[:-2] and l2_w.size(-2) == l2_sf.size(-2)
    assert l1_w.dtype == l2_w.dtype
    assert l1_w.dtype in (torch.int8, torch.float8_e4m3fn)
    assert l1_sf.dtype == l2_sf.dtype == torch.int16
    assert l1_w.size(-1) * (2 if l1_w.dtype == torch.int8 else 1) == l1_sf.size(-1) * 64
    assert l2_w.size(-1) * (2 if l2_w.dtype == torch.int8 else 1) == l2_sf.size(-1) * 64
    linear1_fp4, linear2_fp4 = _mma_formats(mma_type)
    if mma_type == 'fp8xfp8+fp8xfp8' and l1_w.dtype != torch.float8_e4m3fn:
        raise ValueError('W8A8 requires float8_e4m3fn weights for both layers')
    l1_w = _interleave_weights(l1_w)
    l1_sf = _interleave_weights(l1_sf).transpose(-1, -2).contiguous()
    l2_w = _reshape_weights(l2_w)
    l2_sf = _reshape_weights(l2_sf).transpose(-1, -2).contiguous()
    if six:
        # Give native K64 tiles a distinct shape. Baseline W4 uses the same
        # number of bytes but different K32 ordering and a +6 scale bias.
        def native(w):
            return _transform_weight_nz(w, True).view(*w.shape[:-2], w.size(-1) // 32, BLOCK_N, 32)

        return (native(l1_w), l1_sf), (native(l2_w), l2_sf)
    l1_w, l2_w = _transform_weight_nz(l1_w, linear1_fp4), _transform_weight_nz(l2_w, linear2_fp4)
    if l1_w.dtype == torch.int8 and not linear1_fp4:
        l1_sf = _scale_fp4_weight_sf(l1_sf)
    if l2_w.dtype == torch.int8 and not linear2_fp4:
        l2_sf = _scale_fp4_weight_sf(l2_sf)
    return (l1_w, l1_sf), (l2_w, l2_sf)


@torch.no_grad()
def transform_mxfp2_for_prefill(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Expand the raw project MXFP2 checkpoint once for W8A8 prefill.

    Each layer takes row-major uint8[E,N,K/4] (four codes, low bits first)
    and int16[E,N,K/64] K32 UE8M0 pairs. Supply the original checkpoint,
    before zip4 or other device packing. The result uses the existing
    'fp8xfp8+fp8xfp8' buffer and kernel, with four times the W2 weight
    payload and unchanged scales. Run at load time outside graph capture.
    """
    l1, l2 = _w2_shape(l1_weights), _w2_shape(l2_weights)
    if any(pair[0].dtype != torch.uint8 for pair in (l1_weights, l2_weights)):
        raise ValueError("MXFP2 prefill requires packed uint8 weights for both layers")
    device = l1_weights[0].device
    if l1 != (l2[0], 2 * l2[2], l2[1]) or l2_weights[0].device != device:
        raise ValueError("expected Linear1 [E,2I,H] and Linear2 [E,H,I] on one device")

    # LUT values are the E4M3FN bytes for +0.5, +2, -0.5 and -2. Use one
    # lookup per checkpoint byte and avoid FP32 conversion or scale bias.
    codebook = (0x30, 0x40, 0xb0, 0xc0)
    table = torch.tensor([[codebook[(byte >> shift) & 3] for shift in (0, 2, 4, 6)]
                          for byte in range(256)], device=device, dtype=torch.uint8)

    def expand(pair, shape, block):
        raw, sf = pair
        e, n, k = shape
        data = torch.empty((e, n // BLOCK_N, BLOCK_N, k), device=device, dtype=torch.uint8)
        scales = torch.empty((e, n // BLOCK_N, k // 64, BLOCK_N), device=device, dtype=torch.int16)
        invalid = []
        for i in range(e):
            # Each eight-byte packed fragment becomes one K32 NZ fragment.
            # Reorder before expansion to keep all scratch expert-local.
            nz = block(raw[i]).reshape(n // BLOCK_N, BLOCK_N, k // 32, 8).transpose(1, 2)
            data[i].copy_(table[nz.int()].reshape_as(data[i]))
            scales[i].copy_(block(sf[i]).transpose(-1, -2))
            invalid.append((scales[i].view(torch.uint8) == 255).any())
        if torch.stack(invalid).any().item():
            raise ValueError("UE8M0 exponent 255 is reserved for NaN")
        return data.view(torch.float8_e4m3fn), scales

    return expand(l1_weights, l1, _interleave_weights), expand(l2_weights, l2, _reshape_weights)


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: tuple[torch.Tensor, torch.Tensor],
                     l2_weights: tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     cumulative_local_expert_recv_stats: torch.Tensor | None = None,
                     recipe: tuple[int, int, int] = (1, 1, 32),
                     activation: str | None = None,
                     activation_clamp: float | None = None,
                     fast_math: bool = True,
                     rms_weight: torch.Tensor | None = None,
                     *, rms_eps: float | None = None,
                     low_latency: bool | None = None,
                     situglu_betas: tuple[float, float] = (10.0, 10.0), w2_return_burst: bool = False,
                     w2_variant: str = 'auto') -> torch.Tensor | None:
    """Combine into BF16/FP32 y, optionally applying FP32 RMSNorm with matching rms_weight.

    Activation defaults to the SymmBuffer configuration. For SiTUGLU the two betas
    independently bound gate and up with beta * tanh(x / beta) before MX quantization.
    With a projected M2 buffer, y holds the latent routed result and the return
    value is the separate BF16 shared result, valid until the next buffer use.
    If `low_latency` is specified, all ranks in the group must pass the same value;
    `low_latency=True` requires `y.size(0) <= 4096` with unique experts per token.
    Regular MXFP2 defaults to paired decoding with striped weights. Pass
    `weight_format='mxfp2'` to `transform_w2a8_weights` for both routed layers.
    Use `layout='mul'` for mul4 or twice4 and `layout='zip4'` for the regular zip variants.
    With the same MXFP2 zip4 weights, zip6, zipauto and zipwide use six-lane FP4
    for experts receiving up to 8, 2 and 4 rows, respectively. Larger experts
    use FP8. zipd is the single-lane control. ziplut and ziplut6 accept INT2
    and MXFP2 with `layout='zip_lut'`. zipnative uses `layout='zip_native'`
    and zipbits, zipahead and zipa8 share `layout='zip_bits'`. Both layouts
    support INT2 and MXFP2.
    These decode variants require the same choice on each rank, EP1 M<=64
    or EP8 M<=8 per rank and no RMSNorm.
    For six-way W4A8, use w2_variant='six' here and when transforming both
    routed weights. Use a regular W4A8 buffer and low_latency=True on every
    rank. Every rank must have 0..8 source tokens with distinct active IDs.
    """
    assert sym_buffer.buffer is not None and sym_buffer.handle is not None
    six = w2_variant == 'six' and not sym_buffer.m2_projected and sym_buffer.mma_type in _W4_FORMATS
    if not sym_buffer.m2_projected and sym_buffer.mma_type in _W2_FORMATS:
        if sym_buffer.mma_type == W2A8 and w2_variant not in _ZIP_LUT_VARIANTS:
            raise ValueError(f"Regular W2 with INT2 requires one of {', '.join(_ZIP_LUT_VARIANTS)}")
        if (w2_variant not in ('auto', 'paired', 'mul4', 'twice4', *_ZIP_VARIANTS) or
                w2_return_burst or low_latency is not True or y.size(0) > 4096 or
                (activation or sym_buffer.activation) != 'swiglu'):
            raise ValueError('Regular W2 requires paired/mul4/twice4 or zip decoding, SwiGLU, M<=4096 and explicit low_latency=True')
        if w2_variant in _ZIP_DECODE_VARIANTS:
            ranks = len(sym_buffer.handle.buffer_ptrs)
            if (ranks not in (1, 8) or y.size(0) > 64 // ranks or sym_buffer.shared_w8a8 or
                    sym_buffer.num_experts != ranks * 20 or sym_buffer.num_shared_experts != 1 or
                    sym_buffer.hidden != 5120 or sym_buffer.intermediate_hidden != 1536 or sym_buffer.num_topk != 8 or
                    y.dtype != torch.bfloat16 or rms_weight is not None):
                raise ValueError(f'Regular W2 {w2_variant} requires EP1 M<=64 or EP8 M<=8 per rank, H=5120, '
                                 'I=1536, Top-8, 20 local experts, one W8 shared expert and BF16 without RMSNorm')
        if w2_variant == 'auto':
            w2_variant = 'paired'
    elif six:
        ranks = sym_buffer.group.size()
        if (sym_buffer.shared_w8a8 or low_latency is not True or w2_return_burst or
                ranks not in (1, 8) or sym_buffer.num_experts != ranks * 20 or sym_buffer.num_shared_experts != 1 or
                sym_buffer.hidden != 5120 or sym_buffer.intermediate_hidden != 1536 or sym_buffer.num_topk != 8 or
                y.size(0) > 8 or y.dtype != torch.bfloat16 or rms_weight is not None or
                (sym_buffer.activation if activation is None else activation) != 'swiglu'):
            raise ValueError("six requires regular W4A8 SwiGLU, EP1/8, H=5120, I=1536, Top-8, M<=8, "
                             "one W8 shared expert, low_latency=True and BF16 output without RMSNorm or burst")
        for pair in (l1_weights, l2_weights):
            if not pair or pair[0].ndim != 5 or pair[0].shape[-2:] != (BLOCK_N, 32) or pair[0].dtype != torch.int8:
                raise ValueError("six requires both routed layers packed with w2_variant='six'")
    else:
        w2_variant = _select_w2_variant(sym_buffer.mma_type, y.size(0), w2_variant, w2_return_burst, sym_buffer.model_hidden)
    if w2_variant not in _W2_VARIANTS or (not six and w2_variant != 'base' and
                                          (sym_buffer.mma_type not in _W2_FORMATS or w2_return_burst)):
        raise ValueError('Choose one valid W2 decode variant, independently of burst')
    if sym_buffer.mma_type in _W2_FORMATS:
        _check_w2_layout(w2_variant, l1_weights, l2_weights)
    elif sym_buffer.mma_type in _W4_FORMATS and not six:
        if any(pair and pair[0].ndim == 5 for pair in (l1_weights, l2_weights)):
            raise ValueError("Native six-lane W4 weights require w2_variant='six'")
    return _C.fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.handle,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        sym_buffer.hidden, sym_buffer.intermediate_hidden, sym_buffer.num_shared_experts,
        recipe,
        sym_buffer.activation if activation is None else activation, activation_clamp,
        fast_math,
        rms_weight, rms_eps, low_latency, sym_buffer.mma_type, sym_buffer.shared_w8a8, *situglu_betas, sym_buffer.m2_projected,
        w2_return_burst, _W2_VARIANTS.index(w2_variant), sym_buffer.model_hidden
    )


def m2_mega_moe(x: torch.Tensor, topk_ids: torch.Tensor, gates: torch.Tensor,
                down_projection: torch.Tensor, up_projection: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
                l1_weights, l2_weights, shared_l1_weights, shared_l2_weights, sym_buffer: SymmBuffer,
                *, low_latency: bool | None = None, shared_input_stream: torch.npu.Stream | None = None,
                fused_input_prepare: bool = False, activation: str | None = None,
                situglu_betas: tuple[float, float] | None = None,
                cumulative_local_expert_recv_stats: torch.Tensor | None = None,
                w2_return_burst: bool = False, w2_variant: str = 'auto', _phase=None) -> torch.Tensor:
    """Project BF16 tokens, run routed and shared experts together, and return BF16 [M,H].

    H = sym_buffer.model_hidden (3072 or 5120). The routed width stays 1536.

    down_projection is BF16 [H,1536] in matmul order. Pass up_projection as
    a BF16 [H,1536] weight in output-channel order to project the BF16
    combine result directly. On 32 AI cores with a contiguous ND weight,
    the BF16 path can fuse projection and shared add for 2 to 64 local
    decode tokens or 4096 to 32768 prefill tokens per rank. Passing
    low_latency=True also enables this fusion for 129 to 1023 local tokens.
    For an MXFP8 projection, pass (weight, scales)
    with shapes [H,1536] and [H,24]. For fixed MXFP8 weights, prepare
    the scales once when loading the model::

        w, sf = up_projection
        up_projection = (w, deep_gemm.transform_sf_into_required_layout(
            sf, sym_buffer.model_hidden, 1536, (1, 1, 32), is_sfa=False))

    Transform both expert weight pairs with transform_weights_for_mega_moe before
    calling. gates[:, :12] contain routed probabilities and gates[:, 12] weights
    the local shared output after its second GEMM.

    activation selects 'situglu' or 'swiglu' for all routed and shared experts.
    Omit it to use the buffer's activation. Both modes reuse the same packed weights.
    For SiTUGLU, situglu_betas sets the positive, finite (gate_beta, up_beta)
    bounds and defaults to (10, 10). Use the same activation and parameters on every EP rank.

    For W2 decode, w2_return_burst=True allows one extra nonblocking return
    attempt after dispatch when no epilogue progressed in this iteration.
    For MXFP2 at H=5120, 'auto' selects 'front2' at M=2..8.
    'frontpipe256' is opt-in for H=5120, MXFP2 and 0..8 local rows. It
    uses front2 assignment, loads routed activations and scales before
    waiting for each weight tile, and releases that slot after its last
    L0B copy. It extends the two-row BF16 output projection (K=256) to
    3..8 rows. This does not change the automatic path.
    Explicit 'front2' and 'front3' give the first two or
    three routed waves to cores with one shared first-layer task each,
    keeping the paired decoder. Both accept M=0..8 at H=5120. M<2 or
    too few routed blocks use the ordinary task order. 'push8' and 'direct8'
    are limited to M=0..2 and use front2 scheduling with eight return slots.
    'direct8' additionally decodes half of each routed tile on each AIV
    with independent L1B credits. Both require the default striped layout.
    The remaining nonempty MXFP2 cases use
    'mask' at M=1..64, 'table' at 65..511 and 'wide' at 512..1024.
    H=5120 also uses 'table' at 1025..4096.
    An empty source also runs 'wide' to return other ranks' rows.
    Larger batches keep the original path. 'mask' folds the bit shifts
    into integer coefficients. 'paired' has the mask schedule and decodes
    two MXFP2 codes per nibble pair before expanding to four FP8 vectors.
    'balance' keeps paired decoding but places the ten shared second-layer
    tasks on cores 6..15 of each domain at H=5120 and M=1..8.
    'mul4' and 'twice4' require explicit layout='mul' on both routed weights.
    They scan the same packed tile once or twice in UB and use the balanced
    shared schedule for M=5..8. Both support H=5120 and M=0..64 only.
    'hybrid' uses one vector lookup for odd codes and arithmetic for even
    codes in the same packed bytes. 'hybrid8' groups eight independent
    vectors for each operation. 'mask3' adds a third decoded tile
    to the 'mask' UB staging area. 'flow' also distributes sparse pulls,
    rotates FIX buffers, and batches returns. 'table' adds a SiTUGLU
    activation lookup only for betas (10, 10). 'wide' batches up to eight
    return rows instead of four. 'base' preserves the
    original pipeline. 'lut' moves shifts out of the hot loop, 'pair' also
    batches reads, 'ahead' prefetches the next task, and 'stripe' additionally
    prioritizes the first tile. Cube variants build on 'ahead':
    'overlap', 'double', 'compact', 'scales', 'combo', 'peer'. 'fix', 'dispatch',
    'reduce' and 'early' build on 'combo'. 'send' and 'comm' build on 'peer'.
    'bits' decodes MXFP2 by integer arithmetic. 'unroll2' and 'unroll4'
    use the same four lookup tables. 'fifo', 'pipe', 'arith' use four
    packed slots with the baseline, unroll4 and bits decoders respectively.
    All variants other than 'base' require w2_return_burst=False.

    To overlap shared input quantization with routed input preparation, pass a
    dedicated NPU stream on x.device created before graph capture. The current
    stream waits for the shared input before dispatch. Alternatively, set
    fused_input_prepare=True to run both branches in one mixed Cube/Vector kernel.
    For 1 to 8 local tokens, spare vector cores also stage the Top-12 routes.
    """
    if not sym_buffer.m2_projected or sym_buffer.handle is None:
        raise ValueError("expected a live projected M2 symmetric buffer")
    activation = sym_buffer.activation if activation is None else activation
    if activation not in ('situglu', 'swiglu'):
        raise ValueError(f'Unsupported activation: {activation}')
    if situglu_betas is None:
        situglu_betas = (10.0, 10.0)
    elif activation != 'situglu':
        raise ValueError("situglu_betas applies only to activation='situglu'")
    elif len(situglu_betas) != 2 or not all(math.isfinite(b) and b > 0 for b in situglu_betas):
        raise ValueError("situglu_betas must contain two finite positive values (gate, up)")
    model_hidden = sym_buffer.model_hidden
    if x.ndim != 2 or x.size(1) != model_hidden or x.dtype != torch.bfloat16:
        raise ValueError(f"expected BF16 x [M,{model_hidden}]")
    m = x.size(0)
    w2 = sym_buffer.mma_type in _W2_FORMATS
    packed_decode = w2 or sym_buffer.mma_type in _W4_FORMATS
    w2_variant = _select_w2_variant(sym_buffer.mma_type, m, w2_variant, w2_return_burst, model_hidden)
    if w2_variant not in _W2_VARIANTS or (w2_variant != 'base' and (not w2 or w2_return_burst)):
        raise ValueError('Choose one valid W2 decode variant, independently of burst')
    if w2:
        _check_w2_layout(w2_variant, l1_weights, l2_weights)
    if w2_return_burst and not w2:
        raise ValueError("w2_return_burst is only valid for W2A8")
    if packed_decode and (low_latency is not True or m > 4096):
        raise ValueError("M2 W2A8/W4A8 requires explicit low_latency=True on every rank and M <= 4096")
    if m > sym_buffer.num_max_tokens_per_rank:
        raise ValueError("token count exceeds registered capacity")
    if topk_ids.shape != (m, 12) or topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer topk_ids [M,12]")
    if gates.shape != (m, 13) or gates.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("expected BF16 or FP32 gates [M,13]")
    if down_projection.shape != (model_hidden, 1536) or down_projection.dtype != torch.bfloat16:
        raise ValueError(f"expected BF16 down_projection [{model_hidden},1536]")
    bf16_up = isinstance(up_projection, torch.Tensor)
    if bf16_up:
        if up_projection.shape != (model_hidden, 1536) or up_projection.dtype != torch.bfloat16:
            raise ValueError(f"expected BF16 up_projection [{model_hidden},1536]")
        up_tensors = (up_projection,)
    else:
        up, sf = up_projection
        if up.shape != (model_hidden, 1536) or up.dtype != torch.float8_e4m3fn or sf.shape != (model_hidden, 24) or sf.dtype != torch.int16:
            raise ValueError(f"expected MXFP8 up projection [{model_hidden},1536] and packed int16 scales [{model_hidden},24]")
        up_tensors = (up, sf)
    tensors = (x, topk_ids, gates, down_projection, *up_tensors,
               *l1_weights, *l2_weights, *shared_l1_weights, *shared_l2_weights)
    if any(t.device != sym_buffer.x.device for t in tensors):
        raise ValueError("M2 inputs and projections must be on the symmetric buffer device")

    if fused_input_prepare and shared_input_stream is not None:
        raise ValueError("choose either fused_input_prepare or shared_input_stream")
    caller_stream = None
    if shared_input_stream is not None and m:
        if shared_input_stream.device != x.device:
            raise ValueError("shared_input_stream must be on the M2 input device")
        caller_stream = torch.npu.current_stream(x.device)
        # Fork before down projection; the side stream also observes the previous buffer use.
        shared_input_stream.wait_stream(caller_stream)
    # With W2/W4 the side stream handles both routing metadata and shared
    # quantization. Neither depends on the projected input. Join only at
    # MegaMoE entry, after both branches have finished writing their views.
    async_routes = packed_decode and caller_stream is not None
    routes = None
    fused_routes = w2_variant in ('mask', 'flow', 'table', 'wide', 'paired', 'hybrid', 'mask3', 'hybrid8', 'balance', *_MUL_VARIANTS, *_FRONT_VARIANTS)
    if fused_input_prepare and 1 <= m <= (1024 if fused_routes else 8):
        routes = (topk_ids, gates, sym_buffer.topk_idx[:m], sym_buffer.topk_weights[:m])
    elif not async_routes:
        sym_buffer.topk_idx[:m].copy_(topk_ids)
        sym_buffer.topk_weights[:m].copy_(gates[:, :12])
    routed = x.new_empty((m, 1536))
    if m == 0 and packed_decode:
        # Still launch the collective below, even on an empty source rank.
        pass
    elif fused_input_prepare:
        # Combine can reuse the BF16 down-projection storage once its quantization has finished.
        _C._m2_prepare_inputs(x.contiguous(), down_projection.contiguous(), sym_buffer.x[:m], sym_buffer.x_sf[:m],
                              sym_buffer.shared_l1_acts[:m], sym_buffer.shared_l1_acts_sf[:m], routed, routes, low_latency is True)
    else:
        latent = x @ down_projection
        if async_routes:
            with torch.npu.stream(shared_input_stream):
                sym_buffer.topk_idx[:m].copy_(topk_ids)
                sym_buffer.topk_weights[:m].copy_(gates[:, :12])
                _C._dynamic_mx_quant_into(x.contiguous(), sym_buffer.shared_l1_acts[:m], sym_buffer.shared_l1_acts_sf[:m], 1)
        _C._dynamic_mx_quant_into(latent, sym_buffer.x[:m], sym_buffer.x_sf[:m], 1)
        if not async_routes:
            with torch.npu.stream(shared_input_stream) if caller_stream is not None else nullcontext():
                _C._dynamic_mx_quant_into(x.contiguous(), sym_buffer.shared_l1_acts[:m], sym_buffer.shared_l1_acts_sf[:m], 1)
        if caller_stream is not None:
            caller_stream.wait_stream(shared_input_stream)
    if _phase is not None:
        _phase('core', (routed, routes))
    shared = fp8_fp4_mega_moe(routed, l1_weights, l2_weights, sym_buffer,
                              shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats,
                              activation=activation, low_latency=low_latency, situglu_betas=situglu_betas,
                              w2_return_burst=w2_return_burst, w2_variant=w2_variant)
    if _phase is not None:
        _phase('output', (shared,))
    if m == 0:
        # Empty ranks still participate in dispatch and combine above.
        return torch.empty_like(x, memory_format=torch.contiguous_format)
    prefill_sum = 4096 <= m <= 32768 and low_latency is not True
    decode_sum = (2 <= m <= 64 and low_latency is not False) or (128 < m <= (1024 if fused_routes else 1023) and low_latency is True)
    if bf16_up and (decode_sum or prefill_sum or (model_hidden == 5120 and m <= 32768)):
        if w2_variant == 'frontpipe256' and 3 <= m <= 8:
            output = _C._m2_project_and_add_shared(routed, up_projection, shared, gates[:, 12], True)
        else:
            output = _C._m2_project_and_add_shared(routed, up_projection, shared, gates[:, 12])
        if output is not None:
            return output
    if bf16_up:
        projected = torch.nn.functional.linear(routed, up_projection)
    else:
        # Dispatch has retired, so its input storage can hold the quantized combine result.
        _C._dynamic_mx_quant_into(routed, sym_buffer.x[:m], sym_buffer.x_sf[:m], 1)
        projected = torch.empty_like(x, memory_format=torch.contiguous_format)
        _C.fp8_gemm_nt((sym_buffer.x[:m], sym_buffer.x_sf[:m]), up_projection, projected, recipe=(1, 1, 32))
    # The BF16 projection is a fresh tensor. Stream large batches in place
    # to avoid materializing both branches and the result in FP32.
    if m <= 64 or (bf16_up and (m <= 128 or prefill_sum or (low_latency is True and m < 1024))):
        _C._m2_shared_sum_(projected, shared, gates[:, 12])
        return projected
    return torch.addcmul(projected.float(), shared.float(), gates[:, 12:13].float()).bfloat16()
