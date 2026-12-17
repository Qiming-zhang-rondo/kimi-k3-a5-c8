"""Offline packing for INT2 and the project's symmetric 1:4 MXFP2 format."""

import torch


def _pack_codes(a, b, c, d):
    # Each argument holds a two-bit field in the low bits of a uint8.
    return a + b * 4 + c * 16 + d * 64


def _unpack_codes(packed):
    # Integer division also works on torch_npu builds lacking uint8 right shift.
    words = packed.to(torch.int32)
    return torch.stack([((words // divisor) % 4).to(torch.uint8)
                        for divisor in (1, 4, 16, 64)], dim=-1).flatten(-2)


def pack_int2(q: torch.Tensor) -> torch.Tensor:
    """Pack signed int8 values -2..1 along K, first value in bits 1:0."""
    if q.dtype != torch.int8 or q.ndim == 0 or q.size(-1) % 4:
        raise ValueError("expected signed int8 with K divisible by 4")
    if ((q < -2) | (q > 1)).any().item():
        raise ValueError("INT2 values must be in [-2, 1]")
    return _pack_codes(*(q.view(torch.uint8)[..., lane::4] & 3 for lane in range(4)))


def unpack_int2(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_int2 for row-major checkpoints, before NZ conversion."""
    if packed.dtype != torch.uint8 or packed.ndim == 0:
        raise ValueError("expected uint8 with a packed K dimension")
    return (_unpack_codes(packed).to(torch.int8) ^ 2) - 2


def pack_mxfp2(codes: torch.Tensor) -> torch.Tensor:
    """Pack codes 0..3 (+0.5, +2, -0.5, -2), low two bits first along K."""
    if (not torch.is_tensor(codes) or codes.dtype != torch.uint8 or codes.ndim == 0
            or codes.size(-1) % 4 or (codes > 3).any().item()):
        raise ValueError("expected uint8 codes 0..3 with K divisible by 4")
    return _pack_codes(*(codes[..., lane::4] for lane in range(4)))


def unpack_mxfp2(packed: torch.Tensor) -> torch.Tensor:
    """Decode project MXFP2 bytes to float32 before applying the shared exponent."""
    if not torch.is_tensor(packed) or packed.dtype != torch.uint8 or packed.ndim == 0:
        raise ValueError("expected uint8 with a packed K dimension")
    table = torch.tensor([0.5, 2., -0.5, -2.], dtype=torch.float32, device=packed.device)
    return table[_unpack_codes(packed).long()]


def dequantize_mxfp2(packed: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """Decode row-major W2_SYM14_K32 checkpoint bytes and int16 UE8M0 pairs."""
    if (not torch.is_tensor(packed) or packed.dtype != torch.uint8 or packed.ndim == 0
            or not packed.numel() or packed.size(-1) % 16 or not torch.is_tensor(sf)
            or sf.dtype != torch.int16 or sf.device != packed.device
            or sf.shape != (*packed.shape[:-1], packed.size(-1) // 16)):
        raise ValueError("expected uint8 [...,K/4] and int16 [...,K/64] on the same device")
    exponents = sf.contiguous().view(torch.uint8)
    if (exponents == 255).any().item():
        raise ValueError("UE8M0 exponent 255 is reserved for NaN")
    values = unpack_mxfp2(packed).unflatten(-1, (-1, 32))
    if ((exponents == 254) & (values.abs().amax(-1) == 2)).any().item():
        raise ValueError("magnitude 2 at exponent 127 overflows float32")
    return (values * torch.exp2(exponents.float() - 127).unsqueeze(-1)).flatten(-2)


def _quantize_rows(rows, offset):
    groups = rows.contiguous().view(-1, 32).double()
    if not torch.isfinite(groups).all().item():
        raise ValueError("MXFP2 weights must be finite")
    magnitude = groups.abs()
    peak = magnitude.amax(1, keepdim=True)
    # frexp avoids taking a log of zero or underflowing peak/2.
    e0 = torch.frexp(peak).exponent - 2
    e0[peak == 0] = -127
    # A group at e=127 must use only small magnitudes for finite FP32 decode.
    limit = torch.where(peak > 1.25 * 2.**127, 126, 127)
    best_error = torch.full_like(peak, float("inf"))
    best_e = torch.full_like(e0, 126)
    # If a float64 input is huge, all eight exponents collapse to 126.
    # Bound the score in that case to avoid overflowing the squared residual.
    magnitude.clamp_max_(2.**132)
    for delta in range(-3, 5):
        exponent = torch.minimum((e0 + delta).clamp_min(-127), limit)
        scale = torch.exp2(exponent.double())
        target = torch.where(magnitude > 1.25 * scale, 2. * scale, 0.5 * scale)
        error = (magnitude - target).square_().sum(1, keepdim=True)
        best_e = torch.where(error < best_error, exponent, best_e)
        best_error = torch.minimum(error, best_error)

    # Deterministic multiplicative hash of the logical position, including the
    # batch offset. Signed zeros use the same rule, independent of chunk size.
    negative = groups < 0
    zeros = (groups == 0).flatten().nonzero().flatten()
    hashed = (zeros + offset) * 0x9E3779B1 + 0x85EBCA6B
    negative.view(-1)[zeros] = ((hashed >> 31) & 1).bool()
    large = magnitude > 1.25 * torch.exp2(best_e.double())
    codes = negative.to(torch.uint8) * 2 + large.to(torch.uint8)
    packed = _pack_codes(*(codes[:, lane::4] for lane in range(4)))
    scales = (best_e + 127).to(torch.uint8).view(rows.size(0), -1)
    return packed.view(rows.size(0), -1), scales.view(torch.int16)


@torch.no_grad()
def quantize_mxfp2(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline CPU quantization of [N,K] or [E,N,K] to W2_SYM14_K32.

    Per K32 group, minimize squared error over e0-3..e0+4 with e0=floor(log2(amax/2)).
    Ties prefer the lower exponent and the smaller amplitude. Zero groups use
    exponent -127. The smallest nonzero reconstruction magnitude is 2**-128.
    """
    if (not torch.is_tensor(weight) or weight.device.type != "cpu" or weight.ndim not in (2, 3)
            or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or not weight.numel() or weight.size(-1) % 64):
        raise ValueError("expected non-empty floating CPU [N,K] or [E,N,K] with K divisible by 64")
    k = weight.size(-1)
    packed = torch.empty((*weight.shape[:-1], k // 4), dtype=torch.uint8, device="cpu")
    scales = torch.empty((*weight.shape[:-1], k // 64), dtype=torch.int16, device="cpu")
    # Keep only a chunk of at most ~256 Ki values (or one row) in float64.
    chunk = max(1, (1 << 18) // k)
    offset = 0
    for x, p, s in zip(*(t if t.ndim == 3 else t.unsqueeze(0) for t in (weight, packed, scales))):
        for start in range(0, x.size(0), chunk):
            batch = slice(start, start + chunk)
            p[batch], s[batch] = _quantize_rows(x[batch], offset)
            offset += x[batch].numel()
    return packed, scales


def _shape(pair):
    if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(torch.is_tensor(t) for t in pair):
        raise ValueError("expected a pair of weight and scale tensors")
    q, sf = pair
    if q.ndim != 3 or q.dtype not in (torch.int8, torch.uint8):
        raise ValueError("expected int8 [E,N,K] or packed uint8 [E,N,K/4]")
    e, n, k = q.shape
    if q.dtype == torch.uint8:
        k *= 4
    if min(e, n, k) <= 0 or n % 256 or k % 256:
        raise ValueError("expected non-empty experts with N and K divisible by 256")
    if sf.device != q.device or sf.dtype != torch.int16 or sf.shape != (e, n, k // 64):
        raise ValueError("expected int16 UE8M0 pairs [E,N,K/64] on the weight device")
    return e, n, k


def _blocks(x, gate_up):
    n, k = x.shape[-2:]
    if gate_up:
        # Every 256-channel Linear1 block contains 128 gate and matching up rows.
        x = x.reshape(-1, 2, n // 256, 128, k).transpose(1, 2)
    return x.reshape(-1, n // 256, 256, k)


def _mul_encoding(device):
    # The first three codes select x bits (2,5), (0,3), (4,7). The last
    # selects bits (3,6) of 5*x = x + (x << 2), determining x1 then x6.
    # Invert this bijection once for both layers, outside the device VF.
    table = [-1] * 256
    for x in range(256):
        a = ((x >> 2) & 1) | ((x >> 4) & 2)
        b = (x & 1) | ((x >> 2) & 2)
        c = ((x >> 4) & 1) | ((x >> 6) & 2)
        d = (((5 * x) >> 3) & 1) | (((5 * x) >> 5) & 2)
        table[_pack_codes(a, b, c, d)] = x
    if -1 in table:
        raise RuntimeError("incomplete MXFP2 mul encoding")
    return torch.tensor(table, dtype=torch.uint8, device=device)


def _transform(pair, shape, gate_up, layout, mul_encoding):
    q, sf = pair
    e, n, k = shape
    if layout == "striped":
        output_shape = (e, n // 256, 256, k // 4)
    else:
        tile_shape = {"zip_bits": (512, 32), "zip_native": (256, 64),
                      "zip4": (128, 128), "mul": (64, 256)}[layout]
        output_shape = (e, n // 256, k // 256, *tile_shape)
    weights = torch.empty(output_shape, dtype=torch.uint8, device=q.device)
    scales = torch.empty((e, n // 256, k // 64, 256), dtype=torch.int16, device=q.device)
    # Bound temporary expansion to ~8 Mi elements or one expert, whichever is larger.
    chunk = max(1, (8 << 20) // (n * k))
    invalid = []
    for start in range(0, e, chunk):
        batch = slice(start, start + chunk)
        raw = q[batch]
        if raw.dtype == torch.int8:
            invalid.append(((raw < -2) | (raw > 1)).any())
            codes = raw.view(torch.uint8) & 3
        else:
            codes = _unpack_codes(raw)

        # All layouts decode to the same K32 NZ order as W8.
        nz = _blocks(codes, gate_up).unflatten(-1, (k // 32, 32)).transpose(-3, -2)
        if layout == "striped":
            # Each packed vector feeds four consecutive 256-byte NZ vectors.
            packed = _pack_codes(*nz.reshape(-1, 4, 256).unbind(1))
        else:
            # Each byte encodes an adjacent pair and a second pair in
            # the next 256 B NZ vector (zip4) or 32 KiB tile half (mul).
            span = 16384 if layout == "mul" else 128
            lo, hi = nz.reshape(-1, 2, span, 2).unbind(1)
            a, b, c, d = lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1]
            if layout == "zip_bits":
                # a | (b << 4) | (c << 2) | (d << 6), no mul encoding.
                packed = _pack_codes(a, c, b, d)
            else:
                packed = mul_encoding[_pack_codes(a, b, c, d).long()]
            if layout in ("zip_native", "zip_bits"):
                # Within each K256 tile, pair the two K32 fragments of
                # each row before transfer. All code bytes stay intact.
                packed = packed.view(-1, 4, 2, 16, 8, 16).permute(0, 1, 3, 4, 2, 5).contiguous()
        weights[batch].copy_(packed.reshape_as(weights[batch]))
        scales[batch].copy_(_blocks(sf[batch], gate_up).transpose(-1, -2))
    if invalid and torch.stack(invalid).any().item():
        raise ValueError("INT2 values must be in [-2, 1]")
    if (scales.view(torch.uint8) == 255).any().item():
        raise ValueError("UE8M0 exponent 255 is reserved for NaN")
    return weights, scales


def transform_w2a8_weights(l1_weights, l2_weights, *, weight_format="int2", layout="striped"):
    """Prepare both routed layers once at load time, outside NPU graph capture.

    Linear1 is [E,2I,H] (gate followed by up), Linear2 is [E,H,I]. Pass signed
    int8 or row-major uint8 from pack_int2 with K packed fourfold for "int2".
    For "mxfp2" pass uint8 tensors from pack_mxfp2 or quantize_mxfp2. Each layer
    takes an int16 scale tensor with two adjacent UE8M0 group-32 exponents per
    word. The kernel expands codes to exact E4M3 values with no scale bias.

    For a logical [E,N,K] weight, "striped" returns [E,N/256,256,K/4].
    MXFP2-only "mul" returns [E,N/256,K/256,64,256] for the mul decoder.
    MXFP2-only "zip4" returns [E,N/256,K/256,128,128] for the zip4 decoder.
    "zip_lut" uses identical packing for INT2 and MXFP2. It preserves raw
    two-bit codes. The runtime buffer's mma_type selects their interpretation.
    "zip_native" pairs the two K32 fragments of a K64 group in the zip4
    stream and returns [E,N/256,K/256,256,64] for INT2 or MXFP2.
    "zip_bits" keeps that K32 pairing with raw two-bit fields in a,c,b,d
    order and returns [E,N/256,K/256,512,32] for INT2 or MXFP2. This
    layout is shared by zipbits, zipahead and zipa8.
    All preserve the [E,N/256,K/64,256] scale layout.
    """
    l1, l2 = _shape(l1_weights), _shape(l2_weights)
    if weight_format not in ("int2", "mxfp2"):
        raise ValueError("expected weight_format='int2' or 'mxfp2'")
    if layout not in ("striped", "mul", "zip4", "zip_lut", "zip_native", "zip_bits"):
        raise ValueError("expected layout='striped', 'mul', 'zip4', 'zip_lut', 'zip_native' or 'zip_bits'")
    if layout in ("mul", "zip4") and weight_format != "mxfp2":
        raise ValueError(f"layout={layout!r} requires weight_format='mxfp2'")
    if layout == "zip_lut":
        layout = "zip4"
    if weight_format == "mxfp2" and any(pair[0].dtype != torch.uint8 for pair in (l1_weights, l2_weights)):
        raise ValueError("MXFP2 requires packed uint8 weights for both layers")
    if l1 != (l2[0], 2 * l2[2], l2[1]) or l1_weights[0].device != l2_weights[0].device:
        raise ValueError("expected Linear1 [E,2I,H] and Linear2 [E,H,I] on one device")
    encoding = _mul_encoding(l1_weights[0].device) if layout not in ("striped", "zip_bits") else None
    return _transform(l1_weights, l1, True, layout, encoding), _transform(l2_weights, l2, False, layout, encoding)
