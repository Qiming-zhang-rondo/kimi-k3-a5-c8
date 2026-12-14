"""Offline packing for routed INT2 weights consumed by the M2 decode kernel."""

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


def _transform(pair, shape, gate_up):
    q, sf = pair
    e, n, k = shape
    weights = torch.empty((e, n // 256, 256, k // 4), dtype=torch.uint8, device=q.device)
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

        # Match the W8 K32 NZ order. Each packed vector feeds four consecutive
        # 256-byte NZ vectors, so the AIV only needs lane-wise decoding.
        nz = _blocks(codes, gate_up).unflatten(-1, (k // 32, 32)).transpose(-3, -2)
        planes = nz.reshape(-1, 4, 256).unbind(1)
        weights[batch].copy_(_pack_codes(*planes).reshape_as(weights[batch]))
        scales[batch].copy_(_blocks(sf[batch], gate_up).transpose(-1, -2))
    if invalid and torch.stack(invalid).any().item():
        raise ValueError("INT2 values must be in [-2, 1]")
    if (scales.view(torch.uint8) == 255).any().item():
        raise ValueError("UE8M0 exponent 255 is reserved for NaN")
    return weights, scales


def transform_w2a8_weights(l1_weights, l2_weights):
    """Prepare both routed layers once at load time, outside NPU graph capture.

    Linear1 is [E,2I,H] (gate followed by up), Linear2 is [E,H,I]. Pass signed
    int8 or row-major uint8 from pack_int2 with K packed fourfold. Each layer
    takes an int16 scale tensor with two adjacent UE8M0 group-32 exponents per
    word. The kernel expands codes to exact E4M3 integers with no scale bias.
    """
    l1, l2 = _shape(l1_weights), _shape(l2_weights)
    if l1 != (l2[0], 2 * l2[2], l2[1]) or l1_weights[0].device != l2_weights[0].device:
        raise ValueError("expected Linear1 [E,2I,H] and Linear2 [E,H,I] on one device")
    return _transform(l1_weights, l1, True), _transform(l2_weights, l2, False)
