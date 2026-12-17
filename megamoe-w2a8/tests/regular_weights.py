"""Matched GLM-4.5 EP8 weights for the regular (non-projected) SwiGLU path."""

import torch


HIDDEN, INTERMEDIATE, LOCAL_EXPERTS = 5120, 1536, 160 // 8
W8 = 'fp8xfp8+fp8xfp8'
W4 = 'fp8xfp4+fp8xfp4'


def _tables():
    # Each random checkpoint byte contains four independent MXFP2 codes.
    # Expand on CPU from the logical values, independently of the AIV decoder.
    codes = (torch.arange(256)[:, None] >> torch.arange(0, 8, 2)) & 3
    w8 = torch.tensor([.5, 2., -.5, -2.])[codes].to(torch.float8_e4m3fn)
    fp4 = torch.tensor([1, 4, 9, 12], dtype=torch.uint8)[codes]
    w4 = fp4[:, 0::2] | (fp4[:, 1::2] << 4)
    return w8.view(torch.uint8), w4


def _scales(gen, shape):
    # One UE8M0 byte per K32, packed two at a time in the checkpoint.
    return torch.randint(120, 123, (*shape[:-1], shape[-1] // 32),
                         generator=gen, dtype=torch.uint8).view(torch.int16)


def _expert(dg, gen, shapes, tables, layout, extra=()):
    raw, expanded, fp4 = [], [], []
    for n, k in shapes:
        q = torch.randint(256, (1, n, k // 4), generator=gen, dtype=torch.uint8)
        sf = _scales(gen, (1, n, k))
        raw.append((q, sf))
        idx = q.int()
        expanded.append((tables[0][idx].view(1, n, k).view(torch.float8_e4m3fn), sf))
        fp4.append((tables[1][idx].view(1, n, k // 2).view(torch.int8), sf))
    # Only the W4 transform adds six to the exponents to compensate for
    # the native unpacker's division by 64.
    packed = dict(w2=dg.transform_w2a8_weights(*raw, weight_format='mxfp2', layout=layout),
                w4=dg.transform_weights_for_mega_moe(*fp4, mma_type=W4, activation='swiglu'),
                w8=dg.transform_weights_for_mega_moe(*expanded, mma_type=W8, activation='swiglu'))
    for key, kind in (('zipnative', 'zip_native'), ('zipbits', 'zip_bits')):
        if key in extra:
            packed[key] = dg.transform_w2a8_weights(*raw, weight_format='mxfp2', layout=kind)
    if 'six' in extra:
        packed['six'] = dg.transform_weights_for_mega_moe(*fp4, mma_type=W4, w2_variant='six')
    return packed


def _six_expert(dg, gen, shapes):
    # Use all sixteen E2M1 codes. Compare both W4 layouts with the identical
    # checkpoint expressed in E4M3, with independently generated K32 scales.
    e2m1 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    codes = torch.arange(256)
    indices = torch.stack((codes & 15, codes >> 4), -1)
    table = torch.cat((e2m1, -e2m1))[indices].to(torch.float8_e4m3fn).view(torch.uint8)
    fp4, fp8 = [], []
    for n, k in shapes:
        raw = torch.randint(256, (1, n, k // 2), generator=gen, dtype=torch.uint8)
        sf = _scales(gen, (1, n, k))
        fp4.append((raw.view(torch.int8), sf))
        fp8.append((table[raw.int()].view(1, n, k).view(torch.float8_e4m3fn), sf))
    pack = dg.transform_weights_for_mega_moe
    return dict(w4=pack(*fp4, mma_type=W4), six=pack(*fp4, mma_type=W4, w2_variant='six'),
                w8=pack(*fp8, mma_type=W8))


def _make_weights(dg, rank, device, experts=LOCAL_EXPERTS, hidden=HIDDEN, intermediate=INTERMEDIATE,
                  w2_variant='paired'):
    layouts = {'paired': 'striped', 'mul4': 'mul', 'twice4': 'mul', 'zip4': 'zip4', 'zipi': 'zip4', 'zipflow': 'zip4',
               'zipnative': 'zip4', 'zipbits': 'zip4'}
    extra = w2_variant if isinstance(w2_variant, tuple) else (w2_variant,)
    if isinstance(w2_variant, tuple):
        w2_variant = 'zipflow'
    if w2_variant != 'six' and w2_variant not in layouts:
        raise ValueError(f'Unsupported regular W2 variant {w2_variant!r}')
    layout = layouts.get(w2_variant)
    shapes = ((2 * intermediate, hidden), (hidden, intermediate))
    tables = _tables()
    gen = torch.Generator().manual_seed(1729 + rank)
    routed = {}
    # Keep only one expert's temporary layouts on the host. Use byte views
    # for transfers so no FP8 or packed scale conversion occurs on the NPU.
    for i in range(experts):
        packed = _six_expert(dg, gen, shapes) if w2_variant == 'six' else _expert(
            dg, gen, shapes, tables, layout, extra=extra)
        for name, layers in packed.items():
            if i == 0:
                routed[name] = tuple(tuple(torch.empty((experts, *src.shape[1:]), dtype=src.dtype,
                                                       device=device) for src in pair) for pair in layers)
            for pair, targets in zip(layers, routed[name]):
                for src, dst in zip(pair, targets):
                    dst[i:i + 1].view(torch.uint8).copy_(src.view(torch.uint8))

    # The shared expert is replicated across ranks and has no expert index.
    shared_gen = torch.Generator().manual_seed(2293)
    shared = tuple((torch.randn(n, k, generator=shared_gen).to(torch.float8_e4m3fn),
                    _scales(shared_gen, (n, k))) for n, k in shapes)
    shared = dg.transform_weights_for_mega_moe(*shared, mma_type=W8, activation='swiglu')
    return routed, tuple(tuple(t.view(torch.uint8).to(device).view(t.dtype) for t in pair)
                         for pair in shared)


def make_weights(rank, w2_variant='paired'):
    """Return routed W2 (or six-lane W4), W4 and W8 plus one common W8 shared expert."""
    import deep_gemm as dg

    return _make_weights(dg, rank, 'npu', w2_variant=w2_variant)
