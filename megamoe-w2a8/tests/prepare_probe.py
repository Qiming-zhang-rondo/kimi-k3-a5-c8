"""One-device H=5120 input preparation. No EP group or expert weights required."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

MODES = ('serial', 'stream', 'fused')


def measure(torch, native, m, down, args):
    npu = torch.npu
    cpu = torch.Generator().manual_seed(args.seed + m)

    def inputs():
        x = torch.randn(m, 5120, generator=cpu, dtype=torch.bfloat16)
        ids = torch.rand(m, 512, generator=cpu).topk(12).indices
        gates = torch.randn(m, 13, generator=cpu).softmax(-1)
        return x.npu(), ids.npu(), gates.npu()

    main, side = npu.Stream(), npu.Stream()
    x, ids, gates = inputs()
    replacement = inputs()
    main.wait_stream(npu.current_stream())
    graphs, outputs = {}, {}
    with npu.stream(main):
        def alloc(n, dtype):
            return torch.empty((m, n), dtype=dtype, device=x.device)

        def prepare(mode, out):
            routed, sf, shared, shared_sf, indices, weights = out
            if mode == 'fused':
                scratch = alloc(1536, torch.bfloat16)
                native._m2_prepare_inputs(x, down, routed, sf, shared, shared_sf, scratch,
                                          (ids, gates, indices, weights), True)
                return scratch
            if mode == 'stream':
                side.wait_stream(main)
            else:
                indices.copy_(ids)
                weights.copy_(gates[:, :12])
            latent = x @ down
            if mode == 'stream':
                with npu.stream(side):
                    indices.copy_(ids)
                    weights.copy_(gates[:, :12])
                    native._dynamic_mx_quant_into(x, shared, shared_sf, 1)
            native._dynamic_mx_quant_into(latent, routed, sf, 1)
            if mode == 'stream':
                main.wait_stream(side)
            else:
                native._dynamic_mx_quant_into(x, shared, shared_sf, 1)
            return latent

        for mode in MODES:
            outputs[mode] = (alloc(1536, torch.float8_e4m3fn), alloc(24, torch.int16),
                             alloc(5120, torch.float8_e4m3fn), alloc(80, torch.int16),
                             alloc(12, torch.int64), alloc(12, torch.float32))
            for _ in range(3):
                prepare(mode, outputs[mode])
            npu.synchronize()

        captures = {}
        for mode in MODES:
            graphs[mode] = npu.NPUGraph()
            with npu.graph(graphs[mode], stream=main, pool=npu.graph_pool_handle()):
                captures[mode] = prepare(mode, outputs[mode])

        def as_bytes(tensor):
            return tensor.view(torch.uint8).cpu()

        def check():
            # Compare both MXFP8 views, both K32 scales, IDs and gates byte for byte.
            for mode, out in outputs.items():
                for i, tensor in enumerate(out):
                    ref = outputs['serial'][i]
                    if (mode != 'fused' or i >= 2) and not torch.equal(as_bytes(tensor), as_bytes(ref)):
                        raise AssertionError(f'M={m} {mode} output {i} differs from serial')
                if not torch.equal(out[4].cpu(), ids.cpu()) or not torch.equal(out[5].cpu(), gates.cpu()[:, :12]):
                    raise AssertionError('stale routes')

            # The mixed kernel uses its own BF16 GEMM. Validate its MX quantizer
            # against the exact latent that it produced, without masking cross-mode drift.
            for mode, latent in captures.items():
                if mode == 'stream' and not torch.equal(as_bytes(latent), as_bytes(captures['serial'])):
                    raise AssertionError('dual-stream BF16 projection differs from serial')
                expected = (alloc(1536, torch.float8_e4m3fn), alloc(24, torch.int16))
                native._dynamic_mx_quant_into(latent, *expected, 1)
                for test, ref in zip(outputs[mode][:2], expected):
                    if not torch.equal(as_bytes(test), as_bytes(ref)):
                        raise AssertionError(f'{mode} quantization disagrees with its BF16 projection')
            return {field: int((a.cpu() != b.cpu()).sum()) for field, a, b in (
                ('bf16_values', captures['serial'], captures['fused']),
                ('fp8_bytes', outputs['serial'][0].view(torch.uint8), outputs['fused'][0].view(torch.uint8)),
                ('scale_bytes', outputs['serial'][1].view(torch.uint8), outputs['fused'][1].view(torch.uint8)))}

        differences = []
        for update in (False, True):
            if update:
                for dst, src in zip((x, ids, gates), replacement):
                    dst.copy_(src)
            for mode in MODES:
                for out in outputs[mode]:
                    out.view(torch.uint8).fill_(0xA5)
                graphs[mode].replay()
            differences.append(check())

        samples = {mode: [] for mode in MODES}
        start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
        for i in range(args.samples + 2):
            for mode in MODES if i % 2 == 0 else reversed(MODES):
                start.record()
                for _ in range(args.repeats):
                    graphs[mode].replay()
                end.record()
                end.synchronize()
                us = start.elapsed_time(end) * 1000 / args.repeats
                if not (math.isfinite(us) and us > 0):
                    raise ValueError('invalid device time')
                if i >= 2:
                    samples[mode].append(us)
        if check() != differences[-1]:
            raise AssertionError('graph replay changed the mode comparison')
    return {key: dict(p50_us=median(vals), p95_us=sorted(vals)[math.ceil(.95 * len(vals)) - 1],
                      samples_us=vals, quant_exact=True, serial_equal=(key != 'fused' or not any(any(d.values()) for d in differences)),
                      fused_vs_serial=differences if key == 'fused' else []) for key, vals in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--sizes', nargs='+', type=int, default=[2, 4, 8])
    parser.add_argument('--seed', type=int, default=9013)
    parser.add_argument('--samples', type=int, default=40)
    parser.add_argument('--repeats', type=int, default=32)
    parser.add_argument('--output', type=Path, default=Path('results/prepare.json'))
    a = parser.parse_args()
    if min(a.samples, a.repeats, *a.sizes) <= 0 or max(a.sizes) > 8 or len(set(a.sizes)) != len(a.sizes):
        parser.error('use unique sizes 1..8 and positive sample counts')
    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(a.device)
    import deep_gemm as dg
    down = torch.randn(5120, 1536, generator=torch.Generator().manual_seed(a.seed),
                       dtype=torch.bfloat16).mul_(0.02).npu()
    rows = {}
    for m in a.sizes:
        rows[m] = measure(torch, dg._C, m, down, a)
        print(m, {k: round(v['p50_us'], 3) for k, v in rows[m].items()}, flush=True)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(dict(scope='prepare_only', hidden=5120, devices=1, seed=a.seed,
                                        samples=a.samples, repeats=a.repeats, rows=rows), allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
