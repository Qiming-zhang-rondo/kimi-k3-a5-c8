"""Single-device weight pipeline microbenchmark. See README for timing and scope."""
import argparse
import json
import math
import os
import statistics
from pathlib import Path

# The order matches the w2_aiv_probe_impl template specializations.
DECODERS = ('w4', 'mask', 'fast', 'paired', 'bits', 'lut', 'hybrid', 'hybrid8', 'mul4', 'twice4', 'zip4', 'zipi',
            'mx_lut4', 'int_lut4', 'mx_lut8', 'int_lut8', 'mx_native4', 'int_native4', 'mx_bits4', 'int_bits4')
CODEBOOK_STAGES = ('decode', 'decode_write', 'credits')
ZIPI_STAGES = ('decode', 'decode_write', 'credits', 'l0', 'l0_resident')
SWEEP = ('vector25', 'vector50', 'vector75', 'copy25', 'copy50', 'copy75')
STAGES = ('read', 'decode', 'write', 'read_decode', 'decode_write', 'pipe', 'credits', 'credits1', 'credits3',
          'credits_resident', 'l0', 'l0_resident', 'dual_credits', 'dual_l0', 'dual_small', 'half72', 'half80', 'half88', 'half88_credits') + SWEEP
CORES, TILE = 32, 65536


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--decoders', choices=DECODERS, nargs='+', default=['w4', 'mask', 'paired'])
    p.add_argument('--stages', choices=STAGES, nargs='+')
    p.add_argument('--short', type=int, default=108)
    p.add_argument('--long', type=int, default=216)
    p.add_argument('--banks', type=int, default=4, help='distinct input regions per replay')
    p.add_argument('--samples', type=int, default=31)
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--output', type=Path, default=Path('results/aiv.json'))
    p.add_argument('--profile', action='store_true', help='one eager call for msprof op')
    args = p.parse_args(argv)
    if set(args.decoders).intersection(DECODERS[12:]):
        if args.stages is None:
            args.stages = list(CODEBOOK_STAGES)
        if set(args.stages) - set(CODEBOOK_STAGES):
            p.error('LUT decoder supports decode, decode_write, credits')
    if args.stages is None:
        args.stages = list(ZIPI_STAGES if 'zipi' in args.decoders else STAGES[:7])
    if 'zipi' in args.decoders and set(args.stages) - set(ZIPI_STAGES):
        p.error('zipi supports only ' + ', '.join(ZIPI_STAGES))
    if not (6 <= args.short < args.long <= 1020 and args.short % 6 == args.long % 6 == 0):
        p.error('choose 6 <= short < long <= 1020, both multiples of six')
    if not 1 <= args.banks <= 8 or min(args.samples, args.repeats) < 1:
        p.error('choose 1..8 banks and positive repeats and samples')
    if 'credits3' in args.stages and 'w4' in args.decoders:
        p.error('W4 needs 128 KiB of packed slots. Three decoded slots exceed UB capacity.')
    if set(args.stages).intersection(SWEEP) and set(args.decoders) - {'w4', 'twice4'}:
        p.error('The resident vector/copy sweep supports w4 and twice4')
    if set(args.stages).intersection(('half72', 'half80', 'half88', 'half88_credits')) and set(args.decoders).intersection(('w4', 'mul4', 'twice4', 'zip4')):
        p.error('K128 split requires striped W2 weights')
    if args.profile and (len(args.decoders) != 1 or len(args.stages) != 1):
        p.error('--profile requires one decoder and one stage')
    return args


def reference(src, d, stage):
    # Independent E4M3 bytes from the packed NZ stream, before Cube applies SF.
    import torch
    if d in DECODERS[12:]:
        if stage not in CODEBOOK_STAGES:
            raise ValueError('Unsupported LUT stage')
        if 'bits' in d:
            # Undo the nibble packing independently of the SIMD bit masks.
            stripes = src.reshape(-1, CORES, 6, TILE // 4)
            x = stripes[0, :, 0] if stage != 'credits' else stripes[-1, :, -1]
            x = x.reshape(CORES, -1, 256)
            codes = torch.stack((x & 3, (x >> 4) & 3, (x >> 2) & 3, x >> 6), 2)
            table = [0, 2, 12, 10] if d.startswith('int') else [2, 6, 10, 14]
            v = torch.tensor(table, dtype=torch.uint8)[codes.long()]
            return (v[:, :, 0::2] | (v[:, :, 1::2] << 4)).reshape(CORES, -1)
        if 'native' in d:
            src = src.reshape(-1, 4, 16, 8, 2, 16).permute(0, 1, 4, 2, 3, 5).contiguous().reshape(-1)
        decoded = reference(src, 'zip4', stage)
        lookup = torch.zeros(256, dtype=torch.uint8)
        if d.endswith('4'):
            table = [0, 2, 12, 10] if d.startswith('int') else [1, 4, 9, 12]
        else:
            table = [0, 0x38, 0xc0, 0xb8] if d.startswith('int') else [0x30, 0x40, 0xb0, 0xc0]
        lookup[[0x30, 0x40, 0xb0, 0xc0]] = torch.tensor(table, dtype=torch.uint8)
        vals = lookup[decoded.long()]
        if d.endswith('8'):
            return vals
        native = vals.reshape(CORES, 4, 2, 256, 32).transpose(2, 3).reshape(CORES, -1)
        return native[:, ::2] | (native[:, 1::2] << 4)
    if d == 'zipi':
        if stage not in ZIPI_STAGES:
            raise ValueError(f'Unsupported zipi stage {stage}')
        # Only the UB ping-pong layout changes. GM and L1 are both dense.
        d = 'zip4'
    size = TILE // (2 if d == 'w4' else 4)
    stripes = src.view(-1, CORES, 6, size)
    if stage.startswith('dual_'):
        # The producers each export the last NZ tile they decoded.
        return torch.stack([reference(stripes[-1:, :, j:j+1].expand(-1, -1, 6, -1).contiguous(), d, 'decode')
                            for j in (4, 5)], dim=1).reshape(2 * CORES, TILE)
    if stage == 'write':
        return stripes[0].reshape(CORES, -1)[:, :TILE]
    x = stripes[0, :, 0] if stage in ('decode', 'decode_write', *SWEEP) else stripes[-1, :, -1]
    if stage in ('credits_resident', 'l0_resident'):
        slots = 4 if d == 'w4' else 3
        x = stripes[0, :, (stripes.size(0) * 6 - 1) % slots]
    if stage == 'read':
        return x
    if d == 'w4':
        values = torch.stack([x & 15, x >> 4], dim=-1)
        return (((values & 7) << 2) | ((values & 8) << 4)).reshape(CORES, TILE)
    lut = torch.tensor([0x30, 0x40, 0xb0, 0xc0], dtype=torch.uint8)
    if d in ('mul4', 'twice4', 'zip4'):
        # Each byte contributes one adjacent pair per half-tile. Recover the
        # logical sign and magnitude fields independently of the VF products.
        a = ((x >> 2) & 1) | ((x >> 4) & 2)
        b = (x & 1) | ((x >> 2) & 2)
        c = ((x >> 4) & 1) | ((x >> 6) & 2)
        y = x * 5
        e = ((y >> 3) & 1) | ((y >> 5) & 2)
        pairs = torch.stack((torch.stack((a, b), -1), torch.stack((c, e), -1)), dim=1)
        if d == 'zip4':
            pairs = pairs.reshape(CORES, 2, -1, 128, 2).transpose(1, 2)
        return lut[pairs.long()].reshape(CORES, TILE)
    codes = torch.stack([(x.reshape(CORES, -1, 256) >> shift) & 3 for shift in (0, 2, 4, 6)], dim=2)
    return lut[codes.long()].reshape(CORES, TILE)


def summary(short_us, long_us, delta):
    if not short_us or len(short_us) != len(long_us) or delta <= 0:
        raise ValueError('expected paired nonempty measurements')
    slopes = [(b-a)*1000/delta for a, b in zip(short_us, long_us)]
    def stats(values):
        return {'p50': statistics.median(values), 'p95': sorted(values)[math.ceil(len(values)*.95)-1]}
    return {'short_us': stats(short_us), 'long_us': stats(long_us), 'ns_per_tile': stats(slopes),
            'raw_short_us': short_us, 'raw_long_us': long_us}


def main():
    args = parse_args()
    import torch
    import torch_npu  # noqa: F401
    import deep_gemm as dg
    torch.npu.set_device(args.device)
    if dg.get_num_sms() != CORES:
        raise RuntimeError('expected 32 AIC blocks')
    gen = torch.Generator().manual_seed(5120)
    storage = torch.empty((2 * CORES, TILE), dtype=torch.uint8, device='npu')
    banks = 1 if args.profile else args.banks
    width = TILE // (2 if 'w4' in args.decoders else 4)
    # All decoders of the same width share the exact same allocation.
    host = [torch.randint(256, (CORES * args.long * width,), dtype=torch.uint8, generator=gen)
            for _ in range(banks)]
    device = [x.to('npu') for x in host]
    result = {'revision': os.getenv('W2_REVISION'), 'source_id': os.getenv('W2_SOURCE_ID'),
              'cores': CORES, 'tile': TILE, 'short': args.short, 'long': args.long,
              'banks': banks, 'repeats': args.repeats, 'samples': args.samples, 'records': {}}
    graphs = {}
    timings = {}
    for d in dict.fromkeys(args.decoders):
        size = TILE // (2 if d == 'w4' else 4)
        for stage in dict.fromkeys(args.stages):
            out = storage if stage.startswith('dual_') else storage[:CORES]
            for count in ([args.long] if args.profile else [args.short, args.long]):
                key = (d, stage, count)
                n = CORES * count * size
                inputs = [x[:n].view(CORES, count, size) for x in device]
                def launch(x):
                    dg._C._w2_aiv_probe(x, out, DECODERS.index(d), STAGES.index(stage))
                if not args.profile:
                    out.fill_(0x55)
                launch(inputs[0])
                torch.npu.synchronize()
                def check(bank):
                    gold = reference(host[bank][:n], d, stage)
                    actual = out.cpu()[:, :gold.size(1)]
                    if not torch.equal(actual, gold):
                        raise AssertionError(f'{key} bank {bank}: {(actual != gold).sum().item()} mismatched UB bytes')
                check(0)
                if args.profile:
                    print(f'{d}/{stage} x {count} eager UB sample exact')
                    return
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    for x in inputs:
                        launch(x)
                out.fill_(0xaa)
                graph.replay()
                torch.npu.synchronize()
                check(-1)
                graphs[key] = graph
                timings[key] = []
            print(f'{d}/{stage} eager and replay UB samples exact', flush=True)

    for graph in graphs.values():
        for _ in range(3):
            graph.replay()
    torch.npu.synchronize()
    for i in range(args.samples):
        for key in (graphs if i % 2 == 0 else reversed(graphs)):
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(args.repeats):
                graphs[key].replay()
            end.record()
            end.synchronize()
            timings[key].append(start.elapsed_time(end)*1000/(args.repeats*banks))
    for d, stage, count in graphs:
        if count != args.long:
            continue
        row = summary(timings[d, stage, args.short], timings[d, stage, args.long], args.long - args.short)
        row['ub_sample_exact'] = True
        result['records'].setdefault(d, {})[stage] = row
        print(f"{d:6} {stage:13} {row['ns_per_tile']['p50']:7.2f} ns/tile   {row['long_us']['p50']:7.2f} us/launch")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
