"""Create a separate EP8 source tree for a GLM twice4 scheduling trial.

From the component root, choose a fresh path outside the component:
    python3 tests/regular_schedule_trial.py /tmp/glm-stable2 --mode stable2
    cd /tmp/glm-stable2
    bash tests/regular_retest.sh

The generator itself uses no devices. Run the last command only under an
exclusive EP8 allocation. Use the unmodified component as the control.
"""
import argparse
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
INCLUDE = Path('deepgemm/deep_gemm/include/deep_gemm')
SCHED = INCLUDE / 'scheduler/mega_moe.hpp'
KERNEL = INCLUDE / 'mega_moe.hpp'
HOST = Path('tests/host_pipeline.cpp')
REPORT = Path('tests/ep8_regular.py')
MARKER = 'regular_schedule.json'
MODES = ('stable2', 'front2')


def change(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f'Expected {count} occurrences of {old!r}')
    return source.replace(old, new)


def scheduler(source, mode):
    # Each domain has six shared FC1 tasks on cores 0..5. The ordinary
    # routed FC1 wave starts at core 6, so its first ten lanes are free.
    if mode == 'stable2':
        body = '''                // Partition two waves into free lanes, then shared owners.
                // Keep the final partial wave's original active lanes. After
                // the first wave the contiguous prefix lags by at most six
                // tasks, covered by the regular 12-task FC2 lookahead.
                if (wave_base < 32u && local_task_idx < num_l1_tasks) {
                    const uint32_t cap = min(32u, num_l1_tasks);
                    const uint32_t early = cap / 16u * 10u + min(cap % 16u, 10u);
                    const uint32_t lane = local_task_idx - wave_base;
                    const uint32_t wave = wave_base / 16u;
                    local_task_idx = lane < 10u ? wave * 10u + lane : early + wave * 6u + lane - 10u;
                }'''
    elif mode == 'front2':
        body = '''                // Two ten-core waves, then all cores from core zero.
                // Every core advances before skipping. FC2 sees the number
                // of real FC1 tasks issued, with no padding or holes.
                if (wave_base < 20u) {
                    l1_base = wave_base + 10u;
                    if (local_core_idx < 6u)
                        continue;
                } else {
                    local_task_idx = wave_base + local_core_idx;
                }'''
    else:
        raise ValueError(f'Unknown schedule {mode!r}')
    source = change(source, 'bool kTailBalance = false, uint32_t kFrontWaves = 0>',
                    'bool kTailBalance = false, uint32_t kFrontWaves = 0, bool kRegularFront = false>')
    anchor = '        state.task_base[phase_idx] += kNumAICoresPerDomain;'
    return change(source, anchor, anchor + '''
        if constexpr (kRegularFront && kLowLatency && !kConfig.m2_projected &&
                      kConfig.w2_lut == layout::kMxFp2Lut && kConfig.num_ranks == 8 &&
                      kConfig.num_experts == 160 && kConfig.num_topk == 8 &&
                      kConfig.num_shared_experts == 1 && kConfig.hidden == 5120 &&
                      kConfig.intermediate_hidden == 1536) {
            static_assert(kNumAICoresPerDomain == 16 && num_local_n_blocks[0] == 6 &&
                          num_local_n_blocks[1] == 10 && num_local_n_blocks[2] == 6 &&
                          kConfig.get_num_ring_blocks() >= 20);
            if (phase == BlockPhase::kLinear1 && num_shared_tokens >= 1 &&
                    num_shared_tokens <= 8 && num_routed_m_blocks <= 20) {
''' + body + '''
            }
        }''')


def kernel(source):
    # AIC and AIV1 see the public variant. AIV0 sees the producer ID.
    # Keep the existing M2 policy and its packed weight layout intact.
    call = '::balance_tail, W2Policy<kW2Variant>::front_waves'
    source = change(source, call + '>(', call + ', kW2Variant == 33>(', 2)
    head, sep, tail = source.partition('inline void aiv0_w2_decode_pipeline(')
    return head + sep + change(tail, 'false, kFrontWaves>(', 'false, kFrontWaves, kVariant == 17>(')


def generate(folder, mode):
    target = folder.resolve()
    if folder.is_symlink() or target.exists() or ROOT in target.parents:
        raise ValueError('Choose a new directory outside the component')
    if (ROOT / MARKER).exists() or (ROOT / 'regular_trace.json').exists():
        raise ValueError('Start from an unmodified component')
    # Validate all anchors before creating anything. The CPU reference
    # consumer must use the same task order as the copied device producer.
    report = '    report = dict(meta=meta, records=records)'
    edits = {
        SCHED: scheduler((ROOT / SCHED).read_text(), mode),
        KERNEL: kernel((ROOT / KERNEL).read_text()),
        HOST: change((ROOT / HOST).read_text(), 'false,FrontWaves>(', 'false,FrontWaves,Variant==17>('),
        REPORT: change((ROOT / REPORT).read_text(), report,
                       f"    if args.w2_variant == 'twice4':\n        meta['schedule_trial'] = {mode!r}\n" + report),
    }
    target.mkdir(parents=True)
    ignore = shutil.ignore_patterns('*.so', '*.pyc', '__pycache__', 'build', '.run')
    for name in ('tests', 'deepgemm'):
        shutil.copytree(ROOT / name, target / name, ignore=ignore)
    shutil.copy2(ROOT / 'run.sh', target / 'run.sh')
    for path, text in edits.items():
        (target / path).write_text(text)
    (target / MARKER).write_text(json.dumps(dict(mode=mode, w2_variant='twice4'), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--mode', choices=MODES, required=True)
    args = parser.parse_args()
    try:
        generate(args.folder, args.mode)
    except ValueError as exc:
        parser.error(str(exc))
    print(f'Created {args.mode} trial in {args.folder.resolve()}')


if __name__ == '__main__':
    main()
