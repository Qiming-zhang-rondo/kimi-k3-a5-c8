"""Build a separate diagnostic source tree for the regular EP8 graph.

Never share a SymmBuffer between a diagnostic and normal build. Both host
and device must see the additional 8192-byte prefix. All edits are applied
only to a new directory, before run.sh calculates the build fingerprint.
"""
import argparse
import json
from pathlib import Path
import shutil


SLOTS = """aic_start aic_end meta_wait dispatch_wait linear1_wait combine_wait
fc1_tasks fc2_tasks consumer_index consumer_wait consumer_control cleanup_wait inter_wait
first_route last_route first_fc2 aiv0_start producer_start first_write last_write tiles
aiv0_end producer_index producer_wait producer_control aiv1_start aiv1_loop_end
aiv1_end producer_end meta_end probe_mode magic""".split()
MODES = ('window', 'edges', 'inputs', 'decode', 'fc2')


def change(src, needle, result):
    if src.count(needle) != 1:
        raise ValueError(f'Unexpected matches ({src.count(needle)}) for {needle}')
    return src.replace(needle, result)


def wrap_wait(src, token, counter):
    return change(src, token, '{ const auto begin_probe = probe_time();\n' + token +
                  '\n            ' + counter + ' += probe_time() - begin_probe; }')


def sample(src, token, stream, side, guard='true', target='trace_n == trace_target'):
    # Exactly one original wait, with a same-pipe completion event on each
    # side. Also time a back-to-back event without any payload as a control.
    # Never instrument both sides of a given handshake on the same core.
    test = f'''{{
                    const bool measure = ({guard}) && ({target}) && (core_idx & 1u) == {side};
                    uint64_t tick = 0;
                    if (measure) {{
                        probe_fence<{stream}>();
                        tick = probe_time();
                    }}
                    {token}
                    if (measure) {{
                        probe_fence<{stream}>();
                        const auto done = probe_time();
                        probe_fence<{stream}>();
                        const auto control = probe_time();
                        trace_idx = trace_n + 1;
                        trace_wait = done - tick;
                        trace_base = control - done;
                    }}
                }}'''
    return change(src, token, test)


def stamps(start, fields):
    return '\n'.join(f'    probe_store<kWorkspace>(buffer, core_idx, {i}, {expr});'
                     for i, expr in enumerate(fields.split(), start))


def instrument(source, mode):
    s = change(source, 'using layout::BLOCK_N;', '''using layout::BLOCK_N;
__aicore__ __forceinline__ uint64_t probe_time() {
    return static_cast<uint64_t>(asc_get_system_cycle());
}
template <const auto& W>
__aicore__ __forceinline__ void probe_store(__gm__ uint8_t* b, uint32_t core, uint32_t slot, uint64_t value) {
    asc_store_dev(W.debug_cycles.get_ptr(b, core * 32 + slot), value);
}
template <pipe_t P>
__aicore__ __forceinline__ void probe_fence() {
    // Direct MTE1 -> S markers disappear in the 950DT mix binary.
    // Slot 7 is free (A has 0..2 and SF 3..6) on MTE1 -> MTE2.
    if constexpr (P == PIPE_MTE1) {
        constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> ack{7};
        constexpr PipeEvent<PIPE_MTE2, PIPE_S> done{7};
        notify<PIPE_MTE1, PIPE_MTE2>(ack);
        wait<PIPE_MTE1, PIPE_MTE2>(ack);
        notify<PIPE_MTE2, PIPE_S>(done);
        wait<PIPE_MTE2, PIPE_S>(done);
    } else {
        constexpr PipeEvent<P, PIPE_S> ev{7};
        notify<P, PIPE_S>(ev);
        wait<P, PIPE_S>(ev);
    }
}''')
    common = '''
    uint32_t trace_n = 0, trace_idx = 0;
    uint64_t trace_wait = 0, trace_base = 0;
    const uint32_t trace_target = 5 + ((core_idx / 2) * 7 + core_idx / 16) % 15;
'''
    if mode == 'fc2':
        # Sample the second routed FC2 task. Swap the two core cohorts to
        # avoid attributing an odd/even ownership bias to one side.
        common = '''
    uint32_t trace_n = 0, trace_idx = 0;
    uint64_t trace_wait = 0, trace_base = 0;
    const uint32_t trace_target = (core_idx / 2) % 6;
'''
    head, rest = s.split('inline void aiv0_w2_decode_pipeline', 1)
    w2, rest = rest.split('inline void aiv0_weight_pipeline', 1)
    w4, rest = rest.split('inline void aic_gemm_pipeline', 1)
    aic, rest = rest.split('// In split mode AIV0 pulls tokens', 1)
    def producer(src, is_w2):
        begin = src.index('{') + 1
        src = src[:begin] + common + '''
    const auto trace_begin = probe_time();
    uint64_t first_write = 0, last_write = 0;
''' + src[begin:]
        # Only the ordinary dequantization branch is compiled for regular.
        b, z, p = ('b','z','p') if is_w2 else ('l1b_stage_idx','nz_stage_idx','fp4_stage_idx')
        split = '    } else {\n        // Pair: 2+2+2' if is_w2 else '                // Load packed FP4\n'
        left, right = src.split(split, 1)
        target = left if is_w2 else right
        if mode == 'edges':
            target = sample(target, f'wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, {b});', 'PIPE_MTE3', 1)
        elif mode == 'fc2':
            if is_w2:
                target = change(target, 'while (src != nullptr) {',
                                'uint32_t trace_fc2 = 0;\n    while (src != nullptr) {\n'
                                '            if (stripe_tiles == kSecondTiles) ++trace_fc2;')
                guard = 'length == kSecondTiles && trace_fc2 == 2'
                ordinal = 'tile'
            else:
                left = change(left, 'uint32_t trace_n = 0,', 'uint32_t trace_fc2 = 0, trace_n = 0,')
                left = change(left, 'const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1;',
                              'const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1;\n'
                              '        if (!is_linear1 && !shared_l2) ++trace_fc2;')
                guard = '!is_linear1 && !shared_l2 && trace_fc2 == 2'
                ordinal = 'k_idx / BLOCK_K'
            target = sample(target, f'wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, {b});', 'PIPE_MTE3',
                            0, guard, ordinal + ' == trace_target')
        elif mode == 'inputs':
            target = sample(target, f'wait<PIPE_V, PIPE_MTE3>(kNZFull, {z});', 'PIPE_MTE3', 1)
        elif mode == 'decode':
            ev = 'packed_full' if is_w2 else 'kFP4Full'
            target = sample(target, f'wait<PIPE_MTE2, PIPE_V>({ev}, {p});', 'PIPE_V', 1)
        end = f'notify<PIPE_MTE3, PIPE_V>(kNZEmpty, {z});'
        target = change(target, end, end + '''
                last_write = probe_time();
                if (trace_n == 0) first_write = last_write;
                ++trace_n;''')
        src = (target + split + right) if is_w2 else (left + split + target)
        return (src[:src.rindex('}')] + stamps(17, 'trace_begin first_write last_write trace_n') +
                '\n' + stamps(22, 'trace_idx trace_wait trace_base') + '\n' + src[src.rindex('}'):])
    w2, w4 = producer(w2, True), producer(w4, False)
    pos = aic.index('{') + 1
    aic = aic[:pos] + common + '''
    const auto aic_start = probe_time();
    uint64_t meta = 0, disp = 0, lin = 0, comb = 0, clean = 0, inter = 0;
    uint32_t fc1 = 0, fc2 = 0;
    uint64_t first = 0, last = 0, second = 0;
''' + aic[pos:]
    for tag, name in [('wait_intra_block<PIPE_S, 0>(kMetadataFull);', 'meta'),
                      ('asc_sync_block_wait(PIPE_S, kCleanupReadyID);','clean'),
                      ('asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);','inter')]:
        aic = wrap_wait(aic, tag, name)
    positions = aic.split('comm::wait_for_block<kWorkspace, kProgressShards>')
    assert len(positions) == 3
    for part, name in zip(positions[1:], ('(is_linear1 ? disp : lin)', 'comb')):
        tag = 'comm::wait_for_block<kWorkspace, kProgressShards>' + part.split(';')[0] + ';'
        aic = wrap_wait(aic, tag, name)
    first_tag = '// Select input data and scales'
    aic = change(aic, first_tag, '''if (!is_shared) {
            if (!first) first = probe_time();
            if (is_linear1) ++fc1;
            else { if (!fc2) second = probe_time(); ++fc2; }
        }
        ''' + first_tag)
    if mode in ('edges', 'fc2'):
        # In the original source this wait occurs again for overlap variants.
        pre, post = aic.split('// Rotate A and B', 1)
        token = 'wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1_stage_idx);'
        # The early and deferred B waits are mutually exclusive. Probe the
        # one actually taken, after loading A and its scales on overlap builds.
        args = ((1, '!is_shared && !is_linear1 && fc2 == 2', 'k_idx / BLOCK_K == trace_target')
                if mode == 'fc2' else (0,))
        pre = sample(pre, token, 'PIPE_MTE1', *args)
        post = sample(post, token, 'PIPE_MTE1', *args)
        aic = pre + '// Rotate A and B' + post
    elif mode == 'inputs':
        aic = sample(aic, 'wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, a_slot);', 'PIPE_MTE1', 0, '!is_shared')
    elif mode == 'decode':
        pre, post = aic.split('copy_l1_to_l0a(l0a_mad,',1)
        post = sample(post, 'wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);',
                      'PIPE_MTE1',0,'!is_shared && n_idx == 0 && k_mad_idx == 0')
        aic = pre + 'copy_l1_to_l0a(l0a_mad,' + post
    aic = change(aic, '// Release L1 after the last L0 load',
                 'if (!is_shared) ++trace_n;\n                // Release L1 after the last L0 load')
    aic = change(aic, 'asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);',
                 'if (!is_shared) last = probe_time();\n        asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);')
    start = aic.rindex('}')
    aic = aic[:start] + stamps(0, '''aic_start probe_time() meta disp lin comb fc1 fc2
        trace_idx trace_wait trace_base clean inter first last second''') + '\n' + stamps(30, f'{MODES.index(mode)} 0x52454731') + '''
    asc_sync_data_barrier(DSB_DDR);
''' + aic[start:]
    rest = change(rest, '// Launch metadata before initializing',
                  'const auto vec_start = probe_time();\n    // Launch metadata before initializing')
    rest = change(rest, 'wait<PIPE_V, PIPE_S>(kMetadataDone);', '''wait<PIPE_V, PIPE_S>(kMetadataDone);
        const auto metadata_end = probe_time();''')
    rest = change(rest, 'asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);\n        }\n        combine_reduce',
                  '''asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
        }
        probe_store<kWorkspace>(buffer, core_idx, 28, probe_time());
        probe_store<kWorkspace>(buffer, core_idx, 29, metadata_end);
        combine_reduce''')
    rest = change(rest, '// Final reduction aliases this UB.',
                  'if constexpr (!kAiv0) probe_store<kWorkspace>(buffer, core_idx, 26, probe_time());\n    // Final reduction aliases this UB.')
    rest = change(rest, 'wait<PIPE_MTE3, PIPE_S>(kCommDone);\n}', '''wait<PIPE_MTE3, PIPE_S>(kCommDone);
    probe_store<kWorkspace>(buffer, core_idx, subblock_idx ? 27 : 21, probe_time());
    probe_store<kWorkspace>(buffer, core_idx, subblock_idx ? 25 : 16, vec_start);
    asc_sync_data_barrier(DSB_DDR);
}''')
    return (head + 'inline void aiv0_w2_decode_pipeline' + w2 + 'inline void aiv0_weight_pipeline' + w4 +
            'inline void aic_gemm_pipeline' + aic + '// In split mode AIV0 pulls tokens' + rest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--mode',choices=MODES,default='window')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = args.folder.resolve()
    if target.exists() or root in target.parents:
        parser.error('Choose a new directory outside the component')
    inc = Path('deepgemm/deep_gemm/include/deep_gemm')
    kernel, layout = inc/'mega_moe.hpp', inc/'layout/mega_moe.hpp'
    device = instrument((root/kernel).read_text(), args.mode)
    workspace = change((root/layout).read_text(), 'uint64_t next_offset = 0;', '''uint64_t next_offset = 0;
    Buffer<uint64_t> debug_cycles{next_offset, kNumAICores * 32};''')
    target.mkdir(parents=True)
    for name in ('tests','deepgemm'):
        shutil.copytree(root/name, target/name, ignore=shutil.ignore_patterns('*.so','*.pyc','__pycache__','build','.run'))
    shutil.copy2(root/'run.sh',target/'run.sh')
    (target/kernel).write_text(device)
    (target/layout).write_text(workspace)
    (target/'regular_trace.json').write_text(json.dumps(dict(slots=SLOTS,mode=args.mode),indent=2))


if __name__ == '__main__':
    main()
