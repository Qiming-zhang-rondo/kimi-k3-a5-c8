"""Derive the private P-only NoPack S1 translation unit from fixed128."""
from pathlib import Path
import hashlib
import shutil

HERE = Path(__file__).resolve().parent
SYMBOL = 'qsfa_recent128_chunk_prefill_nopack'
LAUNCH = 'Hot128PrefillLaunchNoPack'
BASE_BRIDGE = '2457d8232b808002ddf95e92420ed6d131d865674f1b081208c85afb8d58b18b'


def sub(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unexpected source anchor: '+repr(old[:100]))
    return text.replace(old, new)


def kernel(s):
    # Only this TU is instantiated with one query per S1 task and mask mode 0.
    s = sub(s, '    __gm__ int32_t *actualSeqKvlenAddr = nullptr;', '''
    __gm__ int32_t *prefillIds = nullptr;
    __gm__ uint8_t *prefillValid = nullptr;
    uint32_t prefillRows = 0;
    __gm__ int32_t *actualSeqKvlenAddr = nullptr;''')
    anchor = '    vecBlock.InitGlobalBuffer(key, value, sparseIndices, blockTable);'
    s = sub(s, anchor, '    prefillIds = reinterpret_cast<__gm__ int32_t *>(sparseIndices);\n'+anchor)
    anchor = '        uint32_t pools, uint32_t queries)\n    {\n        if ASCEND_IS_AIV {'
    s = sub(s, anchor, '''        uint32_t pools, uint32_t queries)
    {
        prefillValid = queryValid;
        prefillRows = queries;
        if ASCEND_IS_AIV {''')
    anchor = '                    ComputeS2LoopInfo<TEMPLATE_INTF_ARGS>(runParam, this->constInfo);'
    return sub(s, anchor, anchor+'''
                // Both AIC and AIV use the same TND index. attentionOutOffset
                // is only initialized by AIV and must not determine task count.
                if (!s1NoNeedCalc && !s2NoNeedCalc) {
                    const uint64_t row = (qsfaBnIdx == 0 ? 0 :
                        actualSeqQlenAddr[qsfaBnIdx - 1]) + runParam.s1oIdx;
                    const uint32_t end = hot128_prefill::End(prefillIds,
                        prefillValid, prefillRows, row, runParam.s2LineEndIdx);
                    runParam.s2LineEndIdx = end;
                    runParam.kvLoopEndIdx = (end + 127u) >> 7;
                    runParam.s2LoopEndIdx = runParam.kvLoopEndIdx;
                    // A zeroed output was enqueued by RunChunk on this stream.
                    // The existing continue is before ANY queue/slot advance.
                    s2NoNeedCalc = (end == 0);
                }''')


def vector(s):
    # Vec0 PrepareRecentQuery already has the TND row. Do not re-read qcum
    # for each pair. The preceding Vec1 can simultaneously own another row.
    start = s.index('    int64_t topkBS1Idx', s.index('::GetRealCmpS2Idx('))
    stop = s.index('\n}',start)
    s = s[:start]+'''    const uint64_t col = runInfo.s2LoopCount * 128 + s2IdxInBase;
    const uint64_t i = recentServingRow * 2048 + col;
    token0Idx = SparseIndicesGm.GetValue(i);
    token1Idx = (s2IdxInBase + 1 < sparseS2End && s2IdxInBase + 1 < runInfo.s2RealSize)
        ? SparseIndicesGm.GetValue(i + 1) : -1;''' + s[stop:]
    start = s.index('    int64_t topkBS1Idx', s.index('::CalcSparseValidRows('))
    stop = s.index('\n}',start)
    s = s[:start]+'''    const uint64_t row = runInfo.attentionOutOffset / (64 * 512);
    return hot128_prefill::Valid(SparseIndicesGm,
        row * 2048 + runInfo.s2LoopCount * 128, runInfo.s2RealSize);''' + s[stop:]
    s = sub(s, '''    int64_t keyOffset0 = GetkeyOffset(token0Idx, runInfo, constInfo);
    int64_t keyOffset1 = GetkeyOffset(token1Idx, runInfo, constInfo);''','''    int64_t keyOffset0, keyOffset1;
    hot128_prefill::Pair(blockTableGm,
        static_cast<uint64_t>(runInfo.boIdx) * maxBlockNumPerBatch,
        token0Idx, token1Idx, keyOffset0, keyOffset1);''')
    # Turn the hot test into one unsigned distance compare (no signed
    # subtraction overflow for -1 and future IDs, query is nonnegative).
    for i in '01':
        s=sub(s, f'token{i}Idx >= recentQueryFirst && token{i}Idx <= recentQueryPosition;',
                 f'static_cast<uint64_t>(recentQueryPosition) - static_cast<uint64_t>(token{i}Idx) < 128u && token{i}Idx >= 0;')
    return s


def bridge(s):
    # A new symbol prevents an old library from silently satisfying the
    # stronger output/invalid-query contract, including under JIT caching.
    if s.count('Hot128ChunkLaunchNoPack(') != 2:
        raise ValueError('Unknown host ABI')
    begin = s.index('extern "C" int32_t Hot128ChunkLaunchNoPack(')
    end = s.index(';',begin)+1
    s = s[:end]+'\n'+s[begin:end].replace('Hot128ChunkLaunchNoPack',LAUNCH)+s[end:]
    s = sub(s, ' : Hot128ChunkLaunchNoPack(stream.stream()',
            ' : (prefillFast_ ? Hot128PrefillLaunchNoPack : Hot128ChunkLaunchNoPack)(stream.stream()')
    s = sub(s,'    bool head4_=false,prefetch_=false;',
              '    bool head4_=false,prefetch_=false,prefillFast_=false;')
    anchor = '        Check(reference,device_,{queries_,64,576},at::kBFloat16,"metadata template");'
    s = sub(s,anchor,'''        if (reference.dim()==1 && capacity==128 && queries_>8 &&
            headCount==64 && headBegin==0) {
            // This constructor only consumes device/options/size(0).
            // RunChunk independently checks all real data and storage spans.
            Check(reference,device_,{queries_},at::kBFloat16,"P metadata template");
            prefillFast_ = true;
        } else {
    ''' +anchor+'''
        }''')
    anchor = '        result["native_output_zero_init"]=splits_==1;'
    s = sub(s,anchor,anchor+'''
        result["prefill_valid_prefix_v1"]=prefillFast_;''')
    if 'if(splits_==1) output_.zero_();' not in s[s.index('at::Tensor RunChunk('):]:
        raise ValueError('S1 invalid rows require same-stream zero initialization')
    return s


def apply(src):
    op = src/'experimental/single_pass'
    a = op/'arch35'
    k = 'kv_quant_sparse_flash_attention_kernel_mla.h'
    v = 'kv_quant_sparse_flash_attention_service_vector_mla.h'
    # Separate headers keep packed S1, S2/S4 and the existing D loader intact.
    body = kernel((a/k).read_text())
    if body.count(v) != 1:
        raise ValueError('Cannot select private AIV service')
    (a/('p_'+k)).write_text(body.replace(v, 'p_'+v))
    (a/('p_'+v)).write_text(vector((a/v).read_text()))
    shutil.copyfile(HERE/'prefill_tiles.h',op/'prefill_tiles.h')
    entry = op/'chunk_batched_separate_query_serving_wrapper.asc'
    t = sub(entry.read_text(), '#include "arch35/'+k+'"',
        '#include "prefill_tiles.h"\n#include "arch35/p_'+k+'"')
    t = sub(t,'Hot128ChunkLaunchNoPack(',LAUNCH+'(')
    if t.count('qsfa_recent128_chunk_nopack') != 2:
        raise ValueError('P device entry mismatch')
    # Keep the exact old S1 function and queue library available for an
    # in-process comparison and fallback. Distinguish template symbols too.
    private = op/'chunk_prefill_fast.asc'
    t = t.replace('PChunkNoPack','PFastNoPack')
    private.write_text(t.replace('qsfa_recent128_chunk_nopack',SYMBOL))
    cmake = op/'CMakeLists.txt'
    cmake.write_text(cmake.read_text()+'\ntarget_sources(hot128_chunk PRIVATE chunk_prefill_fast.asc)\n')
    cpp = op/'chunk_batched_separate_query_bridge.cpp'
    if hashlib.sha256(cpp.read_bytes()).hexdigest() != BASE_BRIDGE:
        raise ValueError('Expected fixed128 NoPack bridge')
    cpp.write_text(bridge(cpp.read_text()))


if __name__=='__main__':
    import sys
    apply(Path(sys.argv[1]))
