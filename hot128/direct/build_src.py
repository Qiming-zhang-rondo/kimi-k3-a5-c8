"""Generate an isolated P extension against the reviewed VA reader sources.
Existing launch ABIs, kernels, base JIT inputs and D package are read-only.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
KEY = 'kv_quant_sparse_flash_attention_'
BRIDGES = ('batched_kv_split_bridge.cpp', 'batched_separate_query_bridge.cpp')
WRAPPERS = ('batched_serving_wrapper.asc', 'batched_separate_query_serving_wrapper.asc')
BASE = '8f797f815b3ab6b248670dfe12c8ab59c97e432964a26ab6da56f741ed931a22'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sub(s, a, b):
    if s.count(a) != 1:
        raise ValueError(f'Expected a single reviewed source anchor, got {s.count(a)} for {a!r}')
    return s.replace(a, b)


def vector(source):
    # Only the two large-T translation units include this private header.
    # Preserve the cold DMA, pair reordering, NZ fill, MM1, softmax and MM2.
    a = '    __aicore__ inline void InitServingBatch(__gm__ uint8_t *requestBanks,'
    source = sub(source, a, '''    hot128_chunk::Reader<Q_T> chunkReader;
    __aicore__ inline void InitChunk(GM_ADDR x, GM_ADDR y, GM_ADDR route,
        uint32_t rows, uint32_t ls, uint32_t rs, uint32_t pools) {
        chunkReader.Init(tPipe, x, y, route, rows, ls, rs, pools);
    }
''' + a)
    a = '    __aicore__ inline void InitServingBatch(__gm__ uint8_t *, __gm__ uint8_t *,'
    source = sub(source, a, '''    __aicore__ inline void InitChunk(GM_ADDR, GM_ADDR, GM_ADDR,
        uint32_t, uint32_t, uint32_t, uint32_t) {}
''' + a)
    a = '    if (recentServingRow != globalRow) {\n        recentServingRow = globalRow;'
    source = sub(source, a, a+'\n        chunkReader.Reset();')
    start = source.index('    const int64_t slot = recentServingBank * recentRingCapacity + token')
    stop = source.index('#else\n    const int64_t slot = token % recentRingCapacity;', start)
    source = source[:start] + '''    const int64_t slot = chunkReader.Resolve(token, recentQueryPosition, recentServingBank,
        recentServingEpoch, recentTagsGm, recentEpochTagsGm, recentMetaSMte2, recentMetaMte2S);
    if (slot < 0) MarkServingFault();
    return slot;
''' + source[stop:]
    start = source.index('    DataCopyExtParams p;', source.index('::ReadRecentHotRows('))
    stop = source.index('\n}', start)
    return source[:start] + '''    static_assert(QSFA_RECENT_LOAD_ROWS == 32 && QSFA_RECENT_LOAD_NZ_ROWS == 33);
    for (int64_t row=0;row<rows;++row) {
        if (recentHotMask & (uint32_t(1)<<row))
            chunkReader.Load(kvNz, recentTileSlots[row], row,
                recentLatentGm, recentRopeGm, QSFA_RECENT_LOAD_NZ_ROWS);
    }''' + source[stop:]


def kernel(source):
    a = '    __aicore__ inline void InitServingBatch(__gm__ uint8_t *requestBanks,'
    return sub(source, a, '''    __aicore__ inline void InitChunk(GM_ADDR x, GM_ADDR y, GM_ADDR route,
        uint32_t rows, uint32_t ls, uint32_t rs, uint32_t pools) {
        if ASCEND_IS_AIV {
            vecBlock.InitChunk(x, y, route, rows, ls, rs, pools);
        }
    }
''' + a)


def entry(nopack):
    return 'Hot128ChunkLaunch' + ('NoPack' if nopack else 'Packed')


def wrapper(s, nopack):
    # Give the extra functions and template instantiations distinct symbols.
    s = s.replace('Recent128Serving', 'Recent128PChunk').replace(
        'AntiquantBIMxfp4TileServing', 'AntiquantBIMxfp4TilePChunk').replace(
        'ImplBIMxfp4Serving', 'ImplBIMxfp4PChunk').replace(
        'ImplBIMxfp4RoutedServing', 'ImplBIMxfp4RoutedPChunk')
    s = s.replace('qsfa_recent128_batched_serving', 'qsfa_recent128_chunk')
    s = sub(s, '#include "arch35/kv_quant_sparse_flash_attention_kernel_mla.h"',
            '#include "chunk_reader.h"\n#include "arch35/kv_quant_sparse_flash_attention_kernel_mla.h"')
    s = sub(s, '    GM_ADDR query,GM_ADDR cold,',
            '    GM_ADDR x,GM_ADDR y,GM_ADDR route,uint32_t rows,uint32_t ls,uint32_t rs,\n    GM_ADDR query,GM_ADDR cold,')
    s = sub(s, '    op.Process();', '    op.InitChunk(x,y,route,rows,ls,rs,pools);\n    op.Process();')
    start = s.index('extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t')
    stop = s.index('extern "C" QSFA_SINGLE_PASS_EXPORT int32_t')
    s = s[:start] + s[stop:]
    name = 'QsfaBatchedServingLaunch' + ('NoPack' if nopack else '')
    s = sub(s, name+'(', entry(nopack)+'(')
    s = sub(s, '    uint32_t pools,uint32_t queries)\n{', '''    uint32_t pools,uint32_t queries,uint8_t *x,uint8_t *y,uint8_t *route,
    uint32_t rows,uint32_t ls,uint32_t rs)
{
    if (!x || !y || !route || capacity!=1152 || pools>32 || queries<=8 ||
        rows<queries || rows>32000 || ls<512 || rs<64 || ls>65536 || rs>65536) return -2;''')
    return sub(s, '<<<aic,nullptr,stream>>>(', '<<<aic,nullptr,stream>>>(x,y,route,rows,ls,rs,')


def bridge(s, nopack):
    # Derive a sibling method from the matched bridge. Retain all original
    # device, span, format, overlap, stream and output initialization guards.
    name = 'RunDirect' if nopack else 'Run'
    buf = 'BatchedSeparateQueryBuffers' if nopack else 'BatchedServingBuffers'
    marker = 'namespace {'
    s = sub(s, marker, '''
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <acl/acl_base.h>
extern "C" int32_t '''+entry(nopack)+'''(void *, const '''+buf+''' *, uint32_t,
    uint32_t,uint32_t,uint32_t,uint8_t*,uint8_t*,uint8_t*,uint32_t,uint32_t,uint32_t);
''' + marker)
    start = s.index('    at::Tensor '+name+'(')
    stop = s.index('    pybind11::dict PlanConfiguration()',start)
    run = s[start:stop].replace('at::Tensor '+name+'(', 'at::Tensor RunChunk(')
    run = sub(run, 'const at::Tensor &valid)\n    {', '''const at::Tensor &valid, const at::Tensor &x, const at::Tensor &y, const at::Tensor &route)
    {
        TORCH_CHECK(queries_>8 && splits_==1 && capacity_==1152 && pools_<=32,
                    "Direct P reader requires a large-T serving plan");
        TORCH_CHECK(x.dim()==2 && x.size(0)>=queries_ && x.size(0)<=32000,"bad global row count");
        const int64_t rows=x.size(0);
        Check(route,device_,{3,pools_*1152+rows},at::kLong,"chunk map");
        auto checkRows = [&](const at::Tensor &v,int64_t width) {
            TORCH_CHECK(v.device()==device_ && v.scalar_type()==at::kBFloat16 && !v.requires_grad() &&
                v.dim()==2 && v.size(0)==rows && v.size(1)==width && v.stride(1)==1 &&
                v.stride(0)>=width && v.stride(0)<=65536, "invalid BF16 chunk view");
            const auto fmt=at_npu::native::get_npu_format(v);
            TORCH_CHECK(fmt==ACL_FORMAT_ND || fmt==ACL_FORMAT_NCHW, "private BF16 storage layout");
            const auto span=(rows-1)*v.stride(0)+width;
            TORCH_CHECK(v.storage_offset()>=0 && uint64_t(v.storage_offset()+span)*2<=v.storage().nbytes(),
                        "BF16 chunk row span exceeds storage");
        };
        checkRows(x,512); checkRows(y,64);''')
    if run.count('{pools_,capacity_') != 4:
        raise ValueError('unknown history tensor layout')
    run = run.replace('{pools_,capacity_', '{pools_,288')
    a = '        c10_npu::NPUGuard guard(device_);'
    run = sub(run, a, '''        for(const auto &v:{x,y,route}) {
            const auto begin=reinterpret_cast<uintptr_t>(v.data_ptr());
            const auto end=begin+((v.size(0)-1)*v.stride(0)+v.size(1))*v.element_size();
            for (const auto &w:{output_,faults_,workspace_,tiling_}) {
                const auto p=reinterpret_cast<uintptr_t>(w.data_ptr());
                TORCH_CHECK(end<=p || p+w.numel()*w.element_size()<=begin,"chunk input/output overlap");
            }
        }
''' + a)
    i = run.index('        const auto result=splits_>1')
    j = run.index('        TORCH_CHECK(result==0',i)
    run = run[:i] + '''        for(const auto &v:{x,y,route})
            c10_npu::NPUCachingAllocator::recordStream(v.storage().data_ptr(),stream);
        const auto result='''+entry(nopack)+'''(stream.stream(),&buffers,aic_,capacity_,pools_,queries_,
            Ptr(x),Ptr(y),Ptr(route),rows,x.stride(0),y.stride(0));
''' + run[j:]
    s = s[:stop]+run+s[stop:]
    return sub(s, '.def("output",&Prepared::Output)', '.def("run_chunk",&Prepared::RunChunk).def("output",&Prepared::Output)')


def materialize(base, out, deps):
    source = base/'experimental/single_pass'
    dst = out/'experimental/single_pass'
    dst.mkdir(parents=True, exist_ok=False)
    for d in ('native_c4_source', 'deps/ascendc_common'):
        shutil.copytree(deps/d, out/d)
    original = {}
    for p in sorted(source.rglob('*.h')):
        f = p.relative_to(source)
        target = dst/f
        target.parent.mkdir(parents=True, exist_ok=True)
        original[str(f)] = digest(p)
        if f.name == KEY+'service_vector_mla.h':
            target.write_text(vector(p.read_text()))
        elif f.name == KEY+'kernel_mla.h':
            target.write_text(kernel(p.read_text()))
        else:
            shutil.copyfile(p,target)
    for i in range(2):
        for filename,fn in ((BRIDGES[i],bridge),(WRAPPERS[i],wrapper)):
            p=source/filename
            original[filename]=digest(p)
            (dst/('chunk_'+filename)).write_text(fn(p.read_text(),bool(i)))
    cmake=(source/'CMakeLists.txt').read_text()
    cmake = (cmake[:cmake.index('add_library(qsfa_recent128_direct SHARED')] +
        'add_library(hot128_chunk SHARED chunk_commit.asc '+' '.join('chunk_'+w for w in WRAPPERS)+')\n' +
        cmake[cmake.index('set_target_properties(qsfa_recent128_direct'):cmake.index('message(STATUS "QSFA capabilities')])
    (dst/'CMakeLists.txt').write_text(cmake.replace('qsfa_recent128_direct','hot128_chunk'))
    queue=HERE.parent/'asc'
    (out/'queue.cpp').write_text((queue/'queue.cpp').read_text().replace('Hot128SharedPV2','Hot128ChunkCommit')
                                .replace('Hot128SharedPrefill','Hot128ChunkCommit').replace('uint8_t*,11','uint8_t*,7'))
    (out/'queue.sh').write_text((queue/'queue.sh').read_text().replace('shared_p','hot128_chunk')
                               .replace('Hot128SharedPV2','Hot128ChunkCommit'))
    (out/'inputs.json').write_text(json.dumps(original,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('deps',type=Path)
    args=parser.parse_args()
    materialize(args.base,args.out,args.deps)
