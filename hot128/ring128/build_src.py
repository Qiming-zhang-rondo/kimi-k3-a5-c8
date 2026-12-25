"""Generate the isolated 128-row A5 extension for all P T buckets."""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from direct import build_src as large

SPLITS = ('batched_kv_split_wrapper.asc', 'batched_separate_query_wrapper.asc')
sub = large.sub

def split(s, separate):
    # Keep ABI2/3 tiling and the reducer. This entry has its own input contract.
    s = sub(s, '#include "arch35/kv_quant_sparse_flash_attention_kernel_mla.h"',
            '#include "chunk_reader.h"\n#include "arch35/kv_quant_sparse_flash_attention_kernel_mla.h"')
    s = s.replace("Recent128BatchedKvSplit", "Recent128FixedKvSplit").replace(
        "AntiquantBIMxfp4TileBatchedKvSplit", "AntiquantBIMxfp4TileFixedKvSplit").replace(
        "ImplBIMxfp4BatchedKvSplit", "ImplBIMxfp4FixedKvSplit").replace(
        "ImplBIMxfp4RoutedBatchedKvSplit","ImplBIMxfp4RoutedFixedKvSplit")
    s = s.replace("qsfa_recent128_batched_kv_split_attention","qsfa_recent128_chunk_split")
    s = sub(s,'    GM_ADDR query, GM_ADDR cold,',
        '    GM_ADDR x, GM_ADDR y, GM_ADDR route, uint32_t rows, uint32_t ls, uint32_t rs,\n    GM_ADDR query, GM_ADDR cold,')
    s = sub(s,'    op.Process();','    op.InitChunk(x,y,route,rows,ls,rs,pools);\n    op.Process();')
    first=s.index('extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t')
    if separate:
        first=s.rindex('#if QSFA_NOPACK_B_READER',0,first)
    s=s[:first]+s[s.index('extern "C" QSFA_SINGLE_PASS_EXPORT int32_t'):]
    s=sub(s,'QsfaBatchedKvSplitLaunch'+('NoPack' if separate else '')+'(',
          large.entry(separate)+'Split(')
    s=sub(s,'uint32_t pools,uint32_t queries,uint32_t splits)\n{',
          '''uint32_t pools,uint32_t queries,uint8_t *x,uint8_t *y,uint8_t *route,
    uint32_t rows,uint32_t ls,uint32_t rs,uint32_t splits)
{
    if (!x || !y || !route || capacity!=128 || !queries || pools>32 ||
        rows<queries || rows>32000 || ls<512 || rs<64 || ls>65536 || rs>65536) return -2;''')
    return sub(s, '<<<aic,nullptr,stream>>>(', '<<<aic,nullptr,stream>>>(x,y,route,rows,ls,rs,')


def bridge(s, separate):
    name=large.entry(separate)
    start=s.index('extern "C" int32_t '+name+'(')
    stop=s.index(';',start)+1
    proto=s[start:stop]
    s=sub(s,proto,proto+'\n'+proto.replace(name,name+'Split')[:-2]+',uint32_t);')
    s=sub(s,'queries_>8 && splits_==1 && capacity_==1152','queries_>0 && capacity_==128')
    s=sub(s,'a large-T serving plan','the 128-row direct P plan')
    s=sub(s,'pools_*1152+rows','pools_*1024+rows')
    s=s.replace('{pools_,288','{pools_,128')
    a='        const auto result='+name+'('
    pos=s.index(a)
    call=s[pos+len(a):s.index(');',pos)]
    s=sub(s,a,'        const auto result=splits_>1 ? '+name+'Split('+call+',splits_) : '+name+'(')
    return s


def materialize(base,out,deps):
    large.materialize(base,out,deps)
    op=Path('experimental/single_pass')
    source=base/op
    dst=out/op
    manifest=out/'inputs.json'
    pins=json.loads(manifest.read_text())
    for separate in (False,True):
        b=dst/('chunk_'+large.BRIDGES[separate])
        b.write_text(bridge(b.read_text(),separate))
        w=dst/('chunk_'+large.WRAPPERS[separate])
        w.write_text(sub(w.read_text(),'capacity!=1152 || pools>32 || queries<=8',
                               'capacity!=128 || pools>32 || !queries'))
        k=SPLITS[separate]
        pins[k]=large.digest(source/k)
        (dst/('chunk_'+k)).write_text(split((source/k).read_text(),separate))
    for k in ('chunk_reader.h','chunk_commit.asc','capture.h'):
        shutil.copyfile(HERE/k,dst/k)
    # Use a private name for both the AIV entry and its host wrapper. The
    # original reducer can remain loaded alongside the new P library.
    for k in ('kv_split_reduce_head4.asc','kv_split_reduce.asc'):
        pins[k]=large.digest(source/k)
        shutil.copyfile(source/k,dst/k)
    cm=dst/'CMakeLists.txt'
    cm.write_text(cm.read_text()+'''
target_sources(hot128_chunk PRIVATE chunk_batched_kv_split_wrapper.asc
    chunk_batched_separate_query_wrapper.asc kv_split_reduce.asc kv_split_reduce_head4.asc)
target_compile_definitions(hot128_chunk PRIVATE QSFA_BATCHED_REDUCE_HEAD4=1
    QsfaSinglePassLaunchKvSplitReduceHead4=Hot128FixedHead4
    QsfaSinglePassLaunchKvSplitReduce=Hot128FixedReduce
    qsfa_kv_split_reduce_head4_fp32_states=hot128_fixed_reduce4
    qsfa_kv_split_reduce_fp32_states=hot128_fixed_reduce)
''')
    q=out/'queue.cpp'
    original=q.read_text().replace('Hot128ChunkCommit','Hot128FixedCommit')
    ext=original[original.index('extern "C"'):].replace('Hot128FixedCommit','Hot128FixedCapture')
    ext=sub(ext,'uint8_t*,7','uint8_t*,12')
    ext=sub(ext,'uint32_t);','uint32_t,uint32_t,uint32_t);')
    ext=sub(ext,'uint32_t active)','uint32_t jobs,uint32_t slots,uint32_t width)')
    ext=sub(ext,'rs,active);','rs,jobs,slots,width);')
    q.write_text(original+ext)
    launcher=out/'queue.sh'
    launcher.write_text(launcher.read_text().replace('Hot128ChunkCommit','Hot128FixedCommit'))
    manifest.write_text(json.dumps(pins,sort_keys=True,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('base','out','deps'):
        ap.add_argument(k,type=Path)
    a=ap.parse_args()
    materialize(a.base,a.out,a.deps)
