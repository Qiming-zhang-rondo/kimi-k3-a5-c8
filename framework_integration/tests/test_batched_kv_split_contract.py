"""Compile the actual host ABI/task mapper; no ASC/NPU execution claim."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SINGLE = ROOT / "experimental" / "single_pass"


PROGRAM = r'''
#include "batched_kv_split_api.h"
#include "batched_kv_split_task_map.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
using namespace recent128_single_pass;
int geometry() {
    if(sizeof(BatchedServingBuffers)!=160 || sizeof(Tiling)!=72 || sizeof(SplitTiling)!=112) return 1;
    for(uint32_t t=1;t<=16;++t) {
        const uint32_t splits=BatchedKvSplitCount(t);
        if(splits!=(t<=4?4:t<=8?2:1)) return 2;
        if(splits>1) {
            auto tiling=MakeBatchedKvSplitTiling(t,4,4096,16,splits,.04f);
            if(tiling.baseParams.batchSize!=4 || tiling.baseParams.qSeqSize!=t ||
               tiling.baseParams.maxBlockNumPerBatch!=16 || tiling.baseParams.nNumOfQInOneGroup!=64 ||
               tiling.baseParams.sparseBlockCount!=2048 || tiling.baseParams.returnSoftmaxLse!=0 ||
               tiling.singleCoreParams.usedCoreNum!=t*splits || t*splits>16) return 3;
            const auto &p=tiling.splitParams;
            const uint64_t tasks=t*splits;
            if(p.abiVersion!=2 || p.splitCount!=splits || p.partialOutputOffsetBytes!=0 ||
               p.partialMaximumOffsetBytes!=tasks*64*512*4 ||
               p.partialSumOffsetBytes!=tasks*64*512*4+tasks*64*4 ||
               p.workspaceBytes!=tasks*64*512*4+tasks*64*4*2 || p.workspaceBytes%32) return 4;
        } else {
            auto original=MakeBatchedServingTiling(t,4,4096,16,t<16?t:16,.04f);
            if(original.baseParams.batchSize!=4 || original.singleCoreParams.usedCoreNum!=(t<16?t:16)) return 5;
        }
    }
    std::cout<<"ABI2/160B/112B;S4:T1-4;S2:T5-8;S1:T9+\n";
    return 0;
}
int mapping() {
    const int32_t cumulative[]={0,2,2,4};
    const int32_t owners[]={1,1,3,3};
    const uint32_t locals[]={0,1,0,1};
    for(uint32_t global=0;global<4;++global) {
        for(uint32_t split=0;split<4;++split) {
            const uint32_t task=global*4+split;
            auto mapped=MapBatchedKvSplitQuery(cumulative,4,4,task/4);
            if(!mapped.valid || mapped.batch!=owners[global] || mapped.localQuery!=locals[global]) return 10;
        }
    }
    const int32_t uneven[]={1,1,3,3};
    if(!MapBatchedKvSplitQuery(uneven,4,4,0).valid ||
       MapBatchedKvSplitQuery(uneven,4,4,0).batch!=0 ||
       MapBatchedKvSplitQuery(uneven,4,4,1).batch!=2 ||
       MapBatchedKvSplitQuery(uneven,4,4,2).localQuery!=1 ||
       MapBatchedKvSplitQuery(uneven,4,4,3).valid) return 11;
    const int32_t empty[]={0,0,0};
    if(MapBatchedKvSplitQuery(empty,3,1,0).valid) return 12;
    const int32_t decreasing[]={2,1},overrun[]={5},negative[]={-1,1};
    for(uint32_t row=0;row<2;++row) {
        if(MapBatchedKvSplitQuery(decreasing,2,2,row).valid ||
           MapBatchedKvSplitQuery(overrun,1,2,row).valid ||
           MapBatchedKvSplitQuery(negative,2,2,row).valid) return 13;
    }
    if(MapBatchedKvSplitQuery(nullptr,1,1,0).valid ||
       MapBatchedKvSplitQuery(cumulative,0,4,0).valid ||
       MapBatchedKvSplitQuery(cumulative,4,4,4).valid) return 14;
    std::cout<<"global-TND-row/local-query/zero-length/padding/malformed checked\n";
    return 0;
}
int invalid() {
    unsigned rejected=0;
    auto check=[&](auto callable) {try{callable();}catch(const std::invalid_argument&){++rejected;}};
    check([]{BatchedKvSplitCount(0);});
    check([]{MakeBatchedKvSplitTiling(5,2,4096,16,4,.04f);});
    check([]{MakeBatchedKvSplitTiling(9,2,4096,16,2,.04f);});
    check([]{MakeBatchedKvSplitTiling(1,0,4096,16,4,.04f);});
    check([]{MakeBatchedKvSplitTiling(1,2,4096,0,4,.04f);});
    check([]{MakeBatchedKvSplitTiling(1,2,4096,33,4,.04f);});
    check([]{MakeBatchedKvSplitTiling(1,2,4096,16,1,.04f);});
    check([]{MakeBatchedKvSplitTiling(1,2,1024,8,4,.04f);});
    check([]{MakeBatchedKvSplitTiling(1,2,4096,16,4,0.f);});
    if(rejected!=9) return 20;
    std::cout<<"9 invalid geometries rejected\n";
    return 0;
}
int prefixes() {
    const uint32_t lengths[]={0,257,1025,2048};
    std::vector<int32_t> ids(4*2048,-1);
    for(uint32_t row=0;row<4;++row)
        for(uint32_t column=0;column<lengths[row];++column)
            ids[row*2048+column]=row*4096+column;
    const auto original=ids;
    for(uint32_t splits:{2U,4U}) {
        for(uint32_t row=0;row<4;++row) {
            for(uint32_t split=0;split<splits;++split) {
                const uint32_t begin=split*(2048/splits);
                const bool active=BatchedKvSplitHasSelectedPrefix(ids.data(),4,row,begin);
                if(active!=(lengths[row]>begin)) return 30;
            }
        }
    }
    if(ids!=original || BatchedKvSplitHasSelectedPrefix(nullptr,4,0,0) ||
       BatchedKvSplitHasSelectedPrefix(ids.data(),4,4,0) ||
       BatchedKvSplitHasSelectedPrefix(ids.data(),4,0,2048)) return 31;
    // Graph replay may change valid prefix lengths at the same pointer. The
    // exact helper must reread the real row's first selected column.
    ids[1*2048]=-1;
    if(BatchedKvSplitHasSelectedPrefix(ids.data(),4,1,0)) return 32;
    ids[1*2048]=17;
    if(!BatchedKvSplitHasSelectedPrefix(ids.data(),4,1,0)) return 33;
    std::cout<<"real-global-row prefix0/257/1025/2048 S2/S4 empty pieces checked\n";
    return 0;
}
int main(int argc,char **argv) {
    if(argc!=2) return 100;
    try {
        if(!std::strcmp(argv[1],"geometry"))return geometry();
        if(!std::strcmp(argv[1],"mapping"))return mapping();
        if(!std::strcmp(argv[1],"invalid"))return invalid();
        if(!std::strcmp(argv[1],"prefixes"))return prefixes();
    } catch(const std::exception &error) {
        std::cerr<<error.what()<<"\n";
        return 102;
    }
    return 101;
}
'''


class BatchedKvSplitContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++")
        if compiler is None:
            raise unittest.SkipTest("Host C++ compiler is unavailable")
        cls.directory = tempfile.TemporaryDirectory(prefix="qsfa-batched-split-contract-")
        cls.binary = Path(cls.directory.name) / "contract"
        result = subprocess.run([compiler, "-std=c++17", "-I", str(SINGLE), "-x", "c++", "-",
            "-o", str(cls.binary)], input=PROGRAM, text=True, capture_output=True)
        if result.returncode:
            cls.directory.cleanup()
            raise RuntimeError("Host contract failed to compile: " + result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_contract(self, mode, expected):
        result = subprocess.run([str(self.binary), mode], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(expected, result.stdout)

    def test_actual_header_keeps_old_layout_and_bounds_split_workspaces(self):
        self.run_contract("geometry", "ABI2/160B/112B")

    def test_actual_device_task_mapper_uses_global_tnd_rows_and_local_batch_queries(self):
        self.run_contract("mapping", "zero-length/padding/malformed checked")

    def test_invalid_geometry_is_rejected_without_launching_device_code(self):
        self.run_contract("invalid", "9 invalid geometries rejected")

    def test_real_global_topk_first_column_identifies_zero_mass_splits(self):
        self.run_contract("prefixes", "prefix0/257/1025/2048 S2/S4 empty pieces checked")


if __name__ == "__main__":
    unittest.main()
