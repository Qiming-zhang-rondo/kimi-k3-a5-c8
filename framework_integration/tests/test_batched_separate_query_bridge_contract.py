"""Compile the actual host span guard; no Torch/ASC/NPU dependencies."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SINGLE = Path(__file__).resolve().parents[2]/"experimental/single_pass"


class SeparateQueryBridgeContractTests(unittest.TestCase):
    def compile_run(self, source, missing=()):
        compiler = shutil.which("c++")
        self.assertIsNotNone(compiler)
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory)/"query-span"
            command=[compiler,"-std=c++17","-I",str(SINGLE),"-x","c++","-","-o",str(binary)]
            object_only=bool(missing) and sys.platform == "darwin"
            if object_only:command.append("-c")
            result = subprocess.run(command,input=source,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            if object_only:
                # Mach-O does not link an executable against a wholly absent
                # dylib provider. Verify real weak object imports here; the
                # matched Linux ELF bridge/library load is not claimed tested.
                symbols=subprocess.run(["nm","-m",str(binary)],text=True,capture_output=True)
                self.assertEqual(symbols.returncode,0,symbols.stderr)
                for name in missing:
                    line=next(item for item in symbols.stdout.splitlines() if name in item)
                    self.assertIn("weak external",line)
                return
            result = subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_va_reader_marker_missing_and_present(self):
        self.compile_run(r'''
#include "batched_separate_query_optional_capabilities.h"
#include <cassert>
#include <cstring>
int main() {
 assert(recent128_single_pass::VaBReaderVersion()==0);
 assert(!strcmp(recent128_single_pass::SeparateQuerySplitEntry(),
     "qsfa_recent128_batched_kv_split_attention_nopack"));
}
''', missing=("QsfaVaBReaderVersion",))
        self.compile_run(r'''
#include "batched_separate_query_optional_capabilities.h"
#include <cassert>
#include <cstring>
extern "C" uint32_t QsfaVaBReaderVersion(){return 1;}
int main() {
 assert(recent128_single_pass::VaBReaderVersion()==1);
 assert(!strcmp(recent128_single_pass::SeparateQuerySplitEntry(),
     "qsfa_recent128_batched_kv_split_attention_nopack_b_reader"));
}
''')

    def test_dense_padded_transposed_spans_and_conservative_overlap(self):
        self.compile_run(r'''
#include "batched_separate_query_host_span.h"
#include "batched_separate_query_api.h"
#include <cassert>
#include <cstddef>
using namespace recent128_single_pass;
int main(){
 static_assert(sizeof(BatchedSeparateQueryBuffers)==208);
 static_assert(offsetof(BatchedSeparateQueryBuffers,queryRope)==160);
 static_assert(offsetof(BatchedSeparateQueryBuffers,queryTokenStride)==168);
 static_assert(offsetof(BatchedSeparateQueryBuffers,headBegin)==200);
 static_assert(offsetof(BatchedSeparateQueryBuffers,headCount)==204);
 auto q=MakeNoPackQuerySpan(4,128,512,128*512,512,1,0x1000);
 assert(q.bytes==4ULL*128*512*2 && q.headStride==512);
 auto r=MakeNoPackQuerySpan(4,128,64,128*64,64,1,0x1000);
 assert(r.bytes==4ULL*128*64*2);
 auto padded=MakeNoPackQuerySpan(4,64,512,64*576,576,1,0x1000);
 assert(padded.bytes==(4ULL*64*576-64)*2);
 auto transposed=MakeNoPackQuerySpan(4,128,512,512,4*512,1,0x1000);
 assert(transposed.bytes==q.bytes);
 ValidateNoPackHeadGroup(0,64);ValidateNoPackHeadGroup(64,128);
 assert(NoPackRangesOverlap(0x1000,512,0x1100,512));
 assert(!NoPackRangesOverlap(0x1000,512,0x1200,512));
 assert(!NoPackRangesOverlap(0x1200,512,0x1000,512));
}
''')

    def test_misalignment_partial_groups_and_integer_pointer_overflow_are_rejected(self):
        self.compile_run(r'''
#include "batched_separate_query_host_span.h"
#include <cassert>
using namespace recent128_single_pass;
template<class F>void rejects(F f){bool bad=false;try{f();}catch(const std::invalid_argument&){bad=true;}assert(bad);}
int main(){
 rejects([]{ValidateNoPackHeadGroup(1,128);});
 rejects([]{ValidateNoPackHeadGroup(64,65);});
 rejects([]{ValidateNoPackHeadGroup(0,INT64_C(2147483648));});
 rejects([]{MakeNoPackQuerySpan(0,64,512,32768,512,1,0x1000);});
 rejects([]{MakeNoPackQuerySpan(4,64,512,32768,512,2,0x1000);});
 rejects([]{MakeNoPackQuerySpan(4,64,512,32768,496,1,0x1000);});
 rejects([]{MakeNoPackQuerySpan(4,64,512,32776,512,1,0x1000);});
 rejects([]{MakeNoPackQuerySpan(4,64,512,32768,512,1,0x1002);});
 rejects([]{MakeNoPackQuerySpan(4,64,512,32768,INT64_C(4294967296),1,0x1000);});
 rejects([]{MakeNoPackQuerySpan(8,64,512,INT64_MAX-15,512,1,0x1000);});
 rejects([]{MakeNoPackQuerySpan(1,64,64,4096,64,1,UINTPTR_MAX-31);});
 rejects([]{NoPackCheckedMul(UINT64_MAX,2);});
 rejects([]{NoPackCheckedAdd(UINT64_MAX,1);});
 rejects([]{NoPackRangesOverlap(UINTPTR_MAX-31,64,0x1000,32);});
}
''')

    def test_missing_additive_s1_exports_keep_old_abi3_libraries_loadable(self):
        self.compile_run(r'''
#include "batched_separate_query_optional_capabilities.h"
#include <cassert>
int main(){
 assert(!recent128_single_pass::SeparateQueryLargeTAvailable());
 assert(!recent128_single_pass::SeparateQueryServingTagPrefetchEnabled());
 assert(recent128_single_pass::SeparateQueryServingMaxAic()==16);
}
''',missing=("QsfaBatchedKvSplitNoPackLargeTEnabled","QsfaBatchedServingNoPackTilingBytes",
             "QsfaBatchedServingNoPackTagPrefetchEnabled","QsfaBatchedServingLaunchNoPack",
             "QsfaBatchedServingNoPackMaxAic"))

    def test_plain_base_format_policy_admits_nchw_without_admitting_private_layouts(self):
        self.compile_run(r'''
#include "batched_separate_query_host_span.h"
#include <cassert>
using namespace recent128_single_pass;
int main(){
 // Official TorchNPU public format values: ND2/NCHW0/NZ29.
 constexpr int64_t nd=2,nchw=0;
 assert(NoPackIsPlainQueryFormat(nd,nd,nchw));
 assert(NoPackIsPlainQueryFormat(nchw,nd,nchw));
 const int64_t formats[]={-1,1,3,4,12,29,50,51,100};
 for(int64_t format:formats)
  assert(!NoPackIsPlainQueryFormat(format,nd,nchw));
 // Admitting a plain base tag does not relax direct stride/alignment guards.
 bool rejected=false;
 try{MakeNoPackQuerySpan(4,64,512,32768,512,2,0x1000);}
 catch(const std::invalid_argument&){rejected=true;}
 assert(rejected);
 auto q=MakeNoPackQuerySpan(4,64,512,64*576,576,1,0x1000);
 assert(q.bytes==(4ULL*64*576-64)*2);
}
''')

    def test_partial_additive_s1_exports_do_not_claim_launch_capability(self):
        self.compile_run(r'''
#include "batched_separate_query_optional_capabilities.h"
#include <cassert>
extern "C" uint32_t QsfaBatchedKvSplitNoPackLargeTEnabled(){return 1;}
extern "C" uint32_t QsfaBatchedServingNoPackTilingBytes(){return 72;}
extern "C" uint32_t QsfaBatchedServingNoPackTagPrefetchEnabled(){return 1;}
int main(){
 assert(!recent128_single_pass::SeparateQueryLargeTAvailable());
 assert(recent128_single_pass::SeparateQueryServingTagPrefetchEnabled());
 assert(recent128_single_pass::SeparateQueryServingMaxAic()==16);
}
''',missing=("QsfaBatchedServingLaunchNoPack","QsfaBatchedServingNoPackMaxAic"))

    def test_complete_s1_exports_native72_tiling_and_32_aic_are_additive(self):
        self.compile_run(r'''
#include "batched_separate_query_optional_capabilities.h"
#include <cassert>
uint32_t bytes=72,limit=32;int launches=0;
extern "C" uint32_t QsfaBatchedKvSplitNoPackLargeTEnabled(){return 1;}
extern "C" uint32_t QsfaBatchedServingNoPackTilingBytes(){return bytes;}
extern "C" uint32_t QsfaBatchedServingNoPackTagPrefetchEnabled(){return 1;}
extern "C" uint32_t QsfaBatchedServingNoPackMaxAic(){return limit;}
extern "C" int32_t QsfaBatchedServingLaunchNoPack(void*,const BatchedSeparateQueryBuffers*,
 uint32_t,uint32_t,uint32_t,uint32_t){++launches;return 0;}
int main(){
 using namespace recent128_single_pass;
 assert(SeparateQueryLargeTAvailable() && SeparateQueryServingMaxAic()==32);
 assert(launches==0); // Host capability inspection never launches attention.
 auto native=MakeBatchedServingNoPackTiling(1024,2,32768,256,32,.04f);
 static_assert(sizeof(native)==72);
 assert(native.baseParams.qSeqSize==1024 && native.singleCoreParams.usedCoreNum==32);
 assert(BatchedKvSplitCount(4)==4 && BatchedKvSplitCount(8)==2 && BatchedKvSplitCount(9)==1);
 bool oldRejected=false;
 try{MakeBatchedServingTiling(1024,2,32768,256,32,.04f);}
 catch(const std::invalid_argument&){oldRejected=true;}
 assert(oldRejected); // Existing native ABI1 remains at its original16 limit.
 BatchedSeparateQueryBuffers data{};
 data.serving.base.query=reinterpret_cast<uint8_t*>(0x1000);
 data.queryRope=reinterpret_cast<uint8_t*>(0x10000);
 data.queryTokenStride=128*512;data.queryHeadStride=512;
 data.ropeTokenStride=128*64;data.ropeHeadStride=64;
 data.headBegin=64;data.headCount=128;
 assert(!SeparateQuerySourceLayoutValid(data,1024)); // Old S4 default guard remains8.
 assert(SeparateQuerySourceLayoutValid(data,1024,INT32_MAX));
 bytes=112;assert(!SeparateQueryLargeTAvailable());
 limit=0;assert(SeparateQueryServingMaxAic()==16);
}
''')


if __name__ == "__main__":
    unittest.main()
