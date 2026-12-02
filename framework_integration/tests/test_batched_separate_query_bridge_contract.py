"""Compile the actual host span guard; no Torch/ASC/NPU dependencies."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SINGLE = Path(__file__).resolve().parents[2]/"experimental/single_pass"


class SeparateQueryBridgeContractTests(unittest.TestCase):
    def compile_run(self, source):
        compiler = shutil.which("c++")
        self.assertIsNotNone(compiler)
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory)/"query-span"
            result = subprocess.run([compiler,"-std=c++17","-I",str(SINGLE),"-x","c++","-","-o",str(binary)],
                                    input=source,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result = subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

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


if __name__ == "__main__":
    unittest.main()
