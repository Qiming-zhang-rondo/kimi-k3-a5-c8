"""Compile the exact bounded wrap-layout helper; no NPU or DMA claim."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PROGRAM = r'''
#include "batched_tag_prefetch_layout.h"
#include <cstdint>
#include <iostream>
#include <limits>
using namespace recent128_single_pass;
int main() {
    if(kBatchedTagPrefetchWords!=132) return 1;
    if(MakeBatchedTagPrefetchLayout(-1,128).valid ||
       MakeBatchedTagPrefetchLayout(0,127).valid ||
       MakeBatchedTagPrefetchLayout(0,129).valid) return 2;
    uint64_t checked=0;
    for(int64_t capacity:{128,256,384,1152,8192}) {
      for(int64_t position=0;position<capacity*2+129;++position) {
        const auto p=MakeBatchedTagPrefetchLayout(position,capacity);
        if(!p.valid || p.firstSlot<0 || p.firstSlot%4 || p.firstWords%4 || p.secondWords%4 ||
           p.firstSlot+p.firstWords>capacity || p.secondWords>capacity ||
           p.firstWords+p.secondWords>kBatchedTagPrefetchWords) return 3;
        for(int64_t token=p.firstToken;token<=position;++token) {
          const auto index=token-p.firstToken+p.tokenOffset;
          if(index<0 || index>=p.firstWords+p.secondWords) return 4;
          const auto slot=index<p.firstWords?p.firstSlot+index:index-p.firstWords;
          if(slot!=token%capacity) return 5;
          ++checked;
        }
      }
    }
    const auto p=MakeBatchedTagPrefetchLayout(std::numeric_limits<int64_t>::max(),256);
    if(!p.valid || p.firstWords+p.secondWords>132) return 6;
    // Window/bank/epoch changes must be read anew. A cached position-tag hit
    // cannot make a stale epoch a valid hot slot.
    for(int64_t position:{127,128,255,256,383}) {
      const auto p=MakeBatchedTagPrefetchLayout(position,256);
      for(int64_t token=p.firstToken;token<=position;++token) {
        const auto index=token-p.firstToken+p.tokenOffset;
        const auto slot=index<p.firstWords?p.firstSlot+index:index-p.firstWords;
        if(slot!=token%256 || index>=132) return 7;
      }
    }
    std::cout<<"bounded aligned segments and "<<checked<<" token mappings checked\n";
    return 0;
}
'''

class BatchedTagPrefetchLayoutTests(unittest.TestCase):
    def test_actual_layout_bounds_alignment_and_every_token_across_ring_wrap(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("Host C++ compiler unavailable")
        with tempfile.TemporaryDirectory(prefix="qsfa-tag-prefetch-layout-") as directory:
            binary = str(Path(directory)/"layout")
            result = subprocess.run([compiler,"-std=c++17","-O2","-I",str(ROOT/"experimental/single_pass"),
                "-x","c++","-","-o",binary],input=PROGRAM,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result = subprocess.run([binary],text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn("token mappings checked",result.stdout)

if __name__ == "__main__":
    unittest.main()
