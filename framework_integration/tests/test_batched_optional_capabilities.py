"""Optional markers preserve old ABI2 libraries and identify candidate traces."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
PROGRAM=r'''
#include "batched_optional_capabilities.h"
#include <cstring>
#ifdef MARKER_VALUE
extern "C" uint32_t QsfaBatchedKvSplitReduceHead4Enabled(){return MARKER_VALUE;}
extern "C" uint32_t QsfaBatchedKvSplitTagPrefetchEnabled(){return MARKER_VALUE;}
#endif
int main() {
#if defined(MARKER_VALUE) && MARKER_VALUE == 1
 constexpr bool expected=true;
#else
 constexpr bool expected=false;
#endif
 using namespace recent128_single_pass;
 if(BatchedReduceHead4Enabled()!=expected || BatchedTagPrefetchEnabled()!=expected) return 1;
 const char* entry=BatchedReductionEntry(BatchedReduceHead4Enabled());
 if(std::strcmp(entry,expected?"qsfa_kv_split_reduce_head4_fp32_states":"qsfa_kv_split_reduce_fp32_states")) return 2;
 return 0;
}
'''

class BatchedOptionalCapabilitiesTests(unittest.TestCase):
    def test_old_marker_absent_and_disabled_enabled_libraries(self):
        compiler=shutil.which("c++")
        if compiler is None:self.skipTest("Host C++ compiler unavailable")
        with tempfile.TemporaryDirectory(prefix="qsfa-weak-markers-") as directory:
            for marker in (None,0,1):
                with self.subTest(marker=marker):
                    binary=str(Path(directory)/("marker-"+str(marker)))
                    args=[compiler,"-std=c++17","-I",str(ROOT/"experimental/single_pass"),"-x","c++","-","-o",binary]
                    object_only = marker is None and sys.platform == "darwin"
                    if object_only:args.append("-c")
                    if marker is not None:args.append("-DMARKER_VALUE="+str(marker))
                    build=subprocess.run(args,input=PROGRAM,text=True,capture_output=True)
                    self.assertEqual(build.returncode,0,build.stderr)
                    if object_only:
                        # Mach-O cannot link a wholly absent dylib provider as
                        # an executable here. Check actual weak object imports;
                        # the matched Linux ELF load remains a device-host gate.
                        symbols=subprocess.run(["nm","-m",binary],text=True,capture_output=True)
                        self.assertEqual(symbols.returncode,0,symbols.stderr)
                        for name in ("QsfaBatchedKvSplitReduceHead4Enabled","QsfaBatchedKvSplitTagPrefetchEnabled"):
                            line=next(item for item in symbols.stdout.splitlines() if name in item)
                            self.assertIn("weak external",line)
                        continue
                    run=subprocess.run([binary],text=True,capture_output=True)
                    self.assertEqual(run.returncode,0,run.stdout+run.stderr)

if __name__=="__main__":unittest.main()
