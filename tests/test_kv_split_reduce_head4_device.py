"""Execute the actual head4 VF in the existing checked 64-lane host model.

No claim about ASC lowering, DMA, UB resources, device ordering or performance.
"""
from pathlib import Path
import importlib.util
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("old_reduce_model", Path(__file__).with_name("test_kv_split_reduce_device.py"))
MODEL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODEL)

DRIVER = r'''
}
using namespace AscendC;
using namespace QsfaKvSplitReductionHead4;
template<unsigned S> void check(unsigned present,float offset,unsigned emptyMax) {
 std::vector<float> p(S*4*512,std::numeric_limits<float>::quiet_NaN());
 std::vector<float> stats(2*S*8,std::numeric_limits<float>::quiet_NaN());
 std::vector<float> out(4*512,std::numeric_limits<float>::quiet_NaN());
 std::vector<double> expected(4*512,0.0);
 for(unsigned h=0;h<4;++h) {
  unsigned active=(present+h)%(1U<<S);
  double maximum=-std::numeric_limits<double>::infinity(),denominator=0;
  for(unsigned s=0;s<S;++s) {
   if(active&(1U<<s)) {
    stats[s*8+h]=offset+float(s)*0.375f-float(h)*0.125f;
    stats[(S+s)*8+h]=float(1+s*5+h);
    maximum=std::max(maximum,double(stats[s*8+h]));
    for(unsigned d=0;d<512;++d) p[(s*4+h)*512+d]=float(s*3+h)*.25f-float(d%37)*.021f;
   } else {
    stats[(S+s)*8+h]=0.0f;
    stats[s*8+h]=emptyMax==0?0.0f:emptyMax==1?-std::numeric_limits<float>::max():
      emptyMax==2?-std::numeric_limits<float>::infinity():std::numeric_limits<float>::quiet_NaN();
   }
  }
  for(unsigned s=0;s<S;++s) if(active&(1U<<s)) {
   double weight=double(stats[(S+s)*8+h])*std::exp(double(stats[s*8+h])-maximum);
   denominator+=weight;
   for(unsigned d=0;d<512;++d) expected[h*512+d]+=weight*p[(s*4+h)*512+d];
  }
  if(denominator>0) for(unsigned d=0;d<512;++d) expected[h*512+d]/=denominator;
 }
 ReduceHead4Vf<S>(out.data(),p.data(),stats.data());
 for(unsigned i=0;i<out.size();++i)
  require(std::isfinite(out[i]) && std::abs(double(out[i])-expected[i])<2e-6,"head4 stable merge / empty poison mismatch");
}
int main() {
 try {
  for(float offset:{-1000.f,0.f,1000.f}) for(unsigned sentinel=0;sentinel<4;++sentinel) {
   for(unsigned mask=0;mask<4;++mask) check<2>(mask,offset,sentinel);
   for(unsigned mask=0;mask<16;++mask) check<4>(mask,offset,sentinel);
  }
  std::cout<<"actual head4 VF: S2/S4 all masks, independent heads, shifts, empty poison passed\n";
 } catch(const std::exception& error) {std::cerr<<error.what()<<"\n";return 1;}
}
'''

class Head4ActualVfTests(unittest.TestCase):
    def test_actual_vf_matches_stable_reference_with_every_empty_mask(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("Host C++ compiler unavailable")
        stub = MODEL.STUB.replace("enum class LoadDist { DIST_NORM };", "enum class LoadDist { DIST_NORM, DIST_BRC_B32 };")
        stub = stub.replace("template<class T,LoadDist> void LoadAlign", "template<class T,LoadDist Distribution> void LoadAlign")
        stub = stub.replace("output.x[i]=source[i];", "output.x[i]=source[Distribution==LoadDist::DIST_BRC_B32?0:i];")
        stub = stub.replace("BINARY(Add,x+y)", "BINARY(Add,x+y)\nBINARY(Sub,x-y)\nBINARY(Max,std::max(x,y))")
        stub = stub.replace("namespace QsfaKvSplitReduction {", "namespace QsfaKvSplitReductionHead4 {")
        stub += "constexpr uint32_t kTileHeads=4,kStatsStride=8;\n"
        source = (ROOT/"experimental/single_pass/kv_split_reduce_head4.asc").read_text()
        body = MODEL.actual_function(source,"__simd_vf__ void ReduceHead4Vf")
        with tempfile.TemporaryDirectory(prefix="qsfa-head4-vf-") as directory:
            binary = str(Path(directory)/"actual-vf")
            build = subprocess.run([compiler,"-std=c++17","-O2","-x","c++","-","-o",binary],
                input=stub+body+DRIVER,text=True,capture_output=True)
            self.assertEqual(build.returncode,0,build.stderr)
            run = subprocess.run([binary],text=True,capture_output=True)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            self.assertIn("empty poison passed",run.stdout)

if __name__ == "__main__":
    unittest.main()
