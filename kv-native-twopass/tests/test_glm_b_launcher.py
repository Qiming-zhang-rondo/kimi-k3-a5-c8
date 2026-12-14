"""Host-only CLI checks. The child PATH contains only mocks and basic file utilities."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
HOTKV = Path("kv-native-twopass/hotkv")
BENCH = str(HOTKV / "glm_ascend_a5.py")
CHECK = str(HOTKV / "glm_b_check.py")

MOCK = r"""
import json, os, sys
tool, *args = sys.argv[1:]
if tool == "python" and args[0] == "-":
    # Run the actual preflight against the fake npu-smi in this sandbox.
    os.execv(sys.executable, [sys.executable, "-IS", *args])
with open("calls.jsonl", "a") as log:
    print(json.dumps([tool, *args]), file=log)
if tool == "python" and args[0].endswith("/glm_b_check.py"):
    sys.exit(int(os.environ["CHECK_STATUS"]))
if tool == "npu-smi":
    assert args == ["info"]
    for i in (0, 1):
        print(f"| {i} Ascend950DT_9582 | OK | 60 | 39 | 0 / 0 |")
        print("| NA | 0 | 0 / 0 | 12 / 98304 |")
"""


class TestGlmBLauncher(unittest.TestCase):
    def launch(self, *args, reject=False, check_status=0):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / HOTKV).mkdir(parents=True)
            for filename in ("run-glm-ascendc.sh", HOTKV / "glm_device.py"):
                shutil.copyfile(ROOT / filename, root / filename)
            # No Git, CANN, actual benchmark or torch modules are in the sandbox.
            for utility in ("dirname", "mkdir", "mktemp", "tee"):
                (root / utility).symlink_to(shutil.which(utility))
            (root / "mock.py").write_text(MOCK)
            for tool in ("cmake", "npu-smi", "python"):
                stub = root / tool
                stub.write_text('#!/bin/bash\nexec "$HOST_PY" -IS "$TMPDIR/mock.py" "${0##*/}" "$@"\n')
                stub.chmod(0o700)
            env = dict(PATH=tmp, TMPDIR=tmp, PYTHON="python", HOST_PY=sys.executable,
                       CHECK_STATUS=str(check_status),
                       ASCEND_HOME_PATH=tmp + "/sdk/aarch64-linux/")
            proc = subprocess.run(["bash", "run-glm-ascendc.sh", *args],
                                  executable=shutil.which("bash"), cwd=tmp, env=env,
                                  text=True, capture_output=True, timeout=20)
            log = root / "calls.jsonl"
            calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            if reject:
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertEqual(calls, [])
                return
            self.assertEqual(proc.returncode, check_status, proc.stderr)
            self.assertEqual(calls[0], ["npu-smi", "info"])
            self.assertEqual(calls[1][:2], ["cmake", "-S"])
            self.assertEqual(calls[2][:2], ["cmake", "--build"])
            out = Path(calls[2][2]).parent
            world = "2" if args[0] == "tp" else "1"
            self.assertEqual(calls[-1], ["python", CHECK, str(out), "--world", world])
            runs = []
            for tool, *call in calls[3:-1]:
                self.assertEqual(tool, "python")
                self.assertIn(BENCH, call)
                keys = call[call.index("--keys") + 1]
                self.assertEqual(call[call.index("--output") + 1], str(out / ("k" + keys)))
                runs.append(call)
            return runs

    def check_flags(self, call, hits):
        for flag, value in (("--b-suite", "overlap"), ("--timing", "graph"),
                            ("--splits", "4"), ("--hits", hits)):
            self.assertEqual(call.count(flag), 1, call)
            self.assertEqual(call[call.index(flag) + 1], value)
        self.assertNotIn("--b-task", call)

    def test_single_card(self):
        runs = self.launch("0", "0", "--b-task")
        self.assertCountEqual([c[c.index("--keys") + 1] for c in runs], ["4096", "8192"])
        for call in runs:
            self.assertEqual(call[0], BENCH)
            self.assertEqual(call[call.index("--device") + 1], "npu:0")
            self.assertEqual(call[call.index("--physical-id") + 1], "0")
            self.assertNotIn("--tp-physical-ids", call)
            self.check_flags(call, "128,uniform,legacy,0")

    def test_tp(self):
        (call,) = self.launch("tp", "0,1", "--b-task")
        self.assertEqual(call[:call.index(BENCH)], [
            "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=2"])
        self.assertEqual(call[call.index("--tp-physical-ids") + 1], "0,1")
        self.assertEqual(call[call.index("--keys") + 1], "8192")
        self.assertNotIn("--device", call)
        self.assertNotIn("--physical-id", call)
        self.check_flags(call, "128,uniform")

    def test_task_rejects_extra_arguments(self):
        for ids in (("0", "0"), ("tp", "0,1")):
            with self.subTest(ids=ids):
                self.launch(*ids, "--b-task", "--keys", "4096", reject=True)

    def test_checker_failure_propagates_through_tee(self):
        self.launch("0", "0", "--b-task", check_status=17)


if __name__ == "__main__":
    unittest.main()
