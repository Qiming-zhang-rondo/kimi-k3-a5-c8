"""Final MXLLM launcher arguments only. No service, network or device."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mxllm_serve as serve


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.params = SimpleNamespace(out=Path("/pair"), arm="candidate", diagnostics=Path("/diag"),
                                      query_limit=512, enable_main_mxfp4=False, preprocess=None)
        self.args = ["vllm", "serve", "glm", "--kv-cache-dtype", "fp8", "--attention-config",
                     '{"indexer_kv_dtype":"fp8","mla_kv_quant_mode":"mxfp4"}',
                     "--additional_config", '{"enable_dsa_cp":true,"other":{"a":7}}',
                     "--tensor-parallel-size", "8"]

    @patch.dict(os.environ, {"REQUEST_PD_ROLE": "decode", "SFA_HOT128_FIT_DECODE_RING": "1"})
    def test_decode_ring_budget(self):
        self.params.query_limit = 1024
        for flags, expected in ((["--max-num-batched-tokens", "64"], 64),
                                (["--max_num_batched_tokens=128"], 128),
                                (["--max-num-batched-tokens=32000"], 1024)):
            argv = self.args + flags
            result = serve.merge(self.params, argv)
            recent = json.loads(result[8])["sfa_recent128"]
            self.assertEqual(recent["max_query_chunk"], expected)
            self.assertEqual(result[:8]+result[9:], argv[:8]+argv[9:])
            self.assertEqual(recent["window"], 128)
        for flags in ([], ["--max-num-batched-tokens"], ["--max-num-batched-tokens=0"],
                      ["--max-num-batched-tokens=-1"], ["--max-num-batched-tokens=abc"],
                      ["--max-num-batched-tokens=64", "--max_num_batched_tokens=32"]):
            with self.assertRaises(ValueError):
                serve.merge(self.params, self.args + flags)

    def test_decode_ring_unchanged_unless_requested(self):
        for role, switch in (("decode", "0"), ("prefill", "1"), ("", "1")):
            with patch.dict(os.environ, {"REQUEST_PD_ROLE": role, "SFA_HOT128_FIT_DECODE_RING": switch}):
                argv = serve.merge(self.params, self.args + ["--max-num-batched-tokens=64"])
                self.assertEqual(json.loads(argv[8])["sfa_recent128"]["max_query_chunk"], 512)

    @patch.dict(os.environ, {"REQUEST_PD_ROLE": "decode", "SFA_HOT128_FIT_DECODE_RING": "1"})
    def test_decode_ring_existing_apc_mtp(self):
        self.params.query_limit = 1024
        on = self.args + ["--max-num-batched-tokens", "64", "--speculative-config",
                          '{"num_speculative_tokens":3,"method":"deepseek_mtp"}']
        extra = json.loads(on[8])
        extra["sfa_recent128"] = dict(window=128, execution="serving", reader="single_pass",
            single_pass_kernel="batched_kv_split4", preprocess="serving_native", max_query_chunk=1024,
            prefix_cache_slots=16)
        on[8] = json.dumps(extra)
        result = serve.merge(self.params, on)
        recent = json.loads(result[8])["sfa_recent128"]
        self.assertEqual(recent["max_query_chunk"], 64)
        self.assertEqual(recent["prefix_cache_slots"], 16)
        self.assertEqual(recent["preprocess"], "serving_native")
        self.assertEqual(result[9:], on[9:])

    def test_preserves_actual_terminal_config(self):
        old = self.args[:]
        result = serve.merge(self.params, self.args)
        self.assertEqual(old, self.args)
        self.assertEqual(result[:8]+result[9:], old[:8]+old[9:])
        cfg = json.loads(result[8])
        self.assertEqual(cfg["other"], {"a":7})
        self.assertTrue(cfg["enable_dsa_cp"])
        self.assertEqual(cfg["sfa_recent128"]["library_dir"], "/pair/candidate")
        self.assertEqual(cfg["sfa_recent128"]["single_pass_kernel"], "batched_kv_split4")
        self.assertEqual(cfg["sfa_recent128"]["max_query_chunk"], 512)
        self.assertEqual(cfg["sfa_recent128"]["preprocess"], "preserve")

    def test_indexer_only_is_not_main_c4(self):
        args = ["vllm","serve","glm",'--attention_config={"indexer_kv_dtype":"fp8"}']
        with self.assertRaisesRegex(ValueError,"MXFP4"):
            serve.merge(self.params, args)
        self.params.enable_main_mxfp4 = True
        result = serve.merge(self.params, args)
        self.assertEqual(json.loads(result[3].split("=",1)[1]),
                         {"indexer_kv_dtype":"fp8","mla_kv_quant_mode":"mxfp4"})
        self.assertEqual(json.loads(result[-1])["sfa_recent128"]["window"],128)
        with self.assertRaisesRegex(ValueError,"MXFP4"):
            serve.merge(self.params, args[:3]+['--attention-config={"mla_kv_quant_mode":"c8"}'])

    def test_ambiguous_settings_fail(self):
        for suffix in (["--additional-config", "{}"], ["--attention-config.mla-kv-quant-mode=c8"],
                       ["--attention_config={}"]):
            with self.assertRaises(ValueError):
                serve.merge(self.params, self.args + suffix)
        with self.assertRaises(ValueError):
            serve.merge(self.params, self.args[:8]+['{"a":1,"a":2}'])

    def test_existing_bound_cannot_be_silently_changed(self):
        on = serve.merge(self.params, self.args)
        self.params.arm = "baseline"
        self.assertEqual(json.loads(serve.merge(self.params,on)[8])["sfa_recent128"]["library_dir"],
                         "/pair/baseline")
        self.params.query_limit = 1024
        with self.assertRaises(ValueError):
            serve.merge(self.params, on)

    def test_plugin_and_import_path_checks(self):
        def entries(group):
            return [SimpleNamespace(name=name, value=target) for g,name,target in serve.PLUGINS if g == group]
        old = {"PYTHONPATH":"/previous","VLLM_PLUGINS":"ascend_vllm,modelarts_general_plugin_patch,other"}
        for arm, flag in (("baseline","0"),("candidate","1")):
            env = serve.launch_env(Path("/new"), arm, old, entries)
            self.assertEqual(env["PYTHONPATH"], "/new"+os.pathsep+"/previous")
            self.assertEqual(env["SFA_RECENT128_EXPECT_MX_ROOT"],"/new")
            self.assertEqual(env["SFA_RECENT128_EXPECT_B_READER"],flag)
            self.assertEqual(env["SFA_RECENT128_DIRECT_QUERY"],"1")
        self.assertEqual(old["PYTHONPATH"], "/previous")
        with self.assertRaises(ValueError):
            serve.launch_env(Path("/new"), "candidate", {}, lambda group: [])
        with self.assertRaises(ValueError):
            serve.launch_env(Path("/new"), "candidate", {"VLLM_PLUGINS":"ascend_vllm"}, entries)

    def test_no_implicit_launch(self):
        argv = ["--mxllm-root","/new","--out","/pair","--arm","candidate","--diagnostics","/diag",
                "--query-limit","512","--heads","64","--",*self.args]
        with patch.object(serve, "check_install"), patch.object(serve.va,"verify"), \
                patch.object(serve, "launch_env", return_value={}), \
                patch.object(serve.shutil,"which", return_value="/venv/bin/vllm"), \
                patch.object(serve.os,"execve") as execute:
            serve.main(argv)
            execute.assert_not_called()
            serve.main(["--execute", *argv])
            command=execute.call_args.args[1]
            self.assertEqual(command[:4],[sys.executable,"/venv/bin/vllm","serve","glm"])
            cfg=json.loads(command[command.index("--additional_config")+1])
            self.assertEqual(cfg["sfa_recent128"]["window"],128)

    def test_explicit_serving_native_reaches_both_decode_arms(self):
        for arm in serve.va.VARIANTS:
            argv = ["--mxllm-root", "/new", "--out", "/pair", "--arm", arm, "--diagnostics", "/diag",
                    "--query-limit", "512", "--heads", "64", "--preprocess", "serving_native", "--", *self.args]
            with patch.object(serve, "check_install"), patch.object(serve.va, "verify"), \
                    patch.object(serve, "launch_env", return_value={}), \
                    patch.object(serve.shutil, "which", return_value="/venv/bin/vllm"), \
                    patch.object(serve.os, "execve") as execute:
                serve.main(["--execute", *argv])
                command = execute.call_args.args[1]
            extra = json.loads(command[command.index("--additional_config") + 1])
            self.assertEqual(extra["sfa_recent128"]["preprocess"], "serving_native")
            self.assertEqual(extra["sfa_recent128"]["library_dir"], "/pair/" + arm)

    def test_shared_library_pin_rejects_mismatch_and_reaches_worker(self):
        candidate_hash = "a" * 64
        baseline_hash = "b" * 64
        argv = ["--mxllm-root", "/new", "--out", "/pair", "--arm", "candidate", "--diagnostics", "/diag",
                "--query-limit", "512", "--heads", "64", "--execute"]
        def entries(group):
            return [SimpleNamespace(name=name, value=target) for g, name, target in serve.PLUGINS if g == group]

        original_launch_env = serve.launch_env
        def launch_env(root, arm, environ, **kwargs):
            return original_launch_env(root, arm, environ, entries, **kwargs)

        with patch.dict(os.environ, {}, clear=True), patch.object(serve, "check_install"), \
                patch.object(serve.va, "verify", return_value={"libraries": {
                    "baseline": baseline_hash, "candidate": candidate_hash}}), \
                patch.object(serve, "launch_env", side_effect=launch_env), \
                patch.object(serve.shutil, "which", return_value="/venv/bin/vllm"), \
                patch.object(serve.os, "execve") as execute:
            with self.assertRaises(SystemExit) as error:
                serve.main([*argv, "--expect-library-sha256", baseline_hash, "--", *self.args])
            self.assertEqual(error.exception.code, 2)
            execute.assert_not_called()
            serve.main([*argv, "--expect-library-sha256", candidate_hash, "--", *self.args])
            self.assertEqual(execute.call_args.args[2]["SFA_RECENT128_EXPECT_LIBRARY_SHA256"], candidate_hash)
            execute.reset_mock()
            os.environ["SFA_RECENT128_EXPECT_LIBRARY_SHA256"] = baseline_hash
            with self.assertRaises(SystemExit):
                serve.main([*argv, "--", *self.args])
            execute.assert_not_called()
