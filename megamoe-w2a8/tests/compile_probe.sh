#!/usr/bin/env bash
# Offline CANN compiler/linker check only. No ACL, NPU, PyTorch or model loads.
# Usage: bash compile_probe.sh /absolute/path/to/deepgemm output-directory
# Overrides: W2_PROBE_ARCH=dav-3510 W2_PROBE_CAPACITY=4096
# W2_PROBE_EMIT_ONLY=1 writes sources without compiling. It never reports PASS.
set -euo pipefail
if [[ $# -ne 2 || $1 != /* || -z $2 ]]; then
    echo "Usage: bash $0 /absolute/path/to/deepgemm output-directory" >&2
    exit 2
fi
exec python3 -I -S - "$1" "$2" <<'PY'
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import time

src, out = (Path(x).resolve() for x in sys.argv[1:])
if out == src or src in out.parents:
    sys.exit("Choose an output directory outside the deepgemm source tree.")
inc = src / "deep_gemm/include"
jit = src / "csrc/jit_kernels/mega_moe.hpp"
if not (inc / "deep_gemm/simd/w2_decode.hpp").is_file() or not jit.is_file():
    sys.exit("Expected a W2-enabled deepgemm source tree.")
host = jit.read_text()
match = re.search(r'const auto code = std::format\(R"\((.*?)\)"\s*,', host, re.S)
if not match or match.group(1).count("{}") != 26 or "config.w2_lut, args.w2_return_burst, args.w2_variant" not in host:
    sys.exit("Unexpected MegaMoE JIT signature. Check the W2/burst source revision.")
template = match.group(1)
arch = os.getenv("W2_PROBE_ARCH", "dav-3510")
if arch.isdigit():
    arch = "dav-" + arch
if not re.fullmatch(r"dav-\d+", arch):
    sys.exit("W2_PROBE_ARCH must look like dav-3510.")
regular = os.getenv("W2_PROBE_REGULAR") == "1"
ep = int(os.getenv("W2_PROBE_EP", "8"))
if ep not in (1, 8) or (ep == 1 and not regular):
    sys.exit("Choose EP8 or regular EP1 with W2_PROBE_REGULAR=1")
model_hidden = int(os.getenv("W2_PROBE_MODEL_HIDDEN", "3072"))
if regular and model_hidden != 3072:
    sys.exit("Leave the M2-only model_hidden at its default for regular EP8.")
if model_hidden not in (3072, 5120):
    sys.exit("Expected an M2 model width of 3072 or 5120.")
capacity = int(os.getenv("W2_PROBE_CAPACITY", "4096"))
if capacity < 129 or 8 * capacity * 12 >= 1 << 24:
    sys.exit("Invalid EP8 capacity for the three decode shapes.")
# Config::get_num_max_progress_blocks() for a dedicated SymmBuffer.
def ceil_div(a, b):
    return (a + b - 1) // b
topk, local_experts = (8, 20) if regular else (12, 64)
normal = ceil_div(ep * capacity * topk, 256)
ll = ceil_div(ep * min(capacity, 4096) * topk, 128)
progress = max(normal, ll) + local_experts + ceil_div(capacity, 256)
emit = os.getenv("W2_PROBE_EMIT_ONLY") == "1"
out.mkdir(parents=True, exist_ok=True)
run = Path(tempfile.mkdtemp(prefix="w2-probe-", dir=str(out)))
print("Artifacts:", run, flush=True)
meta = {"arch": arch, "capacity": capacity, "model_hidden": model_hidden, "max_progress_blocks": progress,
        "source": str(src), "compile_only": True, "emit_only": emit, "cases": []}
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
meta["source_sha256"] = {str(p.relative_to(src)): digest(p) for p in
                         [jit, src / "csrc/jit/jit.hpp"] + sorted(inc.rglob("*.hpp"))}
def save():
    (run / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
save()

# Mirror third-party/deep-jit/include/deep_jit/backend/ascend/{backend,options}.hpp
# and csrc/jit/jit.hpp. Set the target explicitly instead of querying ACL.
if not emit:
    roots = [os.getenv("ASCEND_HOME_PATH"), os.getenv("ASCEND_TOOLKIT_HOME"),
             "/usr/local/Ascend/ascend-toolkit/latest", "/usr/local/Ascend/cann"]
    home = next((Path(r).resolve() for r in roots if r and (Path(r) / "bin/bisheng").is_file()), None)
    if not home:
        sys.exit("Missing CANN bin/bisheng. Source the CANN environment first.")
    cc, ld = home / "bin/bisheng", home / "bin/ld.lld"
    adv = home / "aarch64-linux/asc/include/adv_api"
    if not adv.is_dir() and (home / "x86_64-linux/asc/include/adv_api").is_dir():
        adv = home / "x86_64-linux/asc/include/adv_api"
    if not adv.is_dir() or not all(os.access(str(p), os.X_OK) for p in (cc, ld)):
        sys.exit("Incomplete CANN toolchain: check bin/bisheng, bin/ld.lld and " + str(adv))
    for binary in (cc, ld):
        meta[binary.name] = subprocess.check_output([str(binary), "--version"], cwd=str(run),
                                                    stderr=subprocess.STDOUT).decode(errors="replace")
    compiler = [str(cc), "-O2", "--npu-arch=" + arch, "--cce-aicore-only",
                "-mllvm", "-enable-hiipu-vf-loop-unroll", "-mllvm", "-cce-aicore-dcpreload-args=false",
                "--cce-disable-vf-stack-reserved-ubuf", "-std=c++20", "-I" + str(inc), "-I" + str(adv)]
    linker = [str(ld), "-m", "aicorelinux", "-Ttext", "0", "--no-mmap-output-file"]
    save()

def verify_elf(path):
    # Same ELF64 section-table convention as ascend/kernel.hpp::parse_kernel_names.
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Output is not a little-endian ELF64 object")
    shoff, = struct.unpack_from("<Q", data, 40)
    size, count, names = struct.unpack_from("<HHH", data, 58)
    if size != 64 or count == 0 or shoff + size * count > len(data):
        raise ValueError("Invalid ELF section table")
    if names == 0xffff:
        names, = struct.unpack_from("<I", data, shoff + 40)
    if names >= count:
        raise ValueError("Invalid ELF string table index")
    pos, n = struct.unpack_from("<QQ", data, shoff + size * names + 24)
    table = data[pos:pos+n]
    entries = []
    for i in range(count):
        offset, = struct.unpack_from("<I", data, shoff + size * i)
        name = table[offset:].split(b"\0", 1)[0].decode(errors="replace")
        if name.startswith(".ascend.meta."):
            entries.append(name[len(".ascend.meta."):])
    (path.parent / "metadata.txt").write_text("\n".join(entries) + "\n")
    roots = {re.sub(r"_mix_ai[cv]$", "", entry) for entry in entries}
    if len(roots) != 1 or "mega_moe_impl" not in next(iter(roots)):
        raise ValueError("Expected one logical MegaMoE kernel, inspect metadata.txt")
    name = next(iter(roots))
    if not all(name + suffix in entries for suffix in ("_mix_aic", "_mix_aiv")):
        raise ValueError("Expected both mixed AIC and AIV metadata sections, inspect metadata.txt")
    return name

failed = 0
luts = {"mxfp2": 0xc0b04030, "int2": 0xb8c03800}
# IDs 31..40 share the M<=64 JIT predicates. Use an admissible runtime
# size for each label, including M=5..8 for the two balanced mul variants.
small_5120 = {"balance": 8, "mul4": 64, "twice4": 64, "mul4_balance": 8, "twice4_balance": 8,
              "front2": 2, "front3": 2, "push8": 2, "direct8": 2, "frontpipe256": 2}
variants = ("base", "lut", "pair", "ahead", "stripe", "overlap", "double", "compact", "scales", "combo", "peer",
            "fix", "dispatch", "reduce", "send", "early", "comm", "unroll2", "unroll4", "bits", "fifo", "pipe", "arith",
            "mask", "flow", "table", "wide", "paired", "hybrid", "mask3", "hybrid8", *small_5120)
if regular:
    # Keep the same order as the Python API. Native W4 occupies ID 44.
    lut_variants = ("ziplut", "ziplut6", "zipnative", "zipbits", "zipahead", "zipa8")
    regular_only = ("zip4", "zipi", "zipflow", "six", "zip6", "zipauto", "zipwide", "zipd", *lut_variants)
    variants += regular_only
    regular_format = os.getenv("W2_PROBE_FORMAT", "mxfp2")
    if regular_format not in luts:
        sys.exit("Expected W2_PROBE_FORMAT=mxfp2 or int2")
    choices = ("ziplut", "ziplut6") if regular_format == "int2" else ("paired", "w4", "w8")
else:
    choices = (*variants, "burst", "w4", "w8")
selected = os.getenv("W2_PROBE_VARIANTS", ",".join(choices)).split(",")
if regular:
    meta.update(regular=True, ep=ep, hidden=5120, num_topk=8, num_experts=ep * 20,
                activation="swiglu", weight_format=regular_format)
    allowed = lut_variants if regular_format == "int2" else (*choices, "mul4", "twice4", *regular_only)
    if not set(selected) <= set(allowed):
        sys.exit("Regular EP8 and EP1 probes support " + ", ".join(allowed))
if len(set(selected)) != len(selected) or not set(selected) <= set(variants) | {"burst", "w4", "w8"}:
    sys.exit("Unknown or duplicate W2_PROBE_VARIANTS")
if not regular and model_hidden != 5120 and "W2_PROBE_VARIANTS" in os.environ:
    for name in selected:
        if name in small_5120:
            sys.exit(f"{name} requires W2_PROBE_MODEL_HIDDEN=5120")
for (fmt, lut), m, name in itertools.product(luts.items(), (64, 65, 129), selected):
    if regular and (fmt != regular_format or m != 64):
        continue
    if name in ("hybrid", "mask3", "hybrid8") and fmt != "mxfp2":
        continue
    if not regular and name in small_5120:
        if fmt != "mxfp2" or model_hidden != 5120 or m != 64:
            continue
        m = small_5120[name]
    burst = name == "burst"
    # W4 uses E2M1 weights with both activations kept at MXFP8.
    if name in ("w4", "w8", "six"):
        if fmt != "mxfp2":
            continue
        fmt, lut = "ref", 0
    variant = variants.index(name) if name in variants else 0
    label = "regular_" + name if regular else "%s_m%d_%s" % (fmt, m, name)
    case = run / label
    case.mkdir()
    # M itself is a runtime argument. Mirror the two M-dependent JIT predicates.
    args = [8, 512, 1, capacity, 12, 1536, 1536, True, progress, "bfloat16_t",
            False, False, False, False, False, False, False, name == "w8", True, True,
            m <= 64, 64 < m <= (1024 if name in ("flow", "table", "wide") else 256 if name in ("peer", "send", "comm") else 128), lut, burst, variant, model_hidden]
    if regular:
        # The regular templates have no M-dependent predicates.
        args = [ep, ep * 20, 1, capacity, 8, 5120, 1536, True, progress, "bfloat16_t",
                False, False, False, False, False, False, False, name == "w8", False, False,
                False, False, lut, False, variant, model_hidden]
    source = template.format(*(str(v).lower() for v in args))
    (case / "kernel.asc").write_text(source)
    row = {"label": label, "template_args": args, "status": "EMITTED"}
    meta["cases"].append(row)
    if emit:
        save()
        continue
    start = time.monotonic()
    commands = [compiler + ["kernel.asc", "-o", "kernel.rel.o"],
                linker + ["kernel.rel.o", "-o", "kernel.o"]]
    row["commands"] = commands
    print("Building", label, flush=True)
    try:
        with (case / "build.log").open("w") as log:
            for command in commands:
                print("+", " ".join(map(shlex.quote, command)), file=log, flush=True)
                subprocess.run(command, cwd=str(case), stdout=log, stderr=subprocess.STDOUT, check=True)
        row["sha256"] = digest(case / "kernel.o")
        row["kernel"] = verify_elf(case / "kernel.o")
        row["status"] = "PASS"
    except (subprocess.CalledProcessError, OSError, ValueError, struct.error) as exc:
        failed += 1
        row.update(status="FAIL", error=str(exc))
        print(label, "FAIL", exc, file=sys.stderr)
        print((case / "build.log").read_text(errors="replace")[-3000:], file=sys.stderr)
    row["seconds"] = round(time.monotonic() - start, 3)
    save()
print("Summary:", run / "summary.json")
total = len(meta["cases"])
if emit:
    print(f"EMITTED {total} sources only. Compilation was skipped.")
elif failed:
    sys.exit(f"{failed}/{total} offline checks failed")
else:
    print(f"PASS {total}/{total} offline compile, link and mixed-kernel metadata checks.")
PY
