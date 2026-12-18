def private_deploy(data):
    """Remove replacement of installed instances from the reviewed arm64 v0.1.0 launcher."""
    import hashlib
    import re

    script = data.decode()
    if hashlib.sha256(data).hexdigest() == "17c0900f15355b38acce7d15cabf4c698028738f7a779c7fec48eeb4adf0e556":
        begin = script.index('if [ -f "${INSTALL_PATH}/${PACKAGE_DIR}/config/route-server.yaml" ]')
        end = script.index("RS_PATH=${INSTALL_PATH}", begin)
        script = script[:begin] + script[end:]
        # The install root is always new. No process lookup or replacement,
        # and the server remains attached to the controlling process.
        script = script[:script.index('if [[ "${SHOW_STD_OUTPUT}" == "true" ]]')]
        script += '''echo "$$" > "$LOG_PATH/route.pid"
exec "${RS_PATH}/${PACKAGE_DIR}/bin/route-server"
'''
    if re.search(r"\b(?:pkill|killall|kill|pgrep|fuser|systemctl)\b", script):
        raise ValueError("Review deploy.sh: possible interaction with another process")
    for option in ("--host", "--ops-port", "--mode", "VA-PD", "RS_INSTALL_DIR"):
        if option not in script:
            raise ValueError(f"Review deploy.sh: missing {option}")
    return script

def check():
    """Check Linux container dependencies. Stage RS privately only on actual launch."""
    import fcntl
    import importlib.metadata
    import importlib.util
    import json
    import os
    from pathlib import Path
    import shutil
    import socket
    import struct
    import sys

    env = os.environ
    role = sys.argv[1]
    plan = json.loads(Path(__file__).with_name("plan.json").read_text())
    errors = []
    root = Path(env["LOG_PATH"])
    if root.exists() or root.is_symlink():
        errors.append(f"{root} already exists, use a fresh log root")
    ports = set()
    for key, (lo, hi) in plan["ranges"].items():
        if (role == "rs" and key.startswith("proxy_")) or key.startswith(role + "_"):
            ports.update(range(lo, hi + 1))
    for proto in ("tcp", "tcp6", "udp", "udp6"):
        table = Path("/proc/self/net") / proto
        if proto.endswith("6") and not table.exists():
            continue
        for row in table.read_text().splitlines()[1:]:
            if proto.startswith('tcp') and row.split()[3]=='06':
                continue
            port = int(row.split()[1].rsplit(":", 1)[1], 16)
            if port in ports:
                errors.append(f"{proto} port {port} in use")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        nic = struct.pack("256s", env["NIC_NAME"].encode())
        try:
            ip = socket.inet_ntoa(fcntl.ioctl(sock.fileno(), 0x8915, nic)[20:24])
            if ip != env["LOCAL_IP"]:
                errors.append(f"{env['NIC_NAME']} primary address {ip} != {env['LOCAL_IP']}")
        except OSError as exc:
            errors.append(f"Interface {env['NIC_NAME']}: {exc}")
    if role == "rs":
        source = Path(env["RS_SOURCE"]).resolve()
        if root.resolve().is_relative_to(source):
            errors.append("Route Server destination is inside the package")
        for name in ("deploy.sh", "route-server-template.yaml", "pipelines/pd_separate.yaml",
                     "prometheus-template.yaml", "config_generator", "route-server/bin/route-server"):
            if not (source / name).is_file():
                errors.append(f"Missing {source / name}")
        # A copied symlink must never redirect config/log writes back to the original.
        for link in source.rglob("*"):
            if link.is_symlink() and (Path(os.readlink(link)).is_absolute() or source not in link.resolve().parents):
                errors.append(f"External or absolute Route Server symlink: {link}")
        deploy = source / "deploy.sh"
        if deploy.is_file() and not deploy.is_symlink():
            try:
                body = private_deploy(deploy.read_bytes())
            except ValueError as exc:
                errors.append(str(exc))
        else:
            errors.append("Expected a regular deploy.sh")
    else:
        if not shutil.which("vllm"):
            errors.append("vllm CLI missing")
        paths = [env[k] for k in ("LOG_UPDATE_CONFIG_PATH", "VALIDATORS_CONFIG_PATH",
                 "VALIDATORS_CONFIG_PATH_MESSAGES", "VALIDATORS_CONFIG_PATH_RESPONSES")]
        paths += ["/etc/hccn.conf", "/etc/hccl_rootinfo.json",
                  Path(env["MODEL_PATH"]) / "config.json"]
        modules = ["vllm", "vllm_ascend", "torch", "torch_npu", "mooncake", "concurrent_log_handler", "ascend_vllm"]
        if env["MALLM_DSV41_ROUTED"] != "native":
            modules.append("deep_gemm")
            if env["MALLM_DSV41_ROUTED"] == "zipahead_shared":
                paths.append(Path(env["ASCEND_VLLM_PATH"])/"ascend_vllm/patch/worker/dsv41_shared.py")
            paths.append(Path(env["ASCEND_VLLM_PATH"]) / "ascend_vllm/patch/worker/patch_dsv41_w2.py")
            if not any((Path(env["DG_ROOT"]) / "deep_gemm").glob("_C*.so")):
                errors.append("Missing built DeepGEMM extension")
        for path in paths:
            if not os.access(path, os.R_OK):
                errors.append(f"Missing or unreadable {path}")
        for name in modules:
            spec = importlib.util.find_spec(name)
            if spec is None:
                errors.append(f"Missing Python package {name}")
            else:
                print(name, spec.origin)
                expected = {"ascend_vllm": "ASCEND_VLLM_PATH", "deep_gemm": "DG_ROOT"}.get(name)
                if expected and (not spec.origin or Path(env[expected]).resolve() not in Path(spec.origin).resolve().parents):
                    errors.append(f"Incorrect {name} import path")
        installed = {ep.name for group in ("vllm.platform_plugins", "vllm.general_plugins")
                     for ep in importlib.metadata.entry_points(group=group)}
        for plugin in set(env["VLLM_PLUGINS"].split(",")) - installed:
            errors.append(f"Missing vLLM plugin entry point {plugin}")
    if errors:
        sys.exit("\n".join(sorted(set(errors))))
    print(f"{role}: static checks passed. This does not test NPU availability or backend health.")
    if role == "rs" and len(sys.argv) == 2:
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        copy = root / "route_server"
        shutil.copytree(source, copy, symlinks=True)
        (copy / "deploy.sh").write_text(body)

check()
