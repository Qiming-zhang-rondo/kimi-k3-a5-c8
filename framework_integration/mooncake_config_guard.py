#!/usr/bin/env python3
"""Validate the c09 AscendStore config without importing NPU or starting services.

Optional repair writes a NEW private copy. The original file, environment,
connector chain and running processes are never modified.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def validate(config, environ):
    errors = []
    protocol = config.get("protocol", "ascend")
    metadata = config.get("metadata_server")
    if protocol != "ascend":
        errors.append("protocol must be ascend for this AscendStore backend")
    if metadata != "P2PHANDSHAKE":
        errors.append("metadata_server must be P2PHANDSHAKE; empty is invalid")
    override = "MOONCAKE_MASTER" in environ
    master = environ.get("MOONCAKE_MASTER") if override else config.get("master_server_address")
    if not isinstance(master, str) or not master.strip() or "<" in master or ">" in master:
        errors.append("effective master endpoint is missing/blank/placeholder; check MOONCAKE_MASTER override")
    fabric = environ.get("ASCEND_ENABLE_USE_FABRIC_MEM", "0") == "1"
    independent = bool(environ.get("ASCEND_GLOBAL_RESOURCE_CONFIG")) and not fabric
    branch = "fabric_mem" if fabric else "independent_store_te" if independent else "shared_global_te"
    return dict(
        protocol=protocol if protocol in ("ascend", "rdma", "tcp") else "other",
        metadata_server="P2PHANDSHAKE" if metadata == "P2PHANDSHAKE" else "empty" if not metadata else "other",
        effective_master_configured=isinstance(master, str) and bool(master.strip()),
        master_source="MOONCAKE_MASTER" if override else "JSON",
        store_setup_branch=branch,
        engine_argument_expected=branch == "shared_global_te",
        global_resource_config_present=bool(environ.get("ASCEND_GLOBAL_RESOURCE_CONFIG")),
        fabric_memory_requested=fabric,
        global_segment_env_override_present="MOONCAKE_GLOBAL_SEGMENT_SIZE" in environ,
        errors=errors,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write-fixed", type=Path, help="Write corrected JSON to a NEW file; input remains untouched")
    group.add_argument("--expect-config", type=Path, help="Require MOONCAKE_CONFIG_PATH to resolve to this file")
    args = parser.parse_args(argv)
    report = dict(status="BLOCKED", scope="c09_ascend_store_P2PHANDSHAKE_profile_only", device_runtime_tested=False,
                  service_actions=False, source_modified=False, environment_modified=False)
    try:
        raw_path = os.environ.get("MOONCAKE_CONFIG_PATH")
        if not raw_path:
            raise ValueError("MOONCAKE_CONFIG_PATH must identify the actual container-side config file")
        source = Path(raw_path).resolve(strict=True)
        if args.expect_config is not None and source != args.expect_config.resolve(strict=True):
            raise ValueError("MOONCAKE_CONFIG_PATH is not the expected config; export the new container-side path")
        config = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Mooncake config must be a JSON object")
        if args.write_fixed is not None:
            if config.get("metadata_server") not in (None, "", "P2PHANDSHAKE"):
                raise ValueError("Nonempty non-P2P metadata profile requires local review; source unchanged")
            fixed = dict(config, protocol="ascend", metadata_server="P2PHANDSHAKE")
            report.update(validate(fixed, os.environ))
            if report["errors"]:
                print(json.dumps(report, ensure_ascii=False))
                return 2
            data = (json.dumps(fixed, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
            # Exclusive creation prevents overwriting either source or an old
            # candidate. Restrictive permissions keep private endpoints local.
            descriptor = os.open(args.write_fixed, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as output:
                output.write(data)
            report.update(status="FIXED_COPY_WRITTEN", changed_fields=["protocol", "metadata_server"],
                          next_action="Export MOONCAKE_CONFIG_PATH to the new file, then run --expect-config")
        else:
            report.update(validate(config, os.environ))
            report["status"] = "CONFIG_READY" if not report["errors"] else "BLOCKED"
        print(json.dumps(report, ensure_ascii=False))
        return 0 if not report["errors"] else 2
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        # Never expose file contents, addresses, paths or exception messages
        # containing private data in the shareable report.
        if isinstance(error, FileExistsError):
            reason = "Output already exists; choose a new private file (nothing overwritten)"
        elif isinstance(error, FileNotFoundError):
            reason = "Required config or directory does not exist inside this execution environment"
        elif isinstance(error, json.JSONDecodeError):
            reason = "Config is not valid JSON"
        elif isinstance(error, UnicodeError):
            reason = "Config must be UTF-8 JSON"
        elif isinstance(error, RuntimeError):
            reason = "Path resolution failed; inspect local symlinks"
        elif isinstance(error, OSError):
            reason = "Config file access/write failed; inspect permissions locally"
        else:
            reason = str(error)
        report.update(errors=[reason], error_type=type(error).__name__)
        print(json.dumps(report, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    sys.exit(main())
