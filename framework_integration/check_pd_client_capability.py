#!/usr/bin/env python3
"""Read installed transport capabilities without creating an engine or model."""
import argparse
import importlib
import json
from pathlib import Path


def inspect_capability():
    result = dict(status="UNAVAILABLE", engine_instances_created=0,
                  peer_disconnect_calls=0, model_loaded=False)
    try:
        module = importlib.import_module("mooncake.engine")
        cls = module.TransferEngine
        available = callable(getattr(cls, "disconnect_all_peers", None))
        result.update(status="SUPPORTED_NOT_EXECUTED" if available else "UNSUPPORTED",
                      disconnect_all_peers=available, module=cls.__module__,
                      qualname=cls.__qualname__,
                      transport_method_names=[name for name in dir(cls)
                          if any(part in name.lower() for part in ("connect", "register"))
                          and not name.startswith("_")])
    except Exception as error:
        result["error_type"] = type(error).__name__
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional NEW small JSON file")
    args = parser.parse_args(argv)
    if args.output is not None and (args.output.exists() or args.output.is_symlink()):
        parser.error("Use a NEW output file")
    result = inspect_capability()
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(encoded)
    print(encoded, end="")
    return 0 if result["status"] == "SUPPORTED_NOT_EXECUTED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
