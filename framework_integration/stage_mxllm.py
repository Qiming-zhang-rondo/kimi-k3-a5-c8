#!/usr/bin/env python3
"""Stage a new MXLLM import root from a read-only checkout, without its old runtime."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import sys

import install_overlay as overlay
from mxllm_serve import check_install

BLOCKS = ((overlay.PATCH, overlay.TAP), (overlay.WORKER, overlay.INSTALL),
          (overlay.PLATFORM, overlay.PLATFORM_INSTALL))


def variants(data, block):
    """Only an independently pinned clean digest can authorize any reconstruction."""
    token = block.encode()
    yield data, "clean"
    # A hand-applied import/call sometimes has no installer comments.
    unmarked = b"".join(line for line in token.splitlines(keepends=True)
                        if not line.lstrip().startswith(b"#"))
    for kind, snippet in (("managed", token), ("manual", unmarked),
                          ("manual", unmarked.lstrip(b"\n"))):
        if data.count(snippet) == 1:
            yield data.replace(snippet, b"", 1), kind


def boundary(data):
    """Line numbers only. A previous manual tap and a forked helper need different fixes."""
    tree = ast.parse(data)
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == "_mxfp4_custom_kv_rmsnorm_rope"]
    if len(helpers) != 1:
        return dict(helper_count=len(helpers))
    helper = helpers[0]
    names = ("k_nope", "k_rope", "prefix_shape", "capture_native_kv", "npu_dynamic_mx_quant")
    lines = {name: [] for name in names}
    for n in ast.walk(helper):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in names[:3]:
            lines[n.id].append(n.lineno)
        if isinstance(n, ast.Call):
            name = getattr(n.func, "attr", getattr(n.func, "id", None))
            if name in names[3:]:
                lines[name].append(n.lineno)
    return dict(helper_line=helper.lineno, **lines)


def recover(source, reviewed=None):
    current = {}
    for rel, block in BLOCKS:
        path = source / rel
        if not path.is_file() or path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Expected an unlinked source file: {rel}")
        current[rel] = list(variants(path.read_bytes(), block))
    profiles = ({"reviewed": tuple(map(overlay.expected_digest, reviewed))}
                if reviewed is not None else overlay.SOURCE_PROFILES)
    matches = []
    for profile, pins in profiles.items():
        restored = {}
        for (rel, _), digest in zip(BLOCKS, pins, strict=True):
            for data, kind in current[rel]:
                if overlay.sha(data) == digest:
                    restored[rel] = (data, kind)
                    break
        if len(restored) == len(BLOCKS):
            matches.append((profile, pins, restored))
    if len(matches) != 1:
        hint = boundary(current[overlay.PATCH][0][0])
        raise ValueError(f"Need one reviewed clean source profile. Review the actual helper and "
                         f"worker/platform on a private copy. Current tap lines: {json.dumps(hint)}")
    profile, pins, restored = matches[0]
    for rel, (data, _) in restored.items():
        if b"sfa_recent128" in data.lower() or (rel == overlay.PATCH and b"capture_native_kv" in data):
            raise ValueError(f"Residual hook in reviewed clean source: {rel}")
    return profile, pins, restored


def stage(source, dest, reviewed=None):
    source, dest = Path(source).resolve(), Path(dest).absolute()
    if dest.is_symlink() or dest.exists():
        raise ValueError("Use a new, nonexistent --dest for each attempt")
    dest = dest.resolve()
    if dest.is_relative_to(source) or {"site-packages", "dist-packages"}.intersection(dest.parts):
        raise ValueError("Use an independent experiment directory outside MXLLM and installed packages")
    package = source / "ascend_vllm"
    if package.is_symlink() or not (package / "__init__.py").is_file():
        raise ValueError("--source must contain a real ascend_vllm package")
    profile, pins, files = recover(source, reviewed)
    for path in package.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("Review linked or special files before staging a standalone source copy")
        rel = path.relative_to(source)
        if rel not in files and path.suffix == ".py" and b"sfa_recent128" in path.read_bytes().lower():
            raise ValueError(f"Additional Recent128 integration needs review: {rel}")
    dest.mkdir(mode=0o700)
    root = dest / "mx"
    # A fresh directory receives only the plugin, never the sibling runtime, editable
    # metadata, caches, or old manifests. Neither root nor its backup can be reused.
    shutil.copytree(package, root / "ascend_vllm", symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".git"))
    for rel, (data, _) in files.items():
        overlay._write(root / rel, data)
    kw = dict(expected_source_sha256=pins[0], expected_worker_sha256=pins[1],
              expected_platform_sha256=pins[2])
    if overlay.install_overlay(root, **kw)["status"] != "READY":
        raise ValueError("Unexpected installer check on new root")
    installed = overlay.install_overlay(root, apply=True, output=dest / "backup", **kw)
    if installed["status"] != "INSTALLED":
        raise ValueError("Unexpected overlay status")
    check_install(root)
    return dict(status="MXLLM_ISOLATED_READY", scope="files_only", profile=profile,
                source_hooks={str(rel): kind for rel, (_, kind) in files.items()},
                original_sha256=installed["original_sha256"], device_launched=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Parent of ascend_vllm (read only)")
    parser.add_argument("--dest", type=Path, required=True, help="New subdirectory of your test run")
    parser.add_argument("--reviewed-sha256", nargs=3, metavar=("PATCH", "WORKER", "PLATFORM"),
                        help="Pinned clean digests after manual review, in that order")
    args = parser.parse_args()
    try:
        print(json.dumps(stage(args.source, args.dest, args.reviewed_sha256), indent=2))
    except (ValueError, OSError, SyntaxError) as exc:
        sys.exit(f"MXLLM staging stopped: {exc}")
