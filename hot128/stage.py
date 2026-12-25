"""Materialize independent P and D sources. No Docker, network or live installation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from ring128.p_fast import prebuilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = Path('framework_integration/sfa_recent128')
OP = Path('experimental/single_pass')
LIB = Path('reader/candidate')
READER = 'libqsfa_recent128_direct.so'
BASE_SHA = '8f797f815b3ab6b248670dfe12c8ab59c97e432964a26ab6da56f741ed931a22'
PINNED_LOADER = 'bb435cf07e5c11c47d6f89b5d33cdeaa9dd904c6ec0a090d721067c3dfb8de1d'
CHUNK = ('libhot128_chunk.so', 'libhot128_chunk_queue.so')
BRIDGES = ('chunk_batched_kv_split_bridge.cpp', 'chunk_batched_separate_query_bridge.cpp')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_modules(folder, role):
    """Replay the deployed loader injection for identity verification only."""
    files = {p.name: p.read_bytes() for p in (folder/PKG).glob('*.py')}
    if role == 'P':
        text = prebuilt.install_loader(files['serving_reader.py'].decode(), PINNED_LOADER)
        files['serving_reader.py'] = text.encode()
    expected = json.loads((HERE/'module-hashes.json').read_text())[role]
    actual = {name: sha(data) for name, data in files.items()}
    diff = [k for k in sorted(set(actual) | set(expected)) if actual.get(k) != expected.get(k)]
    if diff:
        raise ValueError(f'{role} drift from reviewed A5 sources: {diff}')
    print(f'{role}: {len(files)} modules match the A5 source snapshot')


def check_build(build):
    expected = {k: prebuilt.digest(ROOT/OP/k)
                for k in json.loads((HERE/'base-inputs.json').read_text())}
    if json.loads((HERE/'base-inputs.json').read_text()) != expected:
        raise ValueError('Base operator sources changed')
    hashes = {}
    for line in prebuilt.checked(build, 'build.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if name in hashes or name not in (*CHUNK, *BRIDGES, 'inputs.json'):
            raise ValueError('Unexpected build entry: ' + name)
        if prebuilt.digest(prebuilt.checked(build, name)) != digest:
            raise ValueError('Changed build artifact: ' + name)
        hashes[name] = digest
    if set(hashes) != {*CHUNK, *BRIDGES, 'inputs.json'} or (build/'inputs.json').read_bytes() != (HERE/'base-inputs.json').read_bytes():
        raise ValueError('Wrong P extension inputs or incomplete build')
    for name, symbol in zip(CHUNK, (b'Hot128PrefillLaunchNoPack', b'Hot128FixedCommitQueue')):
        data = (build/name).read_bytes()
        if not data.startswith(b'\x7fELF') or symbol + b'\0' not in data:
            raise ValueError('Wrong extension: ' + name)


def prepare(dst, args):
    # Do not copy a model, a VA checkout, credentials or a previous runtime.
    for rel in ('framework_integration', 'experimental/single_pass', 'experimental/torch'):
        shutil.copytree(ROOT/rel, dst/rel, ignore=shutil.ignore_patterns(
            '__pycache__','*.pyc','*.so','*.o','*.log','evidence','.pytest_cache'))
    if args.role == 'P':
        for f in sorted((HERE/'p_overlay').glob('*.py')):
            shutil.copyfile(f, dst/PKG/f.name)
    check_modules(dst, args.role)
    if not args.reader:
        print('Sources only. No operator libraries installed.')
        return
    lib = dst/LIB
    lib.mkdir(parents=True)
    if prebuilt.digest(args.reader) != BASE_SHA:
        raise ValueError('Expected the matching VA direct reader from the tested build')
    shutil.copyfile(args.reader, lib/READER)
    if args.role == 'D':
        return
    build = args.build.resolve(strict=True)
    check_build(build)
    for f in CHUNK:
        shutil.copyfile(build/f, lib/f)
    for f in BRIDGES:
        shutil.copyfile(build/f, dst/OP/f)
    if args.bridges:
        artifacts, digest = prebuilt.load_artifacts(args.bridges, build)
        (lib/'pfast').mkdir()
        for name, data in artifacts.items():
            (dst/name).write_bytes(data)
        reader = dst/PKG/'serving_reader.py'
        reader.write_text(prebuilt.install_loader(reader.read_text(), digest))
    (dst/'shared_build.json').write_text(json.dumps(dict(
        prefill_entry='qsfa_recent128_chunk_prefill_nopack', history=128, work=0,
        hot_window=128, precompiled=bool(args.bridges)), indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('role', choices=['P','D'])
    p.add_argument('destination', type=Path, help='New directory outside the repository')
    p.add_argument('--reader', type=Path, help='Matched libqsfa_recent128_direct.so')
    p.add_argument('--build', type=Path, help='Fresh P build directory')
    p.add_argument('--bridges', type=Path, help='Optional precompiled P bridge directory')
    args = p.parse_args()
    if args.role == 'P' and bool(args.reader) != bool(args.build):
        p.error('For P, provide both --reader and --build or neither')
    if args.role == 'D' and (args.build or args.bridges) or args.bridges and not args.build:
        p.error('Chunk libraries and prebuilt extensions require a P build')
    path = args.destination
    dst = path.resolve()
    if path.is_symlink() or dst.exists() or ROOT in dst.parents:
        p.error('Choose a fresh directory outside the repository')
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        staged = Path(tmp)/'candidate'
        prepare(staged,args)
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
        staged.rename(dst)
    print('Prepared', dst)


if __name__ == '__main__':
    main()
