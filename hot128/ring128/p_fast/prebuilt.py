"""Pin ABI-compatible, precompiled VA reader bridges to this P deployment."""
import hashlib
import json
from pathlib import Path
import re

def checked(root, name):
    path = root / name
    if path.resolve() != path or not path.is_file():
        raise ValueError("Missing or indirect bridge input: " + str(path))
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_artifacts(root, build):
    root=Path(root).resolve(strict=True)
    manifest=checked(root,'manifest.json')
    record=json.loads(manifest.read_bytes())
    if set(record['bridges'])!={'batched_kv_split4','_batched_kv_split_nopack'}:
        raise ValueError('Expected both P bridges')
    target=Path('reader/candidate/pfast')
    results={target/'manifest.json':manifest.read_bytes()}
    for key, item in record['bridges'].items():
        identity=item['identity']
        name=item['name']
        token=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
        if (not re.fullmatch('qsfa_serving_[0-9a-f]{20}',name)
                or name!='qsfa_serving_'+token or key!=identity['kernel']
                or identity['chunk_library_sha256']!=digest(build/'libhot128_chunk.so')):
            raise ValueError('Bridge belongs to another P build')
        src='chunk_batched_'+('kv_split' if key=='batched_kv_split4' else 'separate_query')+'_bridge.cpp'
        if identity['source_sha256'].get(src)!=digest(build/src):
            raise ValueError('Compiled bridge source mismatch')
        body=checked(root,name+'.so').read_bytes()
        if body[:4]!=b'\x7fELF' or hashlib.sha256(body).hexdigest()!=item['sha256']:
            raise ValueError('Bridge file or digest mismatch')
        results[target/(name+'.so')]=body
    return results,digest(manifest)


def install_loader(src,manifest_digest):
    if not re.fullmatch('[0-9a-f]{64}',manifest_digest):
        raise ValueError('Missing precompiled bridge digest')
    start=src.index('    build = Path(tempfile.mkdtemp(prefix="qsfa-serving-bridge-"))')
    end=src.index('    actual = dict(bridge.configuration())',start)
    old=src[start:end]
    if old.count('bridge = load(')!=1:
        raise ValueError('Unknown VA extension loader')
    # Keep the original ABI validation after loading. No JIT fallback if a
    # pinned P build is incomplete. Non-chunk calls keep their normal loader.
    fast='''    if p_chunk:
        directory = library.parent / "pfast"
        manifest = directory / "manifest.json"
        _require(_sha(manifest) == "@SHA@", "P bridge manifest changed")
        record = json.loads(manifest.read_bytes())
        expected = dict(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                        python=sys.implementation.cache_tag, cxx11=bool(torch._C._GLIBCXX_USE_CXX11_ABI))
        _require(record["env"] == expected, "P prebuilt PyTorch ABI mismatch")
        item = record["bridges"][kernel]
        name = "qsfa_serving_" + hashlib.sha256(key.encode()).hexdigest()[:20]
        _require(item["identity"] == identity and item["name"] == name,
                 "P bridge inputs differ from the compiled sources, SDK or libraries")
        path = directory / (name + ".so")
        _require(path.resolve() == path and _sha(path) == item["sha256"], "P bridge changed")
        spec = importlib.util.spec_from_file_location(name, path)
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
    else:
'''.replace('@SHA@',manifest_digest)
    result=src[:start]+fast+''.join('    '+line for line in old.splitlines(True))+src[end:]
    compile(result,'serving_reader.py','exec')
    return result
