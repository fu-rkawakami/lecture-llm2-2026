"""Verify the pinned public teacher files, then load a verified local copy.

No QA is read here. Do not depend on Transformers' private config metadata.
"""
from pathlib import Path, PurePosixPath
import hashlib
import re
import shutil


MODEL = 'cl-nagoya/ruri-v3-reranker-310m'
REVISION = '2c23c61a90583f0348880a2ffb2d7fd29e2d14f1'


def fail(code):
    raise ValueError('rrke_teacher_identity_' + code)


def field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def selected_files(siblings):
    selected = []
    for item in siblings:
        name = field(item, 'rfilename')
        if not isinstance(name, str):
            fail('filename_missing')
        parts = PurePosixPath(name)
        if parts.is_absolute() or '..' in parts.parts:
            fail('unsafe_filename')
        if len(parts.parts) == 1 and parts.suffix in ('.json', '.safetensors', '.txt', '.model'):
            selected.append(item)
    names = [field(f, 'rfilename') for f in selected]
    if len(set(names)) != len(names):
        fail('duplicate_filename')
    if 'config.json' not in names or not any(n.endswith('.safetensors') for n in names):
        fail('required_model_files_missing')
    if not any(n.startswith('tokenizer') for n in names):
        fail('tokenizer_files_missing')
    return sorted(selected, key=lambda f: field(f, 'rfilename'))


def verify_files(snapshot, files):
    """Check LFS SHA256 or Git blob SHA1, plus SHA256 of every local file."""
    manifest = []
    for item in files:
        name = field(item, 'rfilename')
        path = Path(snapshot) / name
        if not path.is_file():
            fail('downloaded_file_missing')
        size = path.stat().st_size
        if field(item, 'size') is not None and field(item, 'size') != size:
            fail('size_mismatch')
        actual = sha256(path)
        lfs = field(item, 'lfs')
        if lfs is not None:
            expected = field(lfs, 'sha256')
            if not isinstance(expected, str) or not re.fullmatch('[0-9a-f]{64}', expected):
                fail('LFS_hash_missing')
            if actual != expected:
                fail('LFS_hash_mismatch')
            kind = 'LFS_SHA256'
        else:
            expected = field(item, 'blob_id')
            if not isinstance(expected, str) or not re.fullmatch('[0-9a-f]{40}', expected):
                fail('Git_blob_hash_missing')
            h = hashlib.sha1(('blob ' + str(size) + '\0').encode())
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    h.update(block)
            if h.hexdigest() != expected:
                fail('Git_blob_hash_mismatch')
            kind = 'Git_blob_SHA1'
        manifest.append(dict(name=name, bytes=size, sha256=actual,
                             upstream_hash_type=kind, upstream_hash=expected))
    return manifest


def verified_copy(snapshot, manifest, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    expected = {f['name'] for f in manifest}
    if any(p.name not in expected for p in destination.iterdir()):
        fail('unexpected_local_file')
    for item in manifest:
        path = destination / item['name']
        if not path.exists():
            shutil.copyfile(Path(snapshot) / item['name'], path)
        if path.is_symlink() or sha256(path) != item['sha256']:
            fail('local_copy_hash_mismatch')
    return destination


def prepare_teacher(spec, local_data):
    if spec.get('model') != MODEL or spec.get('revision') != REVISION:
        fail('unexpected_model_or_revision')
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi(token=False).model_info(MODEL, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        fail('Hub_revision_mismatch')
    files = selected_files(info.siblings)
    snapshot = Path(snapshot_download(MODEL, revision=REVISION,
        allow_patterns=[field(f, 'rfilename') for f in files], token=False))
    if snapshot.name != REVISION or snapshot.parent.name != 'snapshots':
        fail('snapshot_revision_mismatch')
    manifest = verify_files(snapshot, files)
    destination = Path(local_data) / 'verified_teacher' / REVISION
    destination = verified_copy(snapshot, manifest, destination)
    verified_spec = dict(spec, model=str(destination))
    proof = dict(model=MODEL, revision=REVISION, model_commit=info.sha,
        snapshot_commit=snapshot.name, verified_files=manifest,
        verification='Hub_commit_plus_LFS_SHA256_or_Git_blob_SHA1_then_local_copy_SHA256',
        loaded_from_verified_copy=True, private_config_commit_required=False)
    return verified_spec, proof
