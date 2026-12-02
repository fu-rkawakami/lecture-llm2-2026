"""Colab CPU preparation shared by the two bridge notebooks."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import re

from eval_tools import dataset_runtime as dr
from retrieval_tools.check import read_json, sha_file, write_json


CORPUS_CONFIG = 'eval_sets/es002/build_config.json'
CORPUS_CATALOG = 'eval_sets/es002/set_catalog.json'
CORPUS_CONFIG_SHA = 'c430e4f14a5204162d3e78b06bf8589b7a89916f30b39c47ac59a6f05dd00298'
CORPUS_CATALOG_SHA = '5de19722c977555bd4fbb2af3b2a3e4b49ed626024e5e61ae9d9734d08c22b4f'
MHR_REQUEST = 'encoder_check/mhr003/request.json'
MHR_SHA = '3d76bbfd9f44f26e82e3e6b80b011fb9919726581428bfce2382c88a72d4c655'


def verified(path, expected):
    if sha_file(path) != expected:
        raise ValueError('入力のSHA256が参照記録と一致しません')
    return path


def evaluation_inputs(root):
    request = read_json(verified(root / MHR_REQUEST, MHR_SHA))
    return {key: dict(path=str(root / spec['relative']), sha256=spec['sha256'])
            for key, spec in request['eval_inputs'].items()}


@contextmanager
def open_corpus(root):
    dr.colab_only()
    config = read_json(verified(root / CORPUS_CONFIG, CORPUS_CONFIG_SHA))
    expected = read_json(verified(root / CORPUS_CATALOG, CORPUS_CATALOG_SHA))['corpus']
    corpus = dr.Corpus(config, root)
    try:
        corpus.root.mkdir(parents=True, exist_ok=True)
        with (corpus.root / 'bridge_prepare.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            corpus.prepare()
        for key in ('file_sha256', 'attribution_sha256', 'license_sha256', 'n_chunks'):
            if corpus.identity[key] != expected[key]:
                raise ValueError('配布コーパスが固定版と一致しません')
        yield corpus
    finally:
        corpus.close()


def code_hashes(root, names):
    return {name: sha_file(root / name) for name in names}


@contextmanager
def preparation(output, request, project=None):
    """Serialize writers. A partial run can restart only with the same request."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / 'request.json'
        if path.exists():
            if read_json(path) != request:
                raise ValueError('同じ準備IDの設定か入力が変わりました。別IDを指定してください')
        else:
            if (output / 'result_meta.json').exists() or (output / 'private').exists():
                raise ValueError('準備記録の入力を確認できません')
            write_json(path, request)
        for name, sha in request.get('code_sha256', {}).items():
            relative = Path(name)
            if project is None or relative.is_absolute() or '..' in relative.parts:
                raise ValueError('コードの保存元を確認できません')
            target = output / 'code' / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix + '.tmp')
                temporary.write_bytes((project / relative).read_bytes())
                verified(temporary, sha).replace(target)
            verified(target, sha)
        (output / 'private').mkdir(exist_ok=True)
        yield


def prior_result(output):
    path = output / 'result_meta.json'
    if not path.is_file():
        return None
    record = read_json(path)
    verified(output / 'request.json', record['request_sha256'])
    for name, sha in record['artifacts'].items():
        verified(output / name, sha)
    return read_json(output / 'summary.json')


def finish(output, summary, names):
    write_json(output / 'summary.json', summary)
    record = dict(status='cpu_preparation_complete', request_sha256=sha_file(output / 'request.json'),
                  artifacts=code_hashes(output, ['summary.json', *names]))
    write_json(output / 'result_meta.json', record)
    return summary


def output_dir(root, family, name):
    if not re.fullmatch(r'[a-z][a-z0-9_]{1,47}', name):
        raise ValueError('準備IDは英小文字・数字・アンダースコアで指定してください')
    return Path(root) / family / name
