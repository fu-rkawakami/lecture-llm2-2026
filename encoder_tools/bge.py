"""BGE用の設定・検証・保存。モデルや実QAをimport時に読まない。"""
import ast
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import unicodedata

BGE_MODEL = 'BAAI/bge-m3'
BGE_REVISION = '5617a9f61b028005a4858fdac845db406aefb181'
ED002_SHA256 = '7c350d6b2635026537fad7db1dd148706bd5d9d2c7ef9ae5a810999811ca80a9'
LORA_TARGETS = r'(?:roberta\.)?encoder\.layer\.\d+\.(?:attention\.(?:self\.(?:query|key|value)|output\.dense)|intermediate\.dense|output\.dense)'
TRAIN_DEFAULTS = dict(neg_per_question=4, neg_pool=30, query_batch=16, temperature=0.05,
    learning_rate=1e-4, epochs=1, warmup_fraction=0.1, max_grad_norm=1.0,
    lora_r=16, lora_alpha=32, lora_dropout=0.05, seed=42,
    query_max_length=128, doc_max_length=512, eval_candidates=50,
    forward_batch=8, eval_batch=16, checkpoint_every=25, log_every=20)


def require_colab():
    try:
        found = importlib.util.find_spec('google.colab')
    except (ImportError, ModuleNotFoundError, ValueError):
        found = None
    if found is None:
        raise RuntimeError('実データの処理・学習・索引作成・アップロードはGoogle Colabで実行してください')


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4 << 20), b''):
            h.update(part)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                              allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def normalized(text):
    strip = set('「」『』()[]{}【】〔〕〈〉《》\"\'“”‘’。、・,!?')
    text = unicodedata.normalize('NFKC', text or '').lower()
    return ''.join(c for c in text if not c.isspace() and c not in strip).rstrip('.')


def contains_answer(document, answer):
    # ed002作成時と同じく、記事名と本文を別々に照合する。境界をまたいだ偽一致を作らない。
    title,_,body = document.partition('\n')
    gold = normalized(answer)
    return bool(gold) and (gold in normalized(title) or gold in normalized(body))


def options(config):
    unknown = set(config.get('train_options', {})) - TRAIN_DEFAULTS.keys()
    if unknown:
        raise ValueError('未知の学習設定があります')
    result = dict(TRAIN_DEFAULTS, **config.get('train_options', {}))
    integers = set(TRAIN_DEFAULTS) - {'temperature','learning_rate','warmup_fraction','max_grad_norm','lora_dropout'}
    if any(type(result[k]) is not int or result[k] < (0 if k == 'seed' else 1) for k in integers):
        raise ValueError('件数・長さ・更新間隔は正の整数、seedは0以上にしてください')
    if any(type(result[k]) not in (int, float) or not math.isfinite(result[k])
           or result[k] <= 0 for k in ('temperature','learning_rate','max_grad_norm')):
        raise ValueError('温度・学習率・勾配上限は正の有限数にしてください')
    if any(type(result[k]) not in (int,float) or not math.isfinite(result[k]) or not 0 <= result[k] < 1
           for k in ('warmup_fraction','lora_dropout')):
        raise ValueError('warmup・dropoutは0以上1未満にしてください')
    if result['neg_per_question'] > result['neg_pool']:
        raise ValueError('負例数は負例候補の上限以下にしてください')
    if max(result['query_max_length'],result['doc_max_length']) > 8192:
        raise ValueError('BGE-M3の入力上限は8192トークン以下にしてください')
    return result


def locations(config):
    name = config['train_name']
    if not re.fullmatch(r'et\d{3}-bge(?:-[a-z0-9]+)*', name):
        raise ValueError('BGEの学習名はet002-bgeなどにしてください。既存のet002は使いません')
    project = Path(config['project_dir'])
    root = project / 'encoder' / name
    return dict(project=project, root=root, model=root/'model', index=root/'index',
                train_meta=root/'train_meta.json', checkpoint=root/'checkpoint.pt')


def baseline_settings(path):
    # 設定の定数とEncoder定義だけを抽出する。公式問題の読込セルは実行しない。
    nb = read_json(path)
    cells = [''.join(c.get('source', [])) for c in nb['cells'] if c.get('cell_type') == 'code']
    selected = [s for s in cells if s.startswith('# [step1.1')]
    encoder = [s for s in cells if s.startswith('# [step3.2')]
    if len(selected) != 1 or len(encoder) != 1:
        raise ValueError('配布baselineの設定またはEncoderを一意に特定できません')
    settings = {}
    for node in ast.parse(selected[0]).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('HF_REPO', 'HF_REVISION'):
                settings[node.targets[0].id] = ast.literal_eval(node.value)
    if set(settings) != {'HF_REPO','HF_REVISION'}:
        raise ValueError('配布コーパスの取得元を特定できません')
    definitions = [n for n in ast.parse(encoder[0]).body
                   if isinstance(n, (ast.FunctionDef,ast.ClassDef)) and n.name in ('Encoder','pick_device','free_gpu')]
    if {n.name for n in definitions} != {'Encoder','pick_device','free_gpu'}:
        raise ValueError('配布Encoderの定義が不足しています')
    settings['encoder_source'] = ast.unparse(ast.Module(body=definitions, type_ignores=[]))
    settings['encoder_source_sha256'] = digest(settings['encoder_source'])
    return settings


def validate_examples(rows, n_chunks):
    train, val, sids, seen = [], [], set(), {'train':set(), 'val':set()}
    for ex in rows:
        if not isinstance(ex,dict) or ex.get('split') not in ('train','val'):
            raise ValueError('学習データの分割が不正です')
        if not isinstance(ex.get('sid'),str) or ex['sid'] in sids:
            raise ValueError('学習データのIDが欠落または重複しています')
        sids.add(ex['sid'])
        if ex.get('src') not in ('jsquad','autowiki') or not all(isinstance(ex.get(k),str) and ex[k].strip()
                                                             for k in ('question','answer','title')):
            raise ValueError('学習データの出典または文字列が不正です')
        candidates = ex.get('candidates')
        if not isinstance(candidates,list) or not candidates or len(set(candidates)) != len(candidates):
            raise ValueError('負例候補が空または重複しています')
        if any(type(cid) is not int or not 0 <= cid < n_chunks for cid in [ex.get('positive'),*candidates]):
            raise ValueError('学習用chunk_idが配布チャンクの範囲外です')
        if ex['positive'] in candidates or type(ex.get('base_in_pool')) is not bool:
            raise ValueError('正例が負例に混入、または元の候補到達記録がありません')
        key = normalized(ex['question'])
        if not key or key in seen[ex['split']]:
            raise ValueError('同じ分割内で質問が空または重複しています')
        seen[ex['split']].add(key)
        (train if ex['split'] == 'train' else val).append(ex)
    if not train or not val or seen['train'] & seen['val']:
        raise ValueError('学習・検証が空、または質問が両方に重複しています')
    return train, val


def load_reference_data(config, n_chunks):
    project = locations(config)['project']
    path = project/'encoder/ed002_data.jsonl'
    meta_path = project/'encoder/ed002_data_meta.json'
    reference = read_json(project/'encoder/et002/train_meta.json')
    meta = read_json(meta_path)
    actual_sha = sha_file(path)
    if actual_sha != ED002_SHA256 or reference.get('data_sha256') != actual_sha:
        raise ValueError('ed002がet002学習時と違う版です。既存データを上書きしないでください')
    if (reference.get('data_name'), meta.get('data_name')) != ('ed002','ed002'):
        raise ValueError('比較元がed002ではありません')
    if meta.get('search',{}).get('retrievers') != ['bm25','ruri']:
        raise ValueError('ed002の負例採掘元が想定と異なります')
    with path.open(encoding='utf-8') as f:
        train,val = validate_examples([json.loads(line) for line in f if line.strip()], n_chunks)
    if (len(train),len(val)) != (reference.get('n_train'),reference.get('n_val')):
        raise ValueError('ed002とet002の学習・検証件数が一致しません')
    info = dict(data_name='ed002', data_path=str(path), data_sha256=actual_sha,
                data_meta_sha256=sha_file(meta_path), reference_train='et002',
                reference_meta_sha256=sha_file(project/'encoder/et002/train_meta.json'),
                n_train=len(train), n_val=len(val), negative_mining=meta['search'],
                sources=meta['sources'], original_config=reference['config'])
    return train,val,info


def pooling_spec(model, max_length=512, revision=None):
    return dict(model=str(model), revision=revision, query_prefix='', pooling='cls',
                normalize=True, max_length=max_length, trust_remote_code=False)


def model_manifest(folder):
    root = Path(folder)
    return [dict(name=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=sha_file(p))
            for p in sorted(root.rglob('*')) if p.is_file()
            and not any(part.startswith('.') for part in p.relative_to(root).parts)]


def repo_name(user, train_name, kind):
    return user + '/' + ('bge-m3-rag-' if kind == 'model' else 'rag-index-') + train_name


def validate_repo(repo, train_name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*', repo):
        raise ValueError('Hugging Faceの保存先はユーザー名/リポジトリ名にしてください')
    if not repo.rsplit('/',1)[1].endswith('-' + train_name) or 'bge' not in repo.rsplit('/',1)[1]:
        raise ValueError('既存のRuri用リポジトリを使わず、末尾が-'+train_name+'のBGE用保存先にしてください')
    return repo


def source_counts(train, val):
    return [dict(split=s, source=src, n=n) for (s,src),n in sorted(Counter(
        (split,ex['src']) for split,rows in (('train',train),('val',val)) for ex in rows).items())]
