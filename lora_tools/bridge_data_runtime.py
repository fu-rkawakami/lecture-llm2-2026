"""Colab CPU entry point for the lt005/rt003 shared parent pool."""
from collections import Counter, defaultdict
from pathlib import Path
import os
import re
import subprocess
import sys
import time

from eval_tools import bridge_prep_runtime as prep
from eval_tools import dataset_runtime as dr
from lora_tools import bridge_data as bridge
from retrieval_tools import check

REPO = 'cl-nagoya/auto-wiki-qa'
REVISION = '672dd0d496352282b4064e944a16e00315b796a8'
SHARDS = tuple('data/train-%05d-of-00004.parquet' % i for i in range(4))
VAL_INPUTS = {
    'ed002': ('encoder/ed002_data.jsonl', '7c350d6b2635026537fad7db1dd148706bd5d9d2c7ef9ae5a810999811ca80a9', 300),
    'wd002': ('rewrite/wd002_data.jsonl', 'facfebcdff9e38a4dbf0f6872b938b2db52994eed30c12c042c951e51c14776c', 175),
}
CODE = ('lora_tools/bridge_data.py', 'lora_tools/bridge_data_runtime.py', 'eval_tools/bridge_prep_runtime.py',
        'eval_tools/dataset_runtime.py', 'eval_tools/datasets.py', 'eval_tools/runtime.py', 'retrieval_tools/check.py',
        'rewrite_tools/core.py', 'rewrite_tools/rules.py', 'encoder_tools/multihop_check_core.py')


def register_holdouts(root, corpus, eval_inputs, catalog):
    reg = bridge.Protection()
    selected = {r['sid'] for r in check.load_items(eval_inputs, len(corpus.offsets), check.EXPECTED_COUNTS)}
    counts = Counter()
    for spec in eval_inputs.values():
        for row in check.read_json(spec['path']):
            if row['sid'] in selected:
                reg.register(row, corpus.chunks, 'legacy743')
                counts['legacy743'] += 1
    path = prep.verified(root / 'eval_sets/es002/items.jsonl', catalog['items_sha256'])
    for row in dr.jsonl(path):
        reg.register(row, corpus.chunks, 'es002')
        counts['es002'] += 1
    for name, (relative, expected, _) in VAL_INPUTS.items():
        for row in dr.jsonl(prep.verified(root / relative, expected)):
            if row.get('split') == 'val':
                reg.register(row, corpus.chunks, name)
                counts[name] += 1
    expected_rows = dict(legacy743=743, es002=492, **{k: v[2] for k, v in VAL_INPUTS.items()})
    if counts != expected_rows:
        raise ValueError('保護した質問の母数が参照記録と一致しません')
    return reg, counts


def source_files():
    from huggingface_hub import hf_hub_download
    return {Path(name).name: Path(hf_hub_download(repo_id=REPO, repo_type='dataset', revision=REVISION,
            filename=name, token=os.environ.get('HF_TOKEN'))) for name in SHARDS}


def enrich_source_questions(files, protected):
    """Recover Q1/Q2 even for older validation records that only kept their AutoWiki row IDs."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    needed = defaultdict(set)
    for source_id in protected.sources:
        if re.fullmatch(r'train-\d{5}-of-00004\.parquet:\d+', source_id):
            name, index = source_id.rsplit(':', 1)
            needed[name].add(int(index))
    for name, indices in needed.items():
        parquet = pq.ParquetFile(files[name])
        start = 0
        for group in range(parquet.num_row_groups):
            end = start + parquet.metadata.row_group(group).num_rows
            selected = sorted(i for i in indices if start <= i < end)
            if selected:
                table = parquet.read_row_group(group, columns=['query', 'title'])
                for r in table.take(pa.array([i - start for i in selected])).to_pylist():
                    if not r['query'] or not r['title']:
                        raise ValueError('保護対象の元QAを復元できません')
                    protected.questions.add(bridge.text.normalize_answer(r['query']))
                    protected.articles.update(bridge.aliases(r['title']))
                indices.difference_update(selected)
            start = end
        if indices:
            raise ValueError('保護対象の元QA行が固定シャードにありません')


def source_rows(files):
    import pyarrow.parquet as pq
    for name, path in files.items():
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=['title', 'query', 'answer', 'text']):
            for index, row in enumerate(batch.to_pylist(), offset):
                yield dict(row, src_id=f'{name}:{index}')
            offset += batch.num_rows


def run(project, name='ld005_prep'):
    dr.colab_only()
    root = Path(project)
    output = prep.output_dir(root, 'lora', name)
    eval_inputs = prep.evaluation_inputs(root)
    catalog = check.read_json(prep.verified(root / prep.CORPUS_CATALOG, prep.CORPUS_CATALOG_SHA))
    request = dict(stage='candidate_preparation', source=dict(repo=REPO, revision=REVISION, files=list(SHARDS)),
        protection=dict(legacy={k: v['sha256'] for k, v in eval_inputs.items()}, es002=catalog['items_sha256'],
                        **{k: v[1] for k, v in VAL_INPUTS.items()}),
        corpus_config_sha256=prep.CORPUS_CONFIG_SHA, catalog_sha256=prep.CORPUS_CATALOG_SHA,
        code_sha256=prep.code_hashes(root, CODE), seed=bridge.SEED, pair_tries_per_alignment=bridge.PAIR_TRIES,
        max_per_role=bridge.LIMIT_PER_ROLE, first_pool_by_X_membership=True, prefer_corpus_A_B=True,
        split_percent=[80, 10, 10], cost_pilot_train_max_per_kind=16,
        official_questions_used=False, retrieval=False, training=False)
    with prep.preparation(output, request, root):
        saved = prep.prior_result(output)
        if saved is not None:
            return saved
        started = time.monotonic()
        with prep.open_corpus(root) as corpus:
            protected, protected_counts = register_holdouts(root, corpus, eval_inputs, catalog)
            files = source_files()
            enrich_source_questions(files, protected)
            titles = (r[0] for r in corpus.db.execute('SELECT DISTINCT title FROM chunks'))
            rows, counts = bridge.build_parents(source_rows(files), titles, corpus.article, protected)
        pilot = bridge.split_and_pilot(rows)
        private = output / 'private'
        dr.write_jsonl(private / 'parents.jsonl', rows)
        dr.write_jsonl(private / 'pilot_queries.jsonl', pilot)
        check.write_json(private / 'document_holdout.json',
                         dict(chunks=sorted(protected.chunks), articles=sorted(protected.articles)))
        by_kind = Counter(r['kind'] for r in rows)
        splits = Counter((r['kind'], r['split']) for r in rows)
        both = sum(bool(r['a_ids']) for r in rows if r['kind'] == 'bridge')
        summary = dict(protected_rows=dict(protected_counts),
            protected_unique=dict(questions=len(protected.questions), source_ids=len(protected.sources),
                                  article_keys=len(protected.articles), chunk_ids=len(protected.chunks)),
            source_sha256={n: check.sha_file(f) for n, f in files.items()}, funnel=dict(counts),
            bridge_parents=by_kind['bridge'], single_parents=by_kind['single'],
            bridge_with_corpus_A_and_B=both, bridge_source_anchor_candidates_only=by_kind['bridge'] - both,
            bridge_X_outside_corpus=sum(not r['x_in_corpus'] for r in rows if r['kind'] == 'bridge'),
            component_count=len({r['component'] for r in rows}),
            by_split={k: {s: splits[k, s] for s in ('train', 'dev', 'confirm')} for k in ('bridge', 'single')},
            pilot_queries=len(pilot), actual_anchor_R=None, usable_source_anchor_S=None,
            training_documents_protection_verified=False, pilot_cost_measured=False,
            training_started=False, cpu_seconds=round(time.monotonic() - started, 2))
        return prep.finish(output, summary, ['private/parents.jsonl', 'private/pilot_queries.jsonl',
                                            'private/document_holdout.json'])


def run_search_pilot(project, name='ld005_prep', attempt='pilot01'):
    """First cost measurement. Use a dedicated interpreter for the frozen retrieval code."""
    from rerank_tools import teacher_check
    dr.colab_only()
    root = Path(project)
    data = prep.output_dir(root, 'lora', name)
    summary = prep.prior_result(data)
    if summary is None or not summary['pilot_queries']:
        raise ValueError('検索に渡せるtrain親がありません。CPU準備の集計を確認してください')
    ja = check.read_json(prep.verified(root / teacher_check.JE027 / 'request.json', teacher_check.JE027_SHA))
    prep.verified(root / ja['parent_request'], prep.MHR_SHA)
    frozen = Path(ja['code_root'])
    for rel, sha in ja['code_sha256'].items():
        prep.verified(frozen / rel, sha)
    parent_code = check.read_json(data / 'request.json')['code_sha256']
    for rel in ('lora_tools/bridge_data.py', 'rewrite_tools/core.py', 'rewrite_tools/rules.py'):
        prep.verified(data / 'code' / rel, parent_code[rel])
    out = prep.output_dir(data, 'search_pilots', attempt)
    worker = root / 'lora_tools/bridge_search_pilot.py'
    request = dict(parent_preparation_sha256=check.sha_file(data / 'result_meta.json'),
        je027_request_sha256=teacher_check.JE027_SHA,
        code_sha256=prep.code_hashes(root, ['lora_tools/bridge_search_pilot.py', 'lora_tools/bridge_data_runtime.py']),
        gpu='L4', max_parents=32, scope='all_D27', training=False, answer_generation=False)
    with prep.preparation(out, request, root):
        saved = prep.prior_result(out)
        if saved is not None:
            return saved
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (frozen, data / 'code', out / 'code', root))))
        with (out / 'private/worker.log').open('ab') as log:
            proc = subprocess.run([sys.executable, '-B', str(out / 'code' / worker.relative_to(root)), str(data), str(out)],
                cwd=frozen, env=env, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError('検索パイロットを完了できませんでした。実行環境とprivate/worker.logを確認してください')
        measured = check.read_json(out / 'retrieval_measurements.json')
        return prep.finish(out, measured, ['retrieval_measurements.json', 'environment.json', 'private/pilot_orders.json'])
