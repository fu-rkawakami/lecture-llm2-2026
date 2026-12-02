"""Colab CPU専用のrt002_Ruri事前集計。モデルの重み・検索・学習は使わない。"""
from collections import Counter, defaultdict
import ast
import contextlib
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

from eval_tools import datasets as d
from eval_tools import dataset_runtime as dr
from retrieval_tools.check import canonical, digest, read_json, sha_file, write_json
from rerank_tools import feasibility as f


SCHEMA = 1
REPORTS = ('funnel', 'exclusions', 'annotation_events', 'alignment', 'visibility',
           'split_summary', 'cap_comparison', 'feasibility', 'source_coverage')
TOKENIZER = dict(model='cl-nagoya/ruri-v3-reranker-310m', revision='2c23c61a90583f0348880a2ffb2d7fd29e2d14f1')
PACKAGES = ('transformers', 'tokenizers', 'huggingface-hub', 'numpy', 'pyarrow')
STAGE = 'starting'


def phase(output, stage):
    global STAGE
    STAGE = stage
    write_json(output/'worker_status.json', dict(status='running', stage=stage))


def bind_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError('count_conditions_changed_use_new_check_name')
    else:
        write_json(path, value)


def check_inputs(config):
    root = Path(config['project_dir'])
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', config['check_name']):
        raise ValueError('check_name_invalid')
    output = Path(config['output_dir'])
    if output.resolve() != (root/'rerank_count'/config['check_name']).resolve():
        raise ValueError('count_output_directory_invalid')
    if config['tokenizer'] != TOKENIZER or config['max_length'] != 512 or config['seed'] != 42:
        raise ValueError('design_input_conditions_required')
    expected = {'eval_sets/es002/build_config.json', 'eval_sets/es002/source_manifest.json',
                'eval_sets/es002/set_catalog.json', 'eval_sets/es001/set_catalog.json',
                'retrieval_check/rc002_meta.json', 'rerank/rt002_Ruri_design.md'}
    if set(config['metadata_sha256']) != expected:
        raise ValueError('fixed_metadata_set_required')
    for name, sha in config['metadata_sha256'].items():
        if sha_file(root/name) != sha:
            raise ValueError('reference_metadata_hash_mismatch')
    for name, sha in config['code_sha256'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or sha_file(Path(config['code_root'])/name) != sha:
            raise ValueError('frozen_count_code_hash_mismatch')
    required = {'rerank_tools/data_count.py', 'rerank_tools/feasibility.py', 'eval_tools/datasets.py',
                'eval_tools/dataset_runtime.py', 'eval_tools/runtime.py', 'retrieval_tools/check.py'}
    if not required <= set(config['code_sha256']):
        raise ValueError('frozen_count_code_missing')
    if sha_file(__file__) != config['code_sha256']['rerank_tools/data_count.py']:
        raise ValueError('running_count_code_not_frozen')
    return root, output


def acquire_sources(cache, manifest):
    """既存cacheはSHA確認して再利用。評価セットや元manifestを上書きしない。"""
    from huggingface_hub import snapshot_download
    files = {}
    expected_counts = dict(jaquad=30, jsquad=1, tydiqa_primary_ja=12)
    if set(manifest) != set(f.SOURCES):
        raise ValueError('pinned_source_manifest_required')
    for source in f.SOURCES:
        spec = manifest[source]
        names = [name for name in spec['files'] if f.is_train_file(source, name)]
        if len(names) != expected_counts[source] or not re.fullmatch('[a-f0-9]{40}', spec['revision']):
            raise ValueError('train_source_file_set_incomplete')
        if any(not isinstance(spec['files'][n], str) or not re.fullmatch('[a-f0-9]{64}', spec['files'][n]) for n in names):
            raise ValueError('source_file_hash_required')
        directory = cache/'sources'/source
        if source == 'tydiqa_primary_ja':
            missing = [n for n in names if not (directory/n).is_file()]
            if missing:
                snapshot_download(repo_id=spec['repo'], repo_type='dataset', revision=spec['revision'],
                                  allow_patterns=missing, local_dir=str(directory), token=os.environ.get('HF_TOKEN'))
        else:
            for name in names:
                url = 'https://raw.githubusercontent.com/'+spec['repo']+'/'+spec['revision']+'/'+name
                dr.download(url, directory/name, spec['files'][name])
        files[source] = [directory/n for n in sorted(names)]
        for name in names:
            if sha_file(directory/name) != spec['files'][name]:
                raise ValueError('source_file_hash_mismatch')
    return files


def evaluation_registry(root, corpus):
    registry = d.empty_exposure()
    summary = []
    for name, expected in [('es002', 492), ('es001', 0)]:
        directory = root/'eval_sets'/name
        catalog = read_json(directory/'set_catalog.json')
        path = directory/'items.jsonl'
        if catalog['n'] != expected or sha_file(path) != catalog['items_sha256']:
            raise ValueError('frozen_evaluation_items_changed')
        before = registry['rows']
        for row in dr.jsonl(path):
            d.add_exposure(registry, row, corpus.chunks)
        if registry['rows']-before != expected:
            raise ValueError('evaluation_row_count_mismatch')
        summary.append(dict(set=name, rows=expected))
    # 旧743問は評価用splitの選択も既存実装と一致させる。
    legacy = dr.legacy_registry(root, corpus, read_json(root/'retrieval_check/rc002_meta.json'))
    for key in ('questions', 'source_ids', 'positive_articles', 'context_articles'):
        registry[key].update(legacy[key])
    registry['rows'] += legacy['rows']
    registry['complete'] = registry['complete'] and legacy['complete']
    if not registry['complete']:
        raise ValueError('evaluation_exclusions_incomplete')
    summary.append(dict(set='legacy743', rows=legacy['rows']))
    return registry, summary


def load_tokenizer():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER['model'], revision=TOKENIZER['revision'],
                                            use_fast=True, token=os.environ.get('HF_TOKEN'))
    if not tokenizer.is_fast or tokenizer.truncation_side not in ('left', 'right'):
        raise ValueError('fast_tokenizer_offsets_required')
    identity = dict(**TOKENIZER, tokenizer_class=type(tokenizer).__name__,
                    truncation_side=tokenizer.truncation_side,
                    backend_sha256=digest(tokenizer.backend_tokenizer.to_str()))
    return tokenizer, identity


def validate_record(row, item, seed):
    article = d.article_key(item['title'])
    if any(row.get(k) != value for k, value in dict(sid=item['sid'], input_sha256=d.digest(item),
           source=item['source'], article=d.digest(article), split=f.split_article(article, seed)).items()):
        raise ValueError('progress_input_mismatch')
    if (row.get('evidence_grade') not in f.GRADES or type(row.get('gold')) is not int or row['gold'] < 0
            or type(row.get('visible')) is not int or not 0 <= row['visible'] <= row['gold']
            or bool(row['gold']) != (row['evidence_grade'] == 'source_support_full')):
        raise ValueError('progress_alignment_invalid')
    pairs = row.get('pair_counts')
    if (not isinstance(pairs, dict) or set(pairs) != set(f.VISIBILITY)
            or any(type(n) is not int or n < 0 for n in pairs.values())
            or sum(pairs.values()) != row['gold'] or pairs['visible'] != row['visible']):
        raise ValueError('progress_visibility_invalid')


def read_progress(path, items, seed):
    """この集計自身の途中ファイルだけを再開する。不完全な最終行以外は修復しない。"""
    if not path.exists():
        return {}
    result, end = {}, 0
    with path.open('r+b') as stream:
        while True:
            raw = stream.readline()
            if not raw:
                break
            if not raw.endswith(b'\n'):
                stream.seek(end)
                stream.truncate()
                break
            try:
                saved = json.loads(raw)
                row = {k: v for k, v in saved.items() if k != 'sha256'}
                if saved.get('sha256') != digest(row) or row['sid'] not in items or row['sid'] in result:
                    raise ValueError('progress_record_invalid')
                validate_record(row, items[row['sid']], seed)
            except (KeyError, TypeError, json.JSONDecodeError):
                raise ValueError('progress_record_invalid') from None
            result[row['sid']] = row
            end = stream.tell()
    return result


def align_source(source, items, corpus, tokenizer, output, seed):
    path = output/'private'/(source+'_progress.jsonl')
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = read_progress(path, {r['sid']: r for r in items}, seed)
    by_article = defaultdict(list)
    for item in items:
        by_article[d.article_key(item['title'])].append(item)
    rows = []
    with path.open('ab') as stream:
        for index, article in enumerate(sorted(by_article), 1):
            group = by_article[article]
            pending = [r for r in group if r['sid'] not in saved]
            documents = corpus.article(group[0]['title']) if pending else []
            if pending and not documents:
                raise ValueError('aligned_article_missing')
            for item in group:
                if item['sid'] in saved:
                    rows.append(saved[item['sid']])
                    continue
                aligned = d.align(item, documents)
                gold = set(aligned['gold_chunk_ids'])
                visibility = (f.positive_visibility(tokenizer, item, [c for c in documents if c['chunk_id'] in gold])
                              if gold else dict.fromkeys(f.VISIBILITY, 0))
                row = f.record(item, aligned, visibility, seed)
                validate_record(row, item, seed)
                stream.write(canonical(dict(row, sha256=digest(row)))+b'\n')
                rows.append(row)
            # 記事単位で確実に保存。同じCHECK_NAMEなら確定行を再計算しない。
            if pending:
                stream.flush()
                os.fsync(stream.fileno())
            if index % 25 == 0 or index == len(by_article):
                print('[count]', source, 'articles', index, '/', len(by_article), 'questions', len(rows), flush=True)
    return rows


def run(config):
    dr.colab_only()
    root, output = check_inputs(config)
    output.mkdir(parents=True, exist_ok=True)
    bind_json(output/'count_key.json', dict(schema=SCHEMA, config=config))
    started = time.monotonic()
    phase(output, 'acquiring_sources')
    build = read_json(root/'eval_sets/es002/build_config.json')
    manifest = read_json(root/'eval_sets/es002/source_manifest.json')
    files = acquire_sources(Path(config['source_cache_dir']), copy.deepcopy(manifest))
    corpus_config = {name: build[name] for name in ('hf_repo', 'hf_revision', 'n_chunks', 'n_chunk_files', 'offsets_sha256')}
    corpus_config['local_data'] = config['local_data']
    phase(output, 'preparing_corpus')
    corpus = dr.Corpus(corpus_config, output)
    with contextlib.closing(corpus):
        corpus.prepare()
        phase(output, 'registering_evaluation_exclusions')
        registry, registry_summary = evaluation_registry(root, corpus)
        article_counts = dict(corpus.db.execute('SELECT title_key,COUNT(DISTINCT title) FROM chunks GROUP BY title_key'))
        funnel, exclusions, alignment = f.Ledger(), f.Ledger(), f.Ledger()
        items, annotation_events, coverage = [], [], []
        for source in f.SOURCES:
            phase(output, 'parsing_'+source)
            counts = Counter()
            parsed = dr.source_rows(files[source], source, manifest, counts)
            kept = f.collect_source(source, parsed, article_counts, registry, funnel, exclusions)
            items.extend(kept)
            annotation_events.extend(dict(source=source, event=k, count=v) for k, v in sorted(counts.items()))
            coverage.append(dict(source=source, split='train', files=len(files[source]),
                expected_files=sum(f.is_train_file(source, n) for n in manifest[source]['files']),
                valid_annotation_questions=funnel.counts[source, 'valid_annotation'],
                after_evaluation_exclusions=len(kept), candidate_cap='none', coverage='all_pinned_train_files'))
        phase(output, 'deduplicating')
        items = f.deduplicate(items, exclusions, config['seed'])
        for item in items:
            funnel.add(item['source'], 'unique_consistent', d.article_key(item['title']))
        phase(output, 'loading_tokenizer_only')
        tokenizer, tokenizer_identity = load_tokenizer()
        runtime = dict(device='cpu', tokenizer=tokenizer_identity,
                       packages={name: importlib.metadata.version(name) for name in PACKAGES})
        bind_json(output/'runtime_identity.json', runtime)
        records = []
        for source in f.SOURCES:
            phase(output, 'aligning_'+source)
            records += align_source(source, [r for r in items if r['source'] == source], corpus, tokenizer, output, config['seed'])
        if len(records) != len(items):
            raise ValueError('count_record_total_mismatch')
        by_sid = {r['sid']: r for r in items}
        for row in records:
            article = d.article_key(by_sid[row['sid']]['title'])
            alignment.add(row['source'], row['evidence_grade'], article)
            if row['gold']:
                funnel.add(row['source'], 'full_support', article)
            if row['visible']:
                funnel.add(row['source'], 'visible_support', article)
        aggregate = f.reports(records, config['seed'])
        aggregate.update(funnel=funnel.rows(f.STAGES), exclusions=exclusions.rows(sorted({stage for _, stage in exclusions.counts})),
                         annotation_events=annotation_events, alignment=alignment.rows(f.GRADES), source_coverage=coverage)
        phase(output, 'saving_aggregates')
        for name, rows in aggregate.items():
            # 0件の出典もfunnel等に明記。イベント表が空でもヘッダーは残す。
            fields = (list(rows[0]) if rows else ['source', 'stage', 'questions', 'articles']
                      if name in ('funnel', 'exclusions', 'alignment') else ['source', 'event', 'count'])
            dr.csv_out(output/(name+'.csv'), rows, fields)
        meta = dict(schema=SCHEMA, status='complete', check_name=config['check_name'], purpose='counts_only_no_training',
            coverage='all_pinned_train_files_no_candidate_cap', records=len(records), seed=config['seed'],
            evaluation_sets=registry_summary,
            exclusion_policy='evaluation_question_source_id_positive_article_only_no_past_model_history_exclusion',
            corpus=dict(revision=build['hf_revision'], n_chunks=build['n_chunks'], offsets_sha256=build['offsets_sha256'],
                        files_sha256=digest(corpus.identity['file_sha256'])),
            runtime=runtime, request_sha256=digest(config), elapsed_seconds=round(time.monotonic()-started, 2),
            report_sha256={name+'.csv': sha_file(output/(name+'.csv')) for name in REPORTS},
            decisions=[r for r in aggregate['feasibility'] if r['metric'] == 'decision'],
            mining_not_measured=['retrieval_recall', 'hard_same_article', 'easy', 'eligible_negatives', 'D_same_actual'])
        write_json(output/'count_meta.json', meta)
        write_json(output/'worker_status.json', dict(status='complete', stage='complete'))
        return meta


def safe_error(error):
    """raiseに直書きしたメッセージだけ表示可。それ以外の例外本文は公開しない。"""
    literals = set()
    for module in (f, dr, d, sys.modules[__name__]):
        for node in ast.walk(ast.parse(Path(module.__file__).read_text(encoding='utf-8'))):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args:
                arg = node.exc.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    literals.add(arg.value)
    message = str(error)
    return dict(status='failed', stage=STAGE, error_type=type(error).__name__,
                code=message if message in literals else 'worker_failed_private_details_hidden')


def main():
    output = None
    try:
        config = read_json(sys.argv[1])
        # 設定が壊れても既存のモデル／評価フォルダへstatusを書かない。
        expected = Path(config['project_dir'])/'rerank_count'/config['check_name']
        if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', config['check_name']) and Path(config['output_dir']).resolve() == expected.resolve():
            output = expected
            output.mkdir(parents=True, exist_ok=True)
        run(config)
    except Exception as error:
        traceback.print_exc()  # 子プロセスのprivateログ。ノートの出力へ転記しない。
        if output is not None:
            write_json(output/'worker_status.json', safe_error(error))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
