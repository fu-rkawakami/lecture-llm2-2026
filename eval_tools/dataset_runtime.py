"""許可されたQAの取得・配布コーパス照合。実行入口はGoogle Colab専用。

QA内容をprintしない。入力を修復せず、共有するのは件数・版・ハッシュだけ。
"""
from collections import Counter, defaultdict
from contextlib import closing
import ast
import csv
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from urllib.request import Request, urlopen

from eval_tools import datasets as d
from eval_tools.runtime import load_offsets
from retrieval_tools.check import read_json, sha_file, write_json, load_items


HISTORY = ('encoder/et002', 'encoder/et003', 'lora/lt001', 'lora/lt002', 'lora/lt003',
           'lora/lt004', 'rewrite/wt001', 'rewrite/wt002', 'rewrite/wt004', 'rerank/rt001')


def colab_only():
    try:
        found = importlib.util.find_spec('google.colab')
    except ModuleNotFoundError:
        found = None
    if found is None:
        raise RuntimeError('実QAの取得・照合・評価はGoogle Colabで実行する')


def jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            try:
                value = json.loads(line)
            except (ValueError, UnicodeError):
                raise ValueError('input_jsonl_invalid_no_repair') from None
            if not isinstance(value, dict):
                raise ValueError('input_row_not_object')
            yield value


def write_jsonl(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True)+'\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def csv_out(path, rows, fields):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def safe_failure(error):
    """自分のコードの定数エラーだけを共有。第三者例外の原文は出さない。"""
    literals = set()
    for name in ('datasets.py','dataset_runtime.py','newsets.py'):
        for node in ast.walk(ast.parse((Path(__file__).parent/name).read_text())):
            if (isinstance(node,ast.Raise) and isinstance(node.exc,ast.Call) and node.exc.args
                    and isinstance(node.exc.args[0],ast.Constant) and isinstance(node.exc.args[0].value,str)):
                literals.add(node.exc.args[0].value)
    message = str(error)
    return dict(status='failed',error_class=type(error).__name__,
                code=message if message in literals else 'unclassified_private_details_not_shared')


def fetch_json(url):
    try:
        with urlopen(Request(url, headers={'User-Agent': 'allowed-qa-evaluation'}), timeout=60) as r:
            return json.load(r)
    except Exception as e:
        raise RuntimeError('source_metadata_request_failed_'+type(e).__name__) from None


def download(url, path, expected=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        actual = sha_file(path)
        if expected and actual != expected:
            raise ValueError('cached_source_hash_mismatch')
        if expected:
            return actual
    tmp = path.with_suffix(path.suffix+'.download')
    try:
        with urlopen(Request(url, headers={'User-Agent': 'allowed-qa-evaluation'}), timeout=60) as r, tmp.open('wb') as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        actual = sha_file(tmp)
        if expected and actual != expected:
            raise ValueError('downloaded_source_hash_mismatch')
        tmp.replace(path)
        return actual
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError('source_download_failed_'+type(e).__name__) from None


def acquire_github(name, repo, cache, manifest):
    saved = manifest.get(name)
    if saved is None:
        root = 'https://api.github.com/repos/'+repo
        info = fetch_json(root)
        commit = fetch_json(root+'/commits/'+info['default_branch'])['sha']
        if not re.fullmatch('[a-f0-9]{40}', commit):
            raise ValueError('source_revision_invalid')
        tree = fetch_json(root+'/git/trees/'+commit+'?recursive=1')
        if tree.get('truncated'):
            raise ValueError('source_file_tree_truncated')
        if name == 'jsquad':
            names = ['datasets/jsquad-v1.3/train-v1.3.json']
        else:
            # 指定repoのデータJSONだけ。全34ファイルを列挙してからダウンロードする。
            names = sorted(x['path'] for x in tree['tree'] if x['type'] == 'blob'
                           and x['path'].endswith('.json')
                           and re.search(r'(train|dev)', x['path'], re.I))
            if len(names) != 34:
                raise ValueError('jaquad_expected_34_source_files_check_metadata')
        available = {x['path'] for x in tree['tree'] if x['type'] == 'blob'}
        if not set(names) <= available:
            raise ValueError('designated_source_file_missing')
        saved = dict(repo=repo, revision=commit, files={n: None for n in names},
                     license='CC-BY-SA-4.0' if name == 'jsquad' else 'CC-BY-SA-3.0-Unported',
                     official_url='https://github.com/'+repo)
        manifest[name] = saved
        write_json(cache/'source_manifest.json', manifest)
    files = []
    for name_in_repo, expected in saved['files'].items():
        p = cache/'sources'/name/name_in_repo
        url = 'https://raw.githubusercontent.com/'+repo+'/'+saved['revision']+'/'+name_in_repo
        saved['files'][name_in_repo] = download(url, p, expected)
        files.append(p)
        write_json(cache/'source_manifest.json', manifest)
    return files


def acquire_tydi(cache, manifest, token):
    from huggingface_hub import HfApi, snapshot_download
    name, repo = 'tydiqa_primary_ja', 'google-research-datasets/tydiqa'
    saved = manifest.get(name)
    api = HfApi()
    if saved is None:
        info = api.dataset_info(repo, revision='main', token=token)
        files = sorted(s.rfilename for s in info.siblings
                       if re.fullmatch(r'primary_task/(train|validation)-\d+-of-\d+\.parquet', s.rfilename))
        for split in ('train','validation'):
            parts = [re.fullmatch(r'primary_task/'+split+r'-(\d+)-of-(\d+)\.parquet', f) for f in files]
            parts = [m for m in parts if m]
            totals = {int(m[2]) for m in parts}
            if (len(totals) != 1 or {int(m[1]) for m in parts} != set(range(next(iter(totals))))):
                raise ValueError('tydi_primary_shard_set_incomplete')
        saved = dict(repo=repo, revision=info.sha, files={n: None for n in files},
                     official_url='https://huggingface.co/datasets/'+repo, license='Apache-2.0')
        manifest[name] = saved
        write_json(cache/'source_manifest.json', manifest)
    directory = cache/'sources'/name
    try:
        snapshot_download(repo_id=repo, repo_type='dataset', revision=saved['revision'],
                          allow_patterns=list(saved['files']), local_dir=str(directory), token=token)
    except Exception as e:
        raise RuntimeError('tydi_download_failed_'+type(e).__name__) from None
    files = []
    for name_in_repo, expected in saved['files'].items():
        p = directory/name_in_repo
        actual = sha_file(p)
        if expected and expected != actual:
            raise ValueError('tydi_shard_hash_mismatch')
        saved['files'][name_in_repo] = actual
        files.append(p)
    write_json(cache/'source_manifest.json', manifest)
    return files


class Corpus:
    def __init__(self, config, output):
        self.config, self.output = config, output
        self.root = Path(config['local_data'])
        self.handles, self.cache = {}, {}

    def prepare(self):
        from huggingface_hub import HfApi, snapshot_download
        c = self.config
        token = os.environ.get('HF_TOKEN')
        if not token:
            raise RuntimeError('HF_READ_TOKENをColab Secretsから設定する')
        info = HfApi().dataset_info(c['hf_repo'], revision=c['hf_revision'], token=token)
        if info.sha != c['hf_revision']:
            raise ValueError('corpus_revision_mismatch')
        names = sorted(s.rfilename for s in info.siblings
                       if re.fullmatch(r'data/chunks/chunks-\d+\.jsonl', s.rfilename))
        if len(names) != c['n_chunk_files']:
            raise ValueError('corpus_file_count_mismatch')
        patterns = names+['index/chunk_offsets.npy', 'data/ATTRIBUTION.jsonl', 'data/LICENSE.md']
        try:
            snapshot_download(repo_id=c['hf_repo'], repo_type='dataset', revision=c['hf_revision'],
                              allow_patterns=patterns, local_dir=str(self.root), token=token)
        except Exception as e:
            raise RuntimeError('corpus_download_failed_'+type(e).__name__) from None
        self.files = [self.root/n for n in names]
        self.offsets = load_offsets(self.root/'index/chunk_offsets.npy', len(self.files))
        offset_sha = sha_file(self.root/'index/chunk_offsets.npy')
        if len(self.offsets) != c['n_chunks'] or offset_sha != c['offsets_sha256']:
            raise ValueError('corpus_offsets_mismatch')
        index_path = self.root/'eval_article_index.sqlite'
        index_meta = self.root/'eval_article_index_meta.json'
        key = dict(revision=c['hf_revision'], offsets_sha256=offset_sha, files=names,
                   schema=1, normalizer_sha256=sha_file(Path(d.__file__)))
        if not index_path.exists() or not index_meta.exists() or read_json(index_meta).get('key') != key:
            tmp = index_path.with_suffix('.sqlite.tmp')
            tmp.unlink(missing_ok=True)
            db = sqlite3.connect(tmp)
            db.execute('CREATE TABLE chunks (cid INTEGER PRIMARY KEY, title TEXT NOT NULL, title_key TEXT NOT NULL)')
            hashes, count, batch = {}, 0, []
            for number, path in enumerate(self.files, 1):
                h = hashlib.sha256()
                with path.open('rb') as f:
                    for raw in f:
                        h.update(raw)
                        try:
                            row = json.loads(raw)
                        except ValueError:
                            raise ValueError('corpus_json_invalid') from None
                        cid, title = row.get('chunk_id'), row.get('title')
                        if type(cid) is not int or cid != count or not isinstance(title, str):
                            raise ValueError('corpus_id_or_title_invalid')
                        batch.append((cid, title, d.article_key(title)))
                        count += 1
                        if len(batch) >= 10000:
                            db.executemany('INSERT INTO chunks VALUES (?,?,?)', batch)
                            batch.clear()
                hashes[names[number-1]] = h.hexdigest()
                if number % 50 == 0 or number == len(self.files):
                    print('[corpus] article index', number, '/', len(self.files))
            db.executemany('INSERT INTO chunks VALUES (?,?,?)', batch)
            if count != c['n_chunks']:
                raise ValueError('corpus_total_count_mismatch')
            db.execute('CREATE INDEX article_lookup ON chunks(title_key)')
            db.commit()
            db.close()
            tmp.replace(index_path)
            write_json(index_meta, dict(key=key, file_sha256=hashes, n_chunks=count))
        else:
            saved = read_json(index_meta)
            for name, expected in saved['file_sha256'].items():
                if sha_file(self.root/name) != expected:
                    raise ValueError('cached_corpus_file_hash_mismatch')
        self.db = sqlite3.connect(index_path)
        self.identity = read_json(index_meta)
        self.identity['attribution_sha256'] = sha_file(self.root/'data/ATTRIBUTION.jsonl')
        self.identity['license_sha256'] = sha_file(self.root/'data/LICENSE.md')

    def article(self, title):
        rows = self.db.execute('SELECT cid,title FROM chunks WHERE title_key=? ORDER BY cid',
                               (d.article_key(title),)).fetchall()
        if len({r[1] for r in rows}) > 1:
            return None
        return self.chunks([r[0] for r in rows])

    def chunks(self, ids):
        out = []
        for cid in ids:
            if type(cid) is not int or not 0 <= cid < len(self.offsets):
                raise ValueError('exposure_chunk_id_invalid')
            if cid not in self.cache:
                no, offset, length = self.offsets[cid]
                no = int(no)
                if no not in self.handles:
                    self.handles[no] = self.files[no].open('rb')
                f = self.handles[no]
                f.seek(int(offset))
                try:
                    row = json.loads(f.read(int(length)))
                except ValueError:
                    raise ValueError('corpus_chunk_invalid') from None
                if row.get('chunk_id') != cid or not all(isinstance(row.get(k), str) for k in ('title','text')):
                    raise ValueError('corpus_chunk_invalid')
                if len(self.cache) >= 4096:
                    self.cache.clear()
                self.cache[cid] = {k: row[k] for k in ('chunk_id','title','text')}
            out.append(self.cache[cid])
        return out

    def close(self):
        if hasattr(self, 'db'):
            self.db.close()
        for f in self.handles.values():
            f.close()


def histories(project, corpus, specs=HISTORY):
    registries, summary, provenance = {}, [], {}
    for name in specs:
        registry = d.empty_exposure()
        meta_path = project/name/'train_meta.json'
        if not meta_path.exists():
            registry['complete'] = False
            status = 'missing_train_meta'
        else:
            meta = read_json(meta_path)
            key = meta.get('key') or meta
            data_name = meta.get('data_name', key.get('data_name'))
            expected = meta.get('data_sha256', key.get('data_sha256'))
            choices = [project/Path(name).parts[0]/(str(data_name)+'_data.jsonl'),
                       project/'OLD'/Path(name).parts[0]/(str(data_name)+'_data.jsonl')]
            # rt001はlora/ld001を共有する。モデルのフォルダ名から保存先を決めない。
            declared=meta.get('data_path',key.get('data_path'))
            if declared:
                declared=Path(declared)
                if not declared.is_absolute():declared=project/declared
                if not declared.resolve().is_relative_to(project.resolve()):
                    raise ValueError('history_data_path_outside_project')
                choices.insert(0,declared)
            p = next((p for p in choices if p.is_file()), None)
            if p is None or not expected:
                registry['complete'] = False
                status = 'missing_data_or_hash'
            elif sha_file(p) != expected:
                registry['complete'] = False
                status = 'data_hash_mismatch'
            else:
                for row in jsonl(p):
                    d.add_exposure(registry, row, corpus.chunks)
                status = 'complete' if registry['complete'] else 'incomplete_row_fields'
                provenance[name] = dict(meta_sha256=sha_file(meta_path), data_sha256=expected,
                                        data_path=str(p.relative_to(project)))
        registries[name] = registry
        summary.append(dict(model=name, status=status, rows=registry['rows'],
                            questions=len(registry['questions']), positive_articles=len(registry['positive_articles']),
                            context_articles=len(registry['context_articles']),
                            missing_question=registry['missing_question'], missing_positive=registry['missing_positive'],
                            context_history_complete=registry['context_complete']))
        print('[history]', name, status, registry['rows'])
    return registries, summary, provenance


def legacy_registry(project, corpus, reference_meta):
    c = reference_meta['key']['config']
    inputs = {name: dict(spec, path=str(project/Path(spec['path']).parent.name/Path(spec['path']).name))
              for name, spec in c['eval_inputs'].items()}
    selected = {r['sid'] for r in load_items(inputs, c['n_chunks'], c['expected_counts'])}
    result = d.empty_exposure()
    for spec in inputs.values():
        for row in read_json(spec['path']):
            if row['sid'] in selected:
                d.add_exposure(result, row, corpus.chunks)
    if result['rows'] != 743:
        raise ValueError('legacy_reference_count_mismatch')
    return result


def source_rows(files, source, manifest, counters):
    for p in files:
        split = 'validation' if any(re.search(r'^(dev|validation)', part, re.I) for part in p.parts) else 'train'
        if source != 'tydiqa_primary_ja':
            yield from d.squad_items(read_json(p), source, split, counters)
        else:
            import pyarrow.parquet as pq
            import pyarrow.compute as pc
            index = 0
            for batch in pq.ParquetFile(p).iter_batches(batch_size=256):
                counters['all_language_qa'] += batch.num_rows
                if 'language' not in batch.schema.names:
                    raise ValueError('tydi_language_column_missing')
                lang = batch.column(batch.schema.get_field_index('language'))
                # HFの公開仕様の日本語表記だけ。分布は件数として残す。
                mask = pc.equal(lang, 'japanese')
                positions = pc.indices_nonzero(mask).to_pylist()
                for offset, row in zip(positions, batch.filter(mask).to_pylist()):
                    stable_id = d.digest([manifest[source]['repo'], manifest[source]['revision'],
                                          p.name, index+offset])
                    item = d.tydi_item(row, stable_id, split, counters)
                    if item is not None:
                        yield item
                index += batch.num_rows


def make(config):
    colab_only()
    project, output = Path(config['project_dir']), Path(config['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    config_path = output/'build_config.json'
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError('SET_NAMEの条件が変わった。既存集合を上書きせず新しいSET_NAMEを指定する')
    write_json(config_path, config)
    for name, expected in config['code_sha256'].items():
        if sha_file(Path(config['code_root'])/name) != expected:
            raise ValueError('build_code_hash_mismatch')
    # 既に確定済みなら、内容と依存を検証して読み返すだけ。
    catalog_path = output/'set_catalog.json'
    if catalog_path.exists():
        catalog = read_json(catalog_path)
        if sha_file(output/'items.jsonl') != catalog['items_sha256']:
            raise ValueError('frozen_items_hash_mismatch')
        from eval_tools.newsets import model_manifest
        if model_manifest(project) != catalog['models']:
            raise ValueError('model_weights_changed_after_set_freeze')
        return catalog
    cache=Path(config.get('source_cache_dir',output))
    cache.mkdir(parents=True,exist_ok=True)
    manifest_path = cache/'source_manifest.json'
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    source_files = {}
    for source, repo in [('jsquad','yahoojapan/JGLUE'), ('jaquad','SkelterLabsInc/JaQuAD')]:
        source_files[source] = acquire_github(source, repo, cache, manifest)
    if config['include_tydi']:
        source_files['tydiqa_primary_ja'] = acquire_tydi(cache, manifest, os.environ.get('HF_TOKEN'))
    if cache.resolve()!=output.resolve():
        write_json(output/'source_manifest.json',manifest)
    manifest_path=output/'source_manifest.json'
    corpus = Corpus(config, output)
    try:
        corpus.prepare()
        registries, exposure_summary, history_provenance = histories(project, corpus, config['history'])
        csv_out(output/'exposure_summary.csv', exposure_summary,
                ['model','status','rows','questions','positive_articles','context_articles','missing_question','missing_positive','context_history_complete'])
        reference_path = project/'retrieval_check/rc002_meta.json'
        if sha_file(reference_path) != config['reference_meta_sha256']:
            raise ValueError('reference_meta_hash_mismatch')
        legacy = legacy_registry(project, corpus, read_json(reference_path))
        aligned, funnel, forms = [], [], Counter()
        for source, files in source_files.items():
            counts, candidates, seen = Counter(), [], set()
            for item in source_rows(files, source, manifest, counts):
                if item['sid'] in seen:
                    counts['duplicate_source_id'] += 1
                    continue
                seen.add(item['sid'])
                documents = corpus.article(item['title'])
                if documents is None:
                    counts['ambiguous_title'] += 1
                    continue
                if not documents:
                    counts['title_not_in_corpus'] += 1
                    continue
                # 元記事の同定後に抽出。検索順位・現行モデルの成績では選別しない。
                candidates.append(item)
            cap = config['max_candidates_per_source']
            selected_candidates = d.sample_candidates(candidates,cap,config['seed'])
            counts['candidate_cap_not_examined'] += len(candidates)-len(selected_candidates)
            candidates = selected_candidates
            for item in candidates:
                result = d.align(item, corpus.article(item['title']))
                aligned.append(result)
                counts[result['evidence_grade']] += 1
                forms[(source, d.question_form(item['question']))] += 1
            for k,v in sorted(counts.items()):
                kind=('annotation_event' if k in ('annotation_none','passage_only_annotation') else
                      'input' if k in ('raw_qa','all_language_qa','japanese_qa') else
                      'stage' if k=='valid_annotation' else
                      'alignment_partition' if k in ('source_support_full','source_support_partial','article_value_match','support_spans_chunks','unmapped_or_conflicting') else
                      'not_examined' if k=='candidate_cap_not_examined' else 'source_first_exclusion')
                funnel.append(dict(source=source,stage=k,count_kind=kind,n=v))
            print('[alignment]', source, 'examined', len(candidates), '/ full', counts['source_support_full'])
        write_jsonl(output/'alignment_private.jsonl', aligned)
        selected, exclusions = d.select_items(aligned, registries, legacy, config['seed'])
        selection_rows = [dict(source=s,stage=k,count_kind='selected' if k=='selected' else 'selection_first_exclusion',n=n)
                          for (s,k),n in sorted(exclusions.items())]
        csv_out(output/'candidate_funnel.csv', funnel+selection_rows, ['source','stage','count_kind','n'])
        contacts=[]
        by_source=defaultdict(list)
        for item in aligned:
            by_source[item['source']].append(item)
        for model,registry in registries.items():
            for source,rows in sorted(by_source.items()):
                flags=[d.exposure_flags(item,registry) for item in rows]
                contacts.append(dict(model=model,source=source,n=len(rows),
                    qa_overlap=sum(f['qa'] for f in flags),positive_article_overlap=sum(f['positive'] for f in flags),
                    context_article_overlap=sum(f['context'] for f in flags),history_unknown=sum(f['unknown'] for f in flags),
                    context_history_unknown=sum(f['context_unknown'] for f in flags)))
        csv_out(output/'candidate_exposure_summary.csv',contacts,
                ['model','source','n','qa_overlap','positive_article_overlap','context_article_overlap','history_unknown','context_history_unknown'])
        summary = d.summarize(selected)
        csv_out(output/'alignment_summary.csv', d.summarize(aligned),
                ['source','answer_type','evidence_grade','strict_context_clean','n'])
        csv_out(output/'selected_summary.csv', summary,
                ['source','answer_type','evidence_grade','strict_context_clean','n'])
        csv_out(output/'question_forms.csv', [dict(source=s, form=f, n=n) for (s,f),n in sorted(forms.items())],
                ['source','form','n'])
        overlap = [dict(scope='selected', metric='duplicate_article', n=len(selected)-len({d.article_key(i['title']) for i in selected})),
                   dict(scope='selected', metric='duplicate_question', n=len(selected)-len({d.question_key(i['question']) for i in selected})),
                   dict(scope='legacy', metric='history_incomplete', n=int(not legacy['complete']))]
        for a,b in itertools.combinations(sorted(by_source),2):
            overlap.append(dict(scope=a+'|'+b,metric='shared_article_before_selection',
                n=len({d.article_key(i['title']) for i in by_source[a]} & {d.article_key(i['title']) for i in by_source[b]})))
            overlap.append(dict(scope=a+'|'+b,metric='shared_question_before_selection',
                n=len({d.question_key(i['question']) for i in by_source[a]} & {d.question_key(i['question']) for i in by_source[b]})))
        csv_out(output/'overlap_summary.csv', overlap, ['scope','metric','n'])
        write_jsonl(output/'items.jsonl', selected)
        from eval_tools.newsets import model_manifest
        catalog = dict(schema=1, set_name=config['set_name'], role='confirmation', created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                       config_sha256=d.digest(config), source_manifest_sha256=sha_file(manifest_path),
                       items_sha256=sha_file(output/'items.jsonl'), n=len(selected), n_articles=len(selected),
                       n_citation_full=sum(i['citation_evaluable'] for i in selected),
                       groups=summary, candidate_plan=config['candidate_plan'],
                       history=history_provenance, corpus=corpus.identity, models=model_manifest(project),
                       base_training_exposure='not_fully_audited_Ruri_includes_MrTyDi_JSQuAD_JaQuAD',
                       limitations=['single_passage_QA_does_not_validate_natural_multihop',
                                    'answer_value_only_cohort_has_unverified_corpus_support',
                                    'full_support_subset_is_length_and_snapshot_selected'])
        write_json(catalog_path, catalog)
        print('[set]', config['set_name'], 'answer', len(selected), 'citation full', catalog['n_citation_full'])
        return catalog
    finally:
        corpus.close()


if __name__ == '__main__':
    config = read_json(sys.argv[1])
    try:
        make(config)
        write_json(Path(config['output_dir'])/'build_worker_status.json',dict(status='complete'))
    except BaseException as error:
        write_json(Path(config['output_dir'])/'build_worker_status.json',safe_failure(error))
        print('dataset_worker_failed:',type(error).__name__,flush=True)
        sys.exit(1)
