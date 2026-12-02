"""検索器別の根拠到達率。質問の内容を表示せず、集計と再開記録を保存する。"""
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import unicodedata


VERSION = 2
RETRIEVERS = ('bm25', 'et002', 'ruri', 'bge', 'qwen')
GROUPS = {
    'synth:synth': '合成（一段）',
    'jemhop:compositional': 'JEMHopQA たどる',
    'synth_mh:synth_mh': '合成（たどる）',
    'jemhop:comparison': 'JEMHopQA 比較',
    'jemhop:yesno': 'JEMHopQA はい／いいえ',
}
EXPECTED_COUNTS = dict(zip(GROUPS, (316, 62, 226, 64, 75)))


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (ValueError, UnicodeError):
        raise ValueError('JSONを読めない（内容は表示しない）: '+Path(path).name) from None


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_bytes(canonical(value)+b'\n')
    tmp.replace(path)


def write_csv(path, rows):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def validate_inputs(config):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', config['check_name']):
        raise ValueError('CHECK_NAMEは英数字・_・-で指定する')
    ks = config['ks']
    if not ks or any(type(k) is not int or k < 1 for k in ks) or sorted(set(ks)) != ks:
        raise ValueError('KSは重複のない昇順の正整数')
    if ks[0] != 100 or ks[-1] != 1000:
        raise ValueError('今回の診断は100件を基準に、1000件まで測る')
    names = config.get('retrievers')
    if (not isinstance(names, list) or not names or any(name not in RETRIEVERS for name in names)
            or len(set(names)) != len(names)):
        raise ValueError('RETRIEVERSに検索器を重複なく指定する。最新版の設定セルから実行する')
    if set(config['eval_inputs']) != {'jemhop', 'synth', 'synth_mh'}:
        raise ValueError('固定評価の3ファイルを指定する')
    hashes = {}
    for spec in config['eval_inputs'].values():
        p = Path(spec['path'])
        if p.name == 'questions.json' or 'submission' in p.name or p.name.endswith('_answers.jsonl'):
            raise ValueError('公式問題・提出結果・回答ログを診断に渡さない')
        if sha_file(p) != spec['sha256']:
            raise ValueError('評価データの版が固定743問と違う: '+p.name)
        hashes[str(p)] = spec['sha256']
    for field, expected_field in [('baseline_path', 'baseline_sha256'), ('index_config_path', 'index_config_sha256')]:
        p = Path(config[field])
        if sha_file(p) != config[expected_field]:
            raise ValueError('参照コードまたはet002索引の版が違う: '+p.name)
        hashes[str(p)] = config[expected_field]
    for name, expected in config['loaded_code_sha256'].items():
        if sha_file(Path(config['project_dir'])/name) != expected:
            raise ValueError('読み込み後に診断コードが変わった。設定セルから実行し直す')
    return dict(schema=VERSION, config=config, input_sha256=hashes)


def load_items(eval_inputs, n_chunks, expected_counts):
    """je019と同じ抽出条件。採点には根拠IDを使い、検索へ渡すのは質問文だけ。"""
    items = []
    for source in ('jemhop', 'synth', 'synth_mh'):
        spec = eval_inputs[source]
        if sha_file(spec['path']) != spec['sha256']:
            raise ValueError('評価ファイルが読み込み前に変更された')
        rows = read_json(spec['path'])
        if not isinstance(rows, list):
            raise ValueError('評価データはJSON配列が必要')
        for row in rows:
            if source == 'jemhop':
                if row.get('split') not in ('train', 'dev'):
                    continue
                yesno = unicodedata.normalize('NFKC', row['answer']).strip().lower() in ('yes', 'no')
                kind = 'yesno' if yesno else row['type']
                if kind not in ('compositional', 'comparison', 'yesno'):
                    continue
            elif source == 'synth_mh':
                if row.get('split') != 'eval':
                    continue
                kind = 'synth_mh'
            else:
                kind = 'synth'
            groups = [[row['chunk_id']]] if source == 'synth' else [h['evidence_chunk_ids'] for h in row['hops']]
            if (not groups or any(not ids for ids in groups)
                    or any(type(cid) is not int or not 0 <= cid < n_chunks for ids in groups for cid in ids)):
                raise ValueError('評価データの根拠IDが不正（内容は表示しない）')
            if source != 'synth' and set(row['evidence_chunk_ids']) != {cid for ids in groups for cid in ids}:
                raise ValueError('評価データの事実別根拠と全根拠が一致しない')
            chain = kind in ('compositional', 'synth_mh')
            if chain and len(groups) < 2:
                raise ValueError('たどる質問に複数の事実がない')
            if not isinstance(row.get('sid'), str) or not row['sid']:
                raise ValueError('評価IDが不正')
            if not isinstance(row.get('question'), str) or not row['question'].strip():
                raise ValueError('評価質問が空欄')
            items.append(dict(sid=row['sid'], question=row['question'], group=source+':'+kind,
                              chain=chain, hops=[sorted(set(ids)) for ids in groups]))
    counts = dict(collections.Counter(item['group'] for item in items))
    if counts != expected_counts or len({i['sid'] for i in items}) != len(items):
        raise ValueError('固定評価データの件数・内訳・IDが一致しない')
    return items


def measure(item, ranking, retriever, max_k, n_chunks):
    if retriever not in RETRIEVERS or len(ranking) > max_k:
        raise ValueError('検索結果の検索器・件数が不正')
    pairs = []
    for cid, score in ranking:
        if type(cid) is not int or not 0 <= cid < n_chunks or not math.isfinite(float(score)):
            raise ValueError('検索結果のID・スコアが不正')
        pairs.append((cid, float(score)))
    if len({cid for cid, _ in pairs}) != len(pairs):
        raise ValueError('検索結果に重複IDがある')
    # 同点は取得した1000件の内側でchunk_id昇順。正解IDによる並べ替えはしない。
    pairs.sort(key=lambda p: (-p[1], p[0]))
    positions = {cid: rank for rank, (cid, _) in enumerate(pairs, 1)}
    hop_ranks = [min((positions[cid] for cid in ids if cid in positions), default=None) for ids in item['hops']]
    row = dict(sid=item['sid'], retriever=retriever, hop_ranks=hop_ranks, n_results=len(pairs))
    return dict(row, sha256=digest(row))


def read_progress(path, items, max_k, retrievers=RETRIEVERS):
    if not path.exists():
        return []
    by_sid = {item['sid']: item for item in items}
    seen, rows = set(), []
    # 書き込み途中で切れた末尾だけを切り戻す。完全な行の破損は停止する。
    with path.open('rb+') as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                f.truncate(start)
                break
            try:
                saved = json.loads(line)
                row = {k: saved[k] for k in ('sid', 'retriever', 'hop_ranks', 'n_results')}
                key = (row['retriever'], row['sid'])
                if (set(saved) != set(row)|{'sha256'} or saved['sha256'] != digest(row)
                        or key in seen or row['sid'] not in by_sid or row['retriever'] not in retrievers):
                    raise ValueError()
                n, ranks = row['n_results'], row['hop_ranks']
                if (type(n) is not int or not 0 <= n <= max_k or not isinstance(ranks, list)
                        or len(ranks) != len(by_sid[row['sid']]['hops'])
                        or any(r is not None and (type(r) is not int or not 1 <= r <= n) for r in ranks)):
                    raise ValueError()
            except (ValueError, KeyError, TypeError):
                raise ValueError('検索の途中経過が壊れている（内容は表示しない）') from None
            seen.add(key)
            rows.append(saved)
    return rows


def metric_rank(ranks, metric):
    if metric == '根拠（1つ以上）':
        return min((r for r in ranks if r is not None), default=None)
    if metric == '最後の根拠':
        return ranks[-1]
    if metric == '途中の根拠（全部）':
        ranks = ranks[:-1]
    return max(ranks) if ranks and all(r is not None for r in ranks) else None


def aggregate(items, records, ks, retrievers=RETRIEVERS):
    by_key = {(r['retriever'], r['sid']): r for r in records}
    expected = {(r, i['sid']) for r in retrievers for i in items}
    if set(by_key) != expected or len(by_key) != len(records):
        raise ValueError('全質問・全検索器の完了前に到達率を確定できない')
    scopes = [('全体', items)] + [(label, [i for i in items if i['group'] == group]) for group, label in GROUPS.items()]
    summary, bands = [], []
    for retriever in retrievers:
        for scope, subset in scopes:
            if not subset:
                continue
            metrics = ['根拠（全部）']
            if any(len(i['hops']) > 1 for i in subset):
                metrics.append('根拠（1つ以上）')
            if all(i['chain'] for i in subset):
                metrics.extend(('途中の根拠（全部）', '最後の根拠'))
            for metric in metrics:
                ranks = [metric_rank(by_key[(retriever, i['sid'])]['hop_ranks'], metric) for i in subset]
                n = len(ranks)
                base = sum(r is not None and r <= ks[0] for r in ranks)
                before = 0
                for k in ks:
                    hit = sum(r is not None and r <= k for r in ranks)
                    common = {'検索器': retriever, '範囲': scope, '指標': metric, '質問数': n}
                    summary.append(dict(common, **{'上位件数': k, '到達数': hit, '未到達数': n-hit,
                        '到達率': hit/n, '100件からの追加数': hit-base,
                        '100件未到達の回収率': (hit-base)/(n-base) if n != base else None}))
                    label = '1〜%d位' % k if before == 0 else '%d〜%d位' % (before+1, k)
                    count = sum(r is not None and before < r <= k for r in ranks)
                    bands.append(dict(common, **{'順位帯': label, '件数': count, '割合': count/n}))
                    before = k
                count = sum(r is None for r in ranks)
                bands.append(dict(common, **{'順位帯': '%d件に未到達' % ks[-1], '件数': count, '割合': count/n}))
    return summary, bands


def run_check(config, backend_factory=None):
    key = validate_inputs(config)
    retrievers = config['retrievers']
    prefix = Path(config['output_dir'])/config['check_name']
    prefix.parent.mkdir(parents=True, exist_ok=True)
    key_path, meta_path = Path(str(prefix)+'_key.json'), Path(str(prefix)+'_meta.json')
    if key_path.exists() and read_json(key_path) != key:
        raise ValueError('同じCHECK_NAMEで条件が違う。別のCHECK_NAMEを指定する')
    if meta_path.exists():
        meta = read_json(meta_path)
        if meta.get('key') != key or meta.get('status') != 'complete':
            raise ValueError('完了記録と現在の条件が一致しない')
        for suffix, sha in meta['artifact_sha256'].items():
            if sha_file(str(prefix)+suffix) != sha:
                raise ValueError('完了済みの診断ファイルが変更されている')
        print('[complete] 完了済み。保存した集計を再表示する')
        return meta
    if not key_path.exists():
        existing = [p for p in prefix.parent.glob(prefix.name+'_*') if p.name != prefix.name+'_run']
        if existing:
            raise ValueError('条件記録のない保存物がある。別のCHECK_NAMEを指定する')
    write_json(key_path, key)
    items = load_items(config['eval_inputs'], config['n_chunks'], config['expected_counts'])
    progress_path = Path(str(prefix)+'_ranks.jsonl')
    records = read_progress(progress_path, items, max(config['ks']), retrievers)
    done = {(r['retriever'], r['sid']) for r in records}
    pending = [r for r in retrievers if any((r, i['sid']) not in done for i in items)]
    print('[eval] %d問 / 検索完了 %d / %d（質問・答え・個別順位は表示しない）' % (len(items), len(done), len(items)*len(retrievers)))
    runtime_path = Path(str(prefix)+'_runtime.json')
    if pending:
        if backend_factory is None:
            from retrieval_tools.runtime import ColabBackend
            backend_factory = ColabBackend
        backend = backend_factory(config)
        try:
            info = backend.prepare(pending)
            if runtime_path.exists() and read_json(runtime_path)['identity'] != info['identity']:
                raise ValueError('前回と検索環境が違う。別のCHECK_NAMEを指定する')
            old_times = read_json(runtime_path).get('search_seconds', {}) if runtime_path.exists() else {}
            info['search_seconds'] = old_times
            write_json(runtime_path, info)
            for retriever in pending:
                todo = [i for i in items if (retriever, i['sid']) not in done]
                # 検索器へ渡すのは質問だけ。正解ID・答えを検索語に使わない。
                queries = list(dict.fromkeys(i['question'] for i in todo))
                begin = time.monotonic()
                results = backend.search(retriever, queries, max(config['ks']))
                if set(results) != set(queries):
                    raise ValueError('検索結果の質問数が一致しない')
                new_rows = [measure(i, results[i['question']], retriever, max(config['ks']), config['n_chunks']) for i in todo]
                with progress_path.open('ab') as f:
                    for row in new_rows:
                        f.write(canonical(row)+b'\n')
                    f.flush()
                    os.fsync(f.fileno())
                records.extend(new_rows)
                info['search_seconds'][retriever] = info['search_seconds'].get(retriever, 0)+time.monotonic()-begin
                write_json(runtime_path, info)
                print('[search] %s: %d問を保存（今回 %.1f秒）' % (retriever, len(todo), time.monotonic()-begin))
        finally:
            backend.close()
    summary, bands = aggregate(items, records, config['ks'], retrievers)
    # 実行中に参照ファイルが変更されていないことを確認してから完了にする。
    if validate_inputs(config) != key:
        raise ValueError('実行中に参照条件が変わった')
    write_csv(str(prefix)+'_summary.csv', summary)
    write_csv(str(prefix)+'_rank_bands.csv', bands)
    from datetime import datetime, timezone
    meta = dict(status='complete', created_utc=datetime.now(timezone.utc).isoformat(), key=key, n_questions=len(items),
                groups=dict(collections.Counter(i['group'] for i in items)),
                n_records=len(records), retrievers=retrievers, runtime=read_json(runtime_path), summary=summary, rank_bands=bands,
                definitions={'検索単位': '書き直しなしの元質問。各検索器を単独で評価: '+', '.join(retrievers),
                             '到達': '各事実の正解ID集合のうち1つ以上が上位K件にある。全部は全事実の条件を満たす。',
                             '途中': 'たどる質問の最後以外の全事実。比較・はい／いいえには最後/途中を定義しない。',
                             '順位': '1000件を取得し、スコア降順・同点ID昇順にした先頭K件。同点境界で既存のtop100単独検索と差が出ることがある。',
                             '未到達': '取得した1000件にない。コーパス内に存在しない・どんな検索でも見つからない、という意味ではない。'})
    meta['artifact_sha256'] = {s: sha_file(str(prefix)+s) for s in ('_summary.csv', '_rank_bands.csv', '_ranks.jsonl', '_runtime.json')}
    write_json(meta_path, meta)
    print('[save] 全%d問・%d方式の診断が完了' % (len(items), len(retrievers)))
    return meta
