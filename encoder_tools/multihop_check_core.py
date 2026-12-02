"""Pure ranking/measurement functions. Local tests use invented documents only."""
from collections import defaultdict
import hashlib
import json
import math
import random


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def source_identity(steps):
    # ast.dump's default empty-field formatting changed across Python versions.
    # This experiment always uses the exact pinned reference, so hash its source
    # bytes directly instead of needing AST normalization for renamed notebooks.
    return {step:hashlib.sha256(source.encode('utf-8')).hexdigest() for step,source in sorted(steps.items())}


def unique(ids):
    out = list(dict.fromkeys(ids))
    if any(type(cid) is not int or cid < 0 for cid in out):
        raise ValueError('invalid_chunk_id')
    return out


def rrf(rankings, limit=None, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, cid in enumerate(unique(ranking), 1):
            scores[cid] += 1.0 / (k + rank)
    result = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return result if limit is None else result[:limit]


def first_order(candidates, scores):
    ids = unique(candidates)
    if any(cid not in scores or not math.isfinite(scores[cid]) for cid in ids):
        raise ValueError('missing_or_nonfinite_score')
    return sorted(ids, key=lambda cid: (-scores[cid], cid))


def second_head(candidates, scores):
    return first_order(candidates, scores)[:20]


def rank_run016(candidates, scores, scores2):
    """Exact run016 ties: Ruri score/ID, BGE score/Ruri position, rank RRF."""
    order = first_order(candidates, scores)
    head = order[:20]
    if any(cid not in scores2 or not math.isfinite(scores2[cid]) for cid in head):
        raise ValueError('missing_bge_score')
    by2 = sorted(range(len(head)), key=lambda i: (-scores2[head[i]], i))
    ranks = {i: r for r, i in enumerate(by2, 1)}
    fused = [1.0 / (60 + i + 1) + 1.0 / (60 + ranks[i]) for i in range(len(head))]
    return [head[i] for i in sorted(range(len(head)), key=lambda i: (-fused[i], i))] + order[20:]


def novel_branch(raw_rankings, old, anchor, limit=100):
    excluded = set(old) | {anchor}
    # Remove overlaps BEFORE assigning second-stage ranks; keep raw rankings separately.
    return rrf([[cid for cid in ranking if cid not in excluded] for ranking in raw_rankings], limit)


def candidate_conditions(old, old_ranked, branches, width=None, oracle=None):
    if (set(old) != set(old_ranked) or not old or len(old) > 200
            or len(set(old)) != len(old) or len(old_ranked) != len(old)):
        raise ValueError('invalid_baseline_candidate_pool')
    # run016's [:200] is a cap, not a promise: highly overlapping retrievers
    # can yield fewer than 200 unique IDs. Match the actual budget in that case.
    budget = len(old)
    out = {'U0': list(old)}
    if width is not None:
        if len(width) < budget or len(set(width)) != len(width):
            raise ValueError('width_control_has_insufficient_unique_candidates')
        out['W'] = list(width[:budget])
    if len(branches) != 3:
        raise ValueError('three_frozen_actual_anchors_required')
    groups = [('U1', branches[:1]), ('U3', branches)]
    if oracle is not None:
        groups.append(('OA', [oracle]))
    for name, rankings in groups:
        novel = rrf(rankings, 100)
        if set(novel) & set(old):
            raise ValueError('novel_candidates_overlap_baseline')
        for n in (50, 100):
            # Variable-width diagnostics, explicitly NOT called @200.
            out[name + '_new' + str(n)] = old + novel[:n]
        slots = min(50, max(0,budget-10))
        keep = budget-slots
        chosen = old_ranked[:keep] + novel[:slots]
        chosen += [cid for cid in old_ranked[keep:] if cid not in chosen][:budget-len(chosen)]
        out[name + '_fixed200'] = chosen
    return out


def build_query(question, document, tokenizer, prefix='検索クエリ: ', max_length=640):
    """Gold-free head truncation. The encoder itself supplies prefix exactly once."""
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    qids = encode(question)
    q = decode(qids[:128])
    header = '質問: ' + q + '\n取得済み資料: '
    while len(tokenizer.encode(prefix + header, add_special_tokens=True)) > 128 and qids:
        qids = qids[:len(encode(q))-1]
        q = decode(qids)
        header = '質問: ' + q + '\n取得済み資料: '
    body = document['title'] + '\n' + document['text']
    full = len(tokenizer.encode(prefix + header + body, add_special_tokens=True))
    budget = max(0, max_length - len(tokenizer.encode(prefix + header, add_special_tokens=True)))
    ids = encode(body)[:budget]
    text = header + decode(ids)
    while len(tokenizer.encode(prefix + text, add_special_tokens=True)) > max_length:
        if not ids:
            raise ValueError('query_header_exceeds_budget')
        ids = ids[:-1]
        text = header + decode(ids)
    used = len(tokenizer.encode(prefix + text, add_special_tokens=True))
    return dict(dense=text, bm25=q + '\n' + decode(ids),
                tokens=used, full_tokens=full, truncated=full > used)


def component_labels(items):
    """Connected by article titles OR registered evidence, independently of results."""
    parent = {i['sid']: i['sid'] for i in items}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    seen = {}
    for item in items:
        keys = [('article', x) for x in item.get('articles', []) if x]
        keys += [('evidence', cid) for hop in item['hops'] for cid in hop]
        for key in keys:
            if key in seen:
                a, b = find(item['sid']), find(seen[key])
                parent[max(a, b)] = min(a, b)
            seen[key] = item['sid']
    members = defaultdict(list)
    for item in items:
        members[find(item['sid'])].append(item['sid'])
    return {sid: digest(sorted(ids)) for ids in members.values() for sid in ids}


def pilot_items(items, components_per_group=4):
    labels = component_labels(items)
    wanted = set()
    for group in sorted({i['group'] for i in items}):
        components = sorted({labels[i['sid']] for i in items if i['group'] == group})
        wanted.update(components[:components_per_group])
    return [i for i in items if labels[i['sid']] in wanted]


def evidence_metrics(item, candidates, ranking):
    out = {}
    for suffix, ids in [('pool', candidates)] + [(str(k), ranking[:k]) for k in (1, 3, 10)]:
        found = [bool(set(hop) & set(ids)) for hop in item['hops']]
        out['all@' + suffix] = int(all(found))
        if item['chain']:
            out['A@' + suffix] = int(found[0])
            out['B@' + suffix] = int(found[-1])
    return out


def cluster_interval(values, seed=42, repeats=1000):
    """Question-weighted paired mean, article components resampled as clusters."""
    groups = list(values.values())
    if len(groups) < 2:
        return None
    flat = [x for group in groups for x in group]
    if len(set(flat)) == 1:
        return [float(flat[0]),float(flat[0])]
    rng = random.Random(seed)
    samples = []
    for _ in range(repeats):
        chosen = [groups[rng.randrange(len(groups))] for _ in groups]
        samples.append(sum(sum(g) for g in chosen) / sum(len(g) for g in chosen))
    samples.sort()
    return [samples[int(.025 * repeats)], samples[min(repeats-1, int(.975 * repeats))]]


def summarize(items, records):
    labels = component_labels(items)
    rows = []
    selectors = {'all': lambda i: True, 'chain': lambda i: i['chain']}
    selectors.update({g: (lambda i, g=g: i['group'] == g) for g in {i['group'] for i in items}})
    conditions = sorted({c for record in records.values() for c in record})
    for group, select in sorted(selectors.items()):
        subset = [i for i in items if select(i)]
        for condition in conditions:
            chosen = [i for i in subset if condition in records[i['sid']]]
            if not chosen:
                continue
            keys = sorted(set.intersection(*(set(records[i['sid']][condition]['metrics']) for i in chosen)))
            for metric in keys:
                values, deltas = [], defaultdict(list)
                gained = lost = 0
                for item in chosen:
                    record = records[item['sid']]
                    value = record[condition]['metrics'][metric]
                    before = record['U0']['metrics'][metric]
                    values.append(value)
                    gained += value > before
                    lost += value < before
                    deltas[labels[item['sid']]].append(value-before)
                widths = [len(records[i['sid']][condition]['candidates']) for i in chosen]
                interval = cluster_interval(deltas)
                rows.append(dict(group=group, condition=condition, metric=metric, n=len(chosen),
                    count=sum(values), rate=sum(values)/len(values), gained=gained, lost=lost,
                    delta=(gained-lost)/len(values), ci_low=None if interval is None else interval[0],
                    ci_high=None if interval is None else interval[1], n_components=len(deltas),
                    candidate_min=min(widths), candidate_max=max(widths)))
    return rows


def conditioned_order(q_ranking, conditioned_scores):
    """Separate factor: original full rank + conditional rank (unscored get zero)."""
    selected = set(conditioned_scores)
    if not selected <= set(q_ranking):
        raise ValueError('conditioned_document_outside_candidates')
    other = first_order(list(selected), conditioned_scores)
    ranks = {cid: r for r, cid in enumerate(other, 1)}
    return sorted(q_ranking, key=lambda cid: (-(1/(60+q_ranking.index(cid)+1)
                  + (1/(60+ranks[cid]) if cid in ranks else 0)), q_ranking.index(cid)))
