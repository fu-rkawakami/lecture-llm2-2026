"""Pure v4 teacher/answer diagnostics. Tests use invented QA only."""
from collections import defaultdict
import math
import unicodedata

from eval_tools import metrics
from encoder_tools import multihop_check_core as ranking
from rerank_tools import teacher_check_core as cpu


GROUPS = dict(cpu.GROUPS)
VARIANTS = ('J0', 'J27', 'F_title_0', 'F_title_1', 'F_title_2',
            'F_title_3', 'F_matched_only', 'T_Q2_move')
GATE_COUNTS = {'synth:synth': 158, 'synth_mh:synth_mh': 113,
               'jemhop:compositional': 30}
PROBE_COUNTS = {'synth:synth': 17, 'synth_mh:synth_mh': 12,
                'jemhop:compositional': 3}


def fail(code):
    raise ValueError('rrke_' + code)


def normalized(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def second_question(row, group):
    """The existing je015 mechanical rule; never generate/edit a gold question."""
    if group == 'synth:synth':
        return row['question'], 'single_uses_Q'
    if group == 'synth_mh:synth_mh':
        value = row.get('oracle_question')
        if (not isinstance(value, str) or not value.strip()
                or not value.strip().endswith(('?', '？'))
                or normalized(value) == normalized(row['question'])):
            fail('synthetic_Q2_missing_or_invalid')
        return value.strip(), 'saved_oracle_question'
    if group != 'jemhop:compositional':
        fail('unexpected_group')
    hop = metrics.answer_hop(row)
    if not hop.get('entity') or not hop.get('relation'):
        return None, 'unsupported_missing_entity_or_relation'
    return '%sの%sは？' % (hop['entity'], hop['relation']), 'existing_entity_relation_rule'


def fixed_subset(items, counts):
    result = []
    for group, n in sorted(counts.items()):
        chosen = sorted((i for i in items if i['group'] == group),
                        key=lambda i: ranking.digest(['rrkd002_T4_seed42', i['sid']]))
        if len(chosen) < n:
            fail('insufficient_gate_items')
        result.extend(chosen[:n])
    if len({i['sid'] for i in result}) != sum(counts.values()):
        fail('duplicate_gate_items')
    return result


def select_conditional(order, q, scores):
    if set(order) != set(scores) or any(not math.isfinite(v) for v in scores.values()):
        fail('conditional_score_coverage')
    positions = {cid: k for k, cid in enumerate(order)}
    d = min(order, key=lambda cid: (-scores[cid], cid != q, positions[cid], cid))
    gap = scores[d] - scores[q]
    return cpu.move_first(order, q, d), d, gap


def teacher_move(order, scores, q):
    """Privileged T_Q2_move: promote teacher's top1, including q if selected.

    This is the literal teacher-top1 answer diagnostic in v4, not a student
    deployment policy. I3's q guard is used in the separate T4 student proxy.
    """
    if not scores:
        return order[:10]
    positions = {cid: k for k, cid in enumerate(order)}
    if not set(scores) <= set(order) or any(not math.isfinite(v) for v in scores.values()):
        fail('teacher_score_coverage')
    d = min(scores, key=lambda cid: (-scores[cid], cid != q, positions[cid], cid))
    return ([d] + [cid for cid in order if cid != d])[:10]


def title_variants(row, finite_values):
    if len(finite_values) != 4 or finite_values[0] != 0:
        fail('unexpected_lambda_grid')
    result = {'J0': row['before'][:10], 'J27': row['r27'][:10]}
    for j, value in enumerate(finite_values):
        result['F_title_' + str(j)] = cpu.move_first(row['r27'], row['q'], cpu.title_pick(row, value))
    result['F_matched_only'] = cpu.move_first(row['r27'], row['q'], cpu.title_pick(row))
    return result


def score_metrics(ids, scores, positives, temperature=2):
    if not ids or set(ids) != set(scores) or any(not math.isfinite(v) for v in scores.values()):
        fail('invalid_teacher_scores')
    order = cpu.first_order(ids, scores)
    rank = cpu.rank_of(order, positives)
    maximum = max(scores.values()) / temperature
    exp = {cid: math.exp(value / temperature - maximum) for cid, value in scores.items()}
    total = sum(exp.values())
    return dict(target_at1=int(rank == 1), target_at3=int(rank is not None and rank <= 3),
                target_at10=int(rank is not None and rank <= 10),
                MRR_B=0.0 if rank is None else 1 / rank,
                positive_mass_T2=sum(exp.get(cid, 0) for cid in positives) / total,
                target_in_scope=int(bool(set(ids) & set(positives))))


def distribution_difference(ids, left, right, temperature=2):
    """KL(Q2 || Q), using aligned same-scope candidate IDs and log probabilities."""
    if set(ids) != set(left) or set(ids) != set(right):
        fail('distribution_candidate_mismatch')
    def log_prob(scores):
        x = [scores[cid] / temperature for cid in ids]
        if any(not math.isfinite(v) for v in x):
            fail('nonfinite_distribution')
        top = max(x)
        normalizer = top + math.log(sum(math.exp(v - top) for v in x))
        return [v - normalizer for v in x]
    a, b = log_prob(left), log_prob(right)
    return max(0.0, sum(math.exp(y) * (y - x) for x, y in zip(a, b)))


def answer_record(item, ids, raw):
    answer, cid = metrics.parse_answer(raw)
    pred, gold = metrics.normalize_answer(answer), metrics.normalize_answer(item['answer'])
    em = int(bool(pred) and pred == gold)
    valid_cid = cid is None or cid in ids
    last = set(item['hops'][-1])
    citation = int(valid_cid and cid is not None and any(cid in h for h in item['hops']))
    final = int(valid_cid and cid in last)
    found = [bool(set(ids) & set(h)) for h in item['hops']]
    return dict(EM=em, citation=citation, final_citation=final,
                EM_and_final=em * final, empty=int(not pred),
                abstention=int(metrics.is_abstention(answer)),
                invalid_citation=int(not valid_cid), target_at1=int(ids[0] in last),
                target_at10=int(found[-1]), all_at10=int(all(found)))


def group_items(items):
    yield 'all', items
    yield 'chain', [i for i in items if i['chain']]
    for group in sorted({i['group'] for i in items}):
        yield group, [i for i in items if i['group'] == group]


def paired_summary(items, records, baseline='J27', selectors=None):
    labels = ranking.component_labels(items)
    result = []
    selections = list(group_items(items))
    selections.extend((name, [i for i in items if predicate(i)])
                      for name, predicate in (selectors or {}).items())
    for group, chosen in selections:
        if not chosen:
            continue
        variants = sorted(set.intersection(*(set(records[i['sid']]) for i in chosen)))
        for variant in variants:
            keys = sorted(set.intersection(*(set(records[i['sid']][variant]) for i in chosen)))
            for key in keys:
                values, delta = [], defaultdict(list)
                gain = loss = 0
                for item in chosen:
                    record = records[item['sid']]
                    value = record[variant][key]
                    before = record[baseline][key]
                    values.append(value)
                    delta[labels[item['sid']]].append(value - before)
                    gain += value > before
                    loss += value < before
                interval = ranking.cluster_interval(delta)
                result.append(dict(group=group, n=len(chosen), baseline=baseline,
                    variant=variant, metric=key, count=sum(values), rate=sum(values) / len(chosen),
                    gain=gain, loss=loss, net_count=sum(sum(v) for v in delta.values()),
                    delta=sum(sum(v) for v in delta.values()) / len(chosen),
                    ci_low=None if interval is None else interval[0],
                    ci_high=None if interval is None else interval[1], n_components=len(delta)))
    return result


def choose_finite_title(summary, changed, finite_values):
    """Use synthetic+single answers only, with the fixed v4 selection rule."""
    lookup = {(r['group'], r['variant'], r['metric']): r for r in summary}
    eligible = []
    for j, value in enumerate(finite_values):
        name = 'F_title_' + str(j)
        single = [lookup['synth:synth', name, k]['net_count']
                  for k in ('EM', 'citation', 'final_citation')]
        synth = [lookup['synth_mh:synth_mh', name, k]['net_count']
                 for k in ('EM', 'citation', 'final_citation')]
        if (min(single) < -3 or min(synth) < 0
                or lookup['synth_mh:synth_mh', name, 'all_at10']['net_count'] < 0):
            continue
        if max(synth) <= 0:
            continue
        eligible.append(((synth[0], synth[2], synth[1], -changed[name], -value), name, value))
    if not eligible:
        return dict(variant='F_title_0', lambda_title=0.0,
                    reason='no_finite_title_candidate_improves_all_required_development_metrics',
                    selected_using=['synth:synth', 'synth_mh:synth_mh'], adoption_decided=False)
    _, name, value = max(eligible)
    return dict(variant=name, lambda_title=value, reason='fixed_v4_development_answer_rule',
                selected_using=['synth:synth', 'synth_mh:synth_mh'], adoption_decided=False)
