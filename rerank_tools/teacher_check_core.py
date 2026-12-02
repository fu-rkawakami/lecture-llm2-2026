"""CPU diagnostics for distill_v4. Pure functions; local tests use invented rows."""
from collections import Counter
import math
import unicodedata


GROUPS = {'synth:synth': 316, 'synth_mh:synth_mh': 226, 'jemhop:compositional': 62}
CALIBRATION_GROUPS = {'synth:synth', 'synth_mh:synth_mh'}
BANDS = ('1', '2-10', '11-20', '21-30', '31-100', '101-200', '201-300', 'missing')


def fail(code):
    raise ValueError('rrkd_' + code)


def unique_ids(values):
    if not isinstance(values, list) or any(type(x) is not int or not 0 <= x < 1003139 for x in values):
        fail('invalid_chunk_ids')
    if len(set(values)) != len(values):
        fail('duplicate_chunk_ids')
    return values


def score_map(raw):
    out = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.isascii() or not key.isdecimal():
            fail('invalid_score_key')
        cid = int(key)
        if str(cid) != key or not 0 <= cid < 1003139 or type(value) not in (int, float) or not math.isfinite(value):
            fail('invalid_score_value')
        out[cid] = float(value)
    return out


def first_order(ids, scores):
    unique_ids(ids)
    if not ids or any(cid not in scores or not math.isfinite(scores[cid]) for cid in ids):
        fail('missing_or_nonfinite_score')
    return sorted(ids, key=lambda cid: (-scores[cid], cid))


def rank_run016(ids, scores, bge_scores):
    """Reproduce pinned Ruri -> BGE20 -> RRF60, including its tie rules."""
    order = first_order(ids, scores)
    head = order[:20]
    if any(cid not in bge_scores or not math.isfinite(bge_scores[cid]) for cid in head):
        fail('missing_bge_score')
    second = sorted(range(len(head)), key=lambda j: (-bge_scores[head[j]], j))
    positions = {j: k for k, j in enumerate(second, 1)}
    fused = [1 / (60 + j + 1) + 1 / (60 + positions[j]) for j in range(len(head))]
    return [head[j] for j in sorted(range(len(head)), key=lambda j: (-fused[j], j))] + order[20:]


def rank_of(order, positives):
    return next((i for i, cid in enumerate(order, 1) if cid in positives), None)


def band(rank):
    if rank is None:
        return 'missing'
    for upper, label in [(1, '1'), (10, '2-10'), (20, '11-20'), (30, '21-30'),
                         (100, '31-100'), (200, '101-200'), (300, '201-300')]:
        if rank <= upper:
            return label
    fail('rank_over300')


def normalized(text):
    return unicodedata.normalize('NFKC', text).strip()


def move_first(r27, q, chosen):
    """Same q comparison as F_title; retain the rest of the full J27 order."""
    if chosen is None or chosen == q or chosen == r27[0]:
        return r27[:10]
    if chosen not in r27:
        fail('promotion_outside_candidates')
    return ([chosen] + [cid for cid in r27 if cid != chosen])[:10]


def inspect(item, record, scope, scores, bge_scores, titles):
    old, new = record['U0'], record['U1_article_search']
    base, pool = unique_ids(old['candidates']), unique_ids(new['candidates'])
    before, r27 = unique_ids(old['ranking']), unique_ids(new['ranking'])
    if (not base or len(base) > 200 or len(pool) > 300 or len(pool) > len(base) + 100
            or pool[:len(base)] != base or set(base) != set(before) or set(pool) != set(r27)):
        fail('invalid_candidate_or_ranking_identity')
    if rank_run016(base, scores, bge_scores) != before or rank_run016(pool, scores, bge_scores) != r27:
        fail('baseline_ranking_not_reproduced')
    anchor = scope['anchor']
    if anchor['chunk_id'] != before[0] or scope['anchor_chunk_id'] != before[0]:
        fail('anchor_not_initial_top1')
    if any(cid not in titles for cid in pool + [x for hop in item['hops'] for x in hop]):
        fail('missing_article_title')
    if titles[anchor['chunk_id']] != anchor['title']:
        fail('anchor_title_mismatch')
    order_q = first_order(pool, scores)
    q = order_q[0]
    match_titles = {m['title'] for m in scope['matched_articles']}
    matched = [cid for cid in r27 if titles[cid] in match_titles]
    chosen_scope = set(r27[:20]) | set(matched) | {q, before[0]}
    focus = [cid for cid in r27 if cid in chosen_scope]
    if not set(focus) <= set(pool) or q not in focus or before[0] not in focus:
        fail('focus_scope_invalid')
    pos = set(item['hops'][-1])
    first = set(item['hops'][0])
    target_titles = {titles[cid] for cid in pos}
    q_rank, j_rank, old_rank = (rank_of(x, pos) for x in (order_q, r27, before))
    tie_positions = {cid: j for j, cid in enumerate(r27)}
    best = min(matched, key=lambda cid: (-scores[cid], cid != q, tie_positions[cid], cid)) if matched else None
    h = scores[q] - scores[best] if best is not None and best != q else None
    if h is not None and (not math.isfinite(h) or h < 0):
        fail('invalid_lambda_gap')
    c_is_a, c_is_b = before[0] in first, before[0] in pos
    role = ('A_and_B' if c_is_a and c_is_b else 'A' if c_is_a else 'B' if c_is_b else 'other') if item['chain'] else ('evidence' if c_is_b else 'other')
    names = [normalized(x) for x in item.get('bridge_strings', []) if isinstance(x, str) and normalized(x)]
    return dict(sid=item['sid'], group=item['group'], chain=item['chain'], base=base, before=before,
        pool=pool, r27=r27, order_q=order_q, q=q, positives=pos, scores=scores, matched=matched,
        focus=focus, matched_best=best, lambda_gap=h, anchor_role=role,
        old_rank=old_rank, q_rank=q_rank, j_rank=j_rank,
        old_has_target=bool(pos & set(base)), pool_has_target=bool(pos & set(pool)),
        target_article_matched=bool(target_titles & match_titles),
        target_title_in_c_body=any(normalized(t) in normalized(anchor['text']) for t in target_titles),
        target_title_in_c_title=any(normalized(t) in normalized(anchor['title']) for t in target_titles),
        bridge_registered=bool(names), bridge_visible_body=any(n in normalized(anchor['text']) for n in names),
        bridge_visible_title=any(n in normalized(anchor['title']) for n in names),
        target_article_in_top10=any(titles[cid] in target_titles for cid in r27[:10]),
        target_in_article_scope=bool(pos & set(scope['allowed_ids'])),
        E_1=bool(first & set(before[:1])) and bool(pos & set(pool)) and j_rank != 1,
        E_3=bool(first & set(before[:3])) and bool(pos & set(pool)) and j_rank != 1)


def higher_quantile(values, fraction):
    if not values or not 0 <= fraction <= 1:
        fail('invalid_quantile_input')
    return sorted(values)[math.ceil((len(values) - 1) * fraction)]


def lambda_grid(rows):
    eligible = [r for r in rows if r['group'] in CALIBRATION_GROUPS and r['lambda_gap'] is not None]
    gaps = [r['lambda_gap'] for r in eligible]
    values = [0.0]
    for fraction in (.25, .5, .75) if gaps else ():
        base = higher_quantile(gaps, fraction)
        # nextafter(0,+inf) alone disappears when added to a nonzero logit.
        # Use a representable margin in the actual cached-score arithmetic.
        unit = max([math.ulp(base)] + [math.ulp(r['scores'][cid]) for r in eligible
                    if r['lambda_gap'] <= base for cid in (r['q'], r['matched_best'])])
        value = math.nextafter(base + 4 * unit, math.inf)
        if not math.isfinite(value):
            fail('nonfinite_lambda_candidate')
        values.append(value)
    return dict(method='higher_quantile_plus_representable_margin_float64', quantiles=[.25, .5, .75],
                calibration_groups=sorted(CALIBRATION_GROUPS), n_gaps=len(gaps),
                finite_values=sorted(set(values)), matched_only='diagnostic_only_not_adoptable',
                arithmetic='Cached scalar scores promoted to float64; not conditional-student delta calibration.')


def title_pick(row, value=None):
    if value is None:
        return row['matched_best']
    if not math.isfinite(value) or value < 0:
        fail('invalid_finite_lambda')
    matched = set(row['matched'])
    positions = {cid: j for j, cid in enumerate(row['r27'])}
    if any(not math.isfinite(row['scores'][cid] + (value if cid in matched else 0)) for cid in row['pool']):
        fail('nonfinite_augmented_score')
    return min(row['pool'], key=lambda cid: (
        -(row['scores'][cid] + (value if cid in matched else 0)), cid != row['q'], positions[cid], cid))


def groups(rows):
    yield 'all', rows
    yield 'chain', [r for r in rows if r['chain']]
    for group in sorted({r['group'] for r in rows}):
        yield group, [r for r in rows if r['group'] == group]


def build_reports(rows):
    """Aggregate only. Returned public tables contain no IDs, titles, QA, or raw logits."""
    grid = lambda_grid(rows)
    funnels, scopes, potentials, roles, interventions = [], [], [], [], []
    for group, chosen in groups(rows):
        if not chosen:
            continue
        n = len(chosen)
        for stage, key in [('U0_Ruri_BGE', 'old_rank'), ('J27_Ruri_BGE', 'j_rank'), ('Ruri_Q_only', 'q_rank')]:
            counts = Counter(band(r[key]) for r in chosen)
            funnels.extend(dict(group=group, n=n, ranking=stage, band=b, count=counts[b]) for b in BANDS)
        for policy, key in [('all_D27', 'pool'), ('focus_titles_top20', 'focus')]:
            sizes = [len(r[key]) for r in chosen]
            pool_hits = sum(r['pool_has_target'] for r in chosen)
            hits = sum(bool(r['positives'] & set(r[key])) for r in chosen)
            scopes.append(dict(group=group, n=n, policy=policy, pairs=sum(sizes),
                mean_candidates=sum(sizes)/n, p50=higher_quantile(sizes,.5), p95=higher_quantile(sizes,.95),
                max_candidates=max(sizes), target_in_D27=pool_hits, target_in_scope=hits,
                target_lost_by_scope=pool_hits-hits,
                top10_out_target_in_scope=sum(r['pool_has_target'] and (r['j_rank'] or 301)>10
                    and bool(r['positives'] & set(r[key])) for r in chosen)))
        out = [r for r in chosen if r['pool_has_target'] and (r['j_rank'] or 301)>10]
        missing_before = [r for r in chosen if not r['old_has_target']]
        potentials.append(dict(group=group,n=n,target_missing_D27=sum(not r['pool_has_target'] for r in chosen),
            target_top10_out=len(out),target_at2_10=sum(r['j_rank'] is not None and 2<=r['j_rank']<=10 for r in chosen),
            target_at1=sum(r['j_rank']==1 for r in chosen),
            top10_out_target_article_in_top10=sum(r['target_article_in_top10'] for r in out),
            top10_out_target_article_matched=sum(r['target_article_matched'] for r in out),
            top10_out_matched_best_is_target=sum(r['matched_best'] in r['positives'] for r in out),
            top10_out_matched_best_is_target_and_moves=sum(
                r['matched_best'] in r['positives'] and move_first(r['r27'],r['q'],r['matched_best'])!=r['r27'][:10]
                for r in out),
            baseline_missing_target=len(missing_before),
            baseline_missing_target_in_article_scope=sum(r['target_in_article_scope'] for r in missing_before),
            baseline_missing_target_rescued=sum(r['pool_has_target'] for r in missing_before),
            E_1=sum(r['E_1'] for r in chosen),E_3=sum(r['E_3'] for r in chosen)))
        for role in sorted({r['anchor_role'] for r in chosen}):
            selected = [r for r in chosen if r['anchor_role']==role]
            for present in (False,True):
                sub = [r for r in selected if r['pool_has_target']==present]
                if sub:
                    roles.append(dict(group=group,anchor_role=role,target_in_pool=present,n=len(sub),
                        target_article_matched=sum(r['target_article_matched'] for r in sub),
                        target_title_in_c_body=sum(r['target_title_in_c_body'] for r in sub),
                        target_title_in_c_title=sum(r['target_title_in_c_title'] for r in sub),
                        bridge_registered=sum(r['bridge_registered'] for r in sub),
                        bridge_visible_body=sum(r['bridge_visible_body'] for r in sub),
                        bridge_visible_title=sum(r['bridge_visible_title'] for r in sub)))
        variants = [('J27',None,False)] + [('F_title_'+str(i),v,False) for i,v in enumerate(grid['finite_values'])]
        variants += [('F_matched_only',None,True)]
        for name,value,matched_only in variants:
            changed=gained=lost=hit1=hit10=gain10=loss10=0
            for r in chosen:
                final = r['r27'][:10] if name=='J27' else move_first(r['r27'],r['q'],title_pick(r,value))
                prior = r['r27'][:10]
                p = r['positives']
                old1,new1 = prior[0] in p,final[0] in p
                old10,new10 = bool(set(prior)&p),bool(set(final)&p)
                changed += final != prior
                hit1 += new1; hit10 += new10
                gained += new1 and not old1; lost += old1 and not new1
                gain10 += new10 and not old10; loss10 += old10 and not new10
            interventions.append(dict(group=group,n=n,variant=name,lambda_title=value,
                diagnostic_only=matched_only,changed_top10=changed,target_at1=hit1,target_in_top10=hit10,
                gain_at1=gained,loss_at1=lost,gain_at10=gain10,loss_at10=loss10,
                answer_generation=False,adoption_decided=False))
    return dict(rank_funnel=funnels,scope_summary=scopes,matched_potential=potentials,
                anchor_roles=roles,intervention_summary=interventions,lambda_grid=grid)
