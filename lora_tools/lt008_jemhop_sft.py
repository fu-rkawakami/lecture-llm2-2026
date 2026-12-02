"""Shared JEMHopQA bridge-case builders and holdout-guard helpers."""

from itertools import permutations

from eval_tools import metrics
from lora_tools import bridge_answer_data as guard_mod


JHA_DIR_REL = 'jemhop_analysis/jha001'


def _unpack_case(obj):
    """Accept either a case dict `{'item': ..., 'parent': ...}` or a raw `item` dict."""
    if isinstance(obj, dict) and 'item' in obj and isinstance(obj['item'], dict):
        return obj['item'], obj.get('parent')
    return obj, None


def _case_gold_keys(obj, doc_store):
    """Extract normalized questions, ALL gold article aliases (all facts), and ALL gold chunk IDs."""
    item, parent = _unpack_case(obj)
    qs = set()
    arts = set()
    cids = set()

    for q in (item.get('question'), parent.get('question') if isinstance(parent, dict) else None):
        qnorm = metrics.normalize_answer(q)
        if qnorm:
            qs.add(qnorm)

    for key in ('titles', 'articles', 'pages'):
        for t in (item.get(key) or ()):
            arts.update(guard_mod.aliases(t))
        if isinstance(parent, dict):
            for t in (parent.get(key) or ()):
                arts.update(guard_mod.aliases(t))

    for hop in (item.get('hops') or ()):
        for cid in hop:
            cids.add(int(cid))
    if isinstance(parent, dict):
        for key in ('a_ids', 'b_ids'):
            for cid in (parent.get(key) or ()):
                cids.add(int(cid))

    for cid_i in list(cids):
        doc = doc_store.get(cid_i)
        if doc and doc.get('title'):
            arts.update(guard_mod.aliases(doc['title']))

    return guard_mod.Guard(questions=qs, articles=arts, chunks=cids)


def build_holdout_guard(holdout_cases, doc_store):
    """Build a real `Guard` from holdout questions, gold article aliases, and gold chunk IDs."""
    guard = guard_mod.Guard()
    for obj in holdout_cases:
        guard.merge(_case_gold_keys(obj, doc_store))
    return guard


def _holdout_a_b_sets(obj):
    item, parent = _unpack_case(obj)
    hops = item.get('hops') or ()
    b_set = {int(c) for c in hops[-1]} if hops else set()
    a_set = {int(c) for h in hops[:-1] for c in h} if len(hops) >= 2 else set()
    if isinstance(parent, dict):
        if parent.get('a_ids'):
            a_set.update(int(c) for c in parent['a_ids'])
        if parent.get('b_ids'):
            b_set.update(int(c) for c in parent['b_ids'])
    return a_set, b_set


def _find_terminal_fact_index(facts, answer):
    """Identify the unique fact index whose normalized values equal the gold answer (supports 2- & 3-fact bridges)."""
    label = metrics.normalize_answer(answer)
    if not label or len(facts) < 2:
        return None
    exact = [
        i for i, f in enumerate(facts)
        if {metrics.normalize_answer(v) for v in (f.get('values') or ()) if metrics.normalize_answer(v)} == {label}
    ]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1 and len(facts) <= 5:
        titles = [metrics.normalize_answer(f.get('entity')) for f in facts]
        vals = [{metrics.normalize_answer(v) for v in (f.get('values') or ())} for f in facts]
        cands = set(exact)
        terminals = {
            p[-1]
            for p in permutations(range(len(facts)))
            if p[-1] in cands and all(titles[b] in vals[a] for a, b in zip(p, p[1:]))
        }
        if len(terminals) == 1:
            return next(iter(terminals))
    return None


def build_bridge_case_from_match(sid, qa, match_row, *, source_bucket=None, existing_titles=()):
    """Build a unified per-fact bridge case from `matches.jsonl` (used identically for `v1_train` 54q & `outer_train`).

    Enforces:
      - `len(facts) >= 2`
      - Every fact has non-empty corpus `body` chunk IDs
      - Unique terminal fact whose normalized `values` equal the normalized gold answer
      - Per-fact `hops` and aligned `fact_values` preserved without collapsing intermediate facts
    """
    facts = match_row.get('facts') or []
    if len(facts) < 2:
        return None, 'fewer_than_two_facts'
    has_all_body = all(bool(f.get('body')) for f in facts)
    if not has_all_body:
        return None, 'missing_fact_body'
    end = _find_terminal_fact_index(facts, qa.get('answer'))
    if end is None:
        return None, 'terminal_value_mismatch'
    articles = sorted(
        {name for f in facts for name in (f.get('title'), f.get('entity')) if name}
        | {t for t in (existing_titles or ()) if t}
    )
    pages = sorted({str(p) for p in (qa.get('page_ids') or ()) if str(p).isdigit()})
    ordered_facts = [f for i, f in enumerate(facts) if i != end] + [facts[end]]
    hops = [sorted({int(c) for c in f['body']}) for f in ordered_facts]
    fact_values = [[str(v) for v in (f.get('values') or ()) if str(v).strip()] for f in ordered_facts]
    all_body_cids = sorted({cid for h in hops for cid in h})
    bucket = str(source_bucket or f'outer_train_{len(facts)}fact')
    item = dict(
        sid=str(sid),
        question=str(qa['question']),
        answer=str(qa['answer']),
        articles=articles,
        pages=pages,
        group='jemhop:compositional',
        source_bucket=bucket,
        n_facts=len(facts),
        hops=hops,
        fact_values=fact_values,
    )
    parent = dict(
        sid=str(sid),
        question=str(qa['question']),
        answer=str(qa['answer']),
        articles=articles,
        pages=pages,
        a_ids=sorted({cid for h in hops[:-1] for cid in h}),
        b_ids=hops[-1],
    )
    return dict(item=item, parent=parent, all_body_cids=all_body_cids), None


# Backward-compatible alias
build_outer_train_bridge_case = build_bridge_case_from_match
