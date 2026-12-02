"""Rule-compliant 2-track environments & RLVR rewards (both enable_thinking=False).

Track 1 (Retrieval Query RL):
  - Input: question + initial retained documents (from Step 6.3/6.4)
  - Output: ONLY a short 2nd-hop search query (or 'NONE' if no extra search is needed)
  - Reward: pure retrieval delta reward based on final TOP10 hit (`after_hit10`) vs non-search (`before_hit10`)
  - Supports configurable placement ('append' | 'insert_rank2' | 'insert_rank1') and retain_k (5/7/8).

Track 2 (Answer GRPO starting from lt001):
  - Input: run019 / step7.1 answer_prompt (or approved step7.1 prompt variant) over 10 documents
  - Output: exact {"answer": ..., "chunk_id": ...} JSON (1 generation per question)
  - Reward: dense EM + char_F1 + final-B citation + joint bonus + Yes/No - bridge-Y shortcut penalty.
"""

from collections import Counter
import json
import math
import random
import re
import unicodedata

from eval_tools import metrics


QUERY_SYSTEM_PROMPT = (
    'あなたは日本語Wikipediaの検索クエリ生成器です。\n'
    '質問と初回資料を読み、最終的な答えを見つけるために追加検索が必要かどうか判断してください。\n'
    '規則:\n'
    '- 初回資料だけで答えが十分に特定できる場合は、NONE とだけ出力してください。\n'
    '- 追加資料が必要な場合（二段質問の中間エンティティが見つかった場合や、比較・はい/いいえ質問のもう一方の対象が不足している場合など）は、'
    '次の検索に最も有効な短い検索クエリ（中間の固有名詞＋知りたい属性など、40文字以内）だけを1行で出力してください。\n'
    '- 解説、記号の装飾、JSON、回答本文は絶対に出力しないでください。'
)

NONE_TOKENS = {'none', 'なし', '不要', '検索不要', 'null', 'skip', 'no'}
QUERY_PREFIX_RE = re.compile(r'^(?:検索クエリ|クエリ|query|search)\s*[:：]\s*', flags=re.IGNORECASE)
SEARCH_TAG_RE = re.compile(r'<search>\s*(.*?)\s*</search>', flags=re.DOTALL | re.IGNORECASE)

ANSWER_PROMPT_VARIANTS = ('P0_run019', 'P1_yesno_ja', 'P2_yesno_direct', 'P3_section_heading')


def format_docs(docs):
    return '\n\n'.join(
        '[chunk_id=%d] %s\n%s' % (d['chunk_id'], d['title'], d['text']) for d in docs
    )


def answer_prompt(question, contexts):
    """Exact byte-for-byte copy of run019 / my_rag_light_2.ipynb step7.1 answer_prompt."""
    context_text = '\n\n'.join(
        ('[chunk_id=%d] %s\n%s' % (c['chunk_id'], c['title'], c['text']) for c in contexts)
    )
    return (
        '次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合はanswer を「資料からは特定できません」、chunk_id を null としてください。\n'
        '回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n'
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        '資料:\n' + context_text + '\n\n質問: ' + question
    )


def make_answer_prompt(question, contexts, variant='P0_run019'):
    """Build step7.1 answer_prompt for a named prompt variant (all rule-compliant prompt edits)."""
    if variant == 'P0_run019':
        return answer_prompt(question, contexts)
    if variant == 'P3_section_heading':
        context_text = '\n\n'.join(
            '[chunk_id=%d] %s / %s\n%s' % (c['chunk_id'], c['title'], str(c['section_heading']).strip(), c['text'])
            if str(c.get('section_heading') or '').strip()
            else '[chunk_id=%d] %s\n%s' % (c['chunk_id'], c['title'], c['text'])
            for c in contexts
        )
        return (
            '次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合はanswer を「資料からは特定できません」、chunk_id を null としてください。\n'
            '回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n'
            '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
            '資料:\n' + context_text + '\n\n質問: ' + question
        )
    context_text = '\n\n'.join(
        ('[chunk_id=%d] %s\n%s' % (c['chunk_id'], c['title'], c['text']) for c in contexts)
    )
    if variant == 'P1_yesno_ja':
        extra = 'はい／いいえで答えられる質問は、answer を「はい」または「いいえ」だけにしてください。\n'
    elif variant == 'P2_yesno_direct':
        extra = (
            'はい／いいえで答えられる質問は、answer を「はい」または「いいえ」だけにしてください。\n'
            '複数段の質問では途中の人物名・作品名ではなく最終的な答えを短く返してください。\n'
        )
    else:
        raise ValueError(f'unknown_answer_prompt_variant_{variant}')
    return (
        '次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合はanswer を「資料からは特定できません」、chunk_id を null としてください。\n'
        + extra
        + '回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n'
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        '資料:\n' + context_text + '\n\n質問: ' + question
    )


def build_query_messages(question, initial_docs):
    """Build chat messages for Track 1 (pure search-query generation, enable_thinking=False)."""
    user_text = (
        '質問: ' + question + '\n\n'
        '初回資料:\n' + format_docs(initial_docs) + '\n\n'
        '追加検索クエリ（不要なら NONE）:'
    )
    return [
        {'role': 'system', 'content': QUERY_SYSTEM_PROMPT},
        {'role': 'user', 'content': user_text},
    ]


def parse_query_output(raw):
    """Parse Track 1 model output into action ('none' | 'search'), cleaned query, and clean_format flag."""
    text = raw or ''
    if '</think>' in text:
        text = text.rsplit('</think>', 1)[1]
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return dict(action='none', query=None, clean_format=False)

    first = lines[0]
    m_tag = SEARCH_TAG_RE.search(first)
    if m_tag:
        first = m_tag.group(1).strip()
    first = QUERY_PREFIX_RE.sub('', first).strip()
    first = first.strip('「」『』"\'`')
    first = ' '.join(first.split())

    has_json = '{' in text or '}' in text
    multi_line = len(lines) > 1

    norm_low = unicodedata.normalize('NFKC', first).lower().strip('。.,!！?？')
    if not first or norm_low in NONE_TOKENS:
        return dict(action='none', query=None, clean_format=(not has_json and not multi_line and bool(first)))

    clean = (not has_json) and (not multi_line) and (2 <= len(first) <= 60)
    return dict(action='search', query=first[:80], clean_format=clean)


def merge_top10_ids(orig_top10_ids, extra_ids, *, retain_k=7, total_k=10, placement='append'):
    """Merge retained original docs + extra retrieved docs into total_k unique IDs.

    placement:
      - 'append':       orig[:retain_k] + extra[:slots] + backfill
      - 'insert_rank2': [orig[0]] + extra[:slots] + orig[1:retain_k] + backfill
      - 'insert_rank1': extra[:1] + orig[:retain_k] + extra[1:slots] + backfill
    """
    orig = list(orig_top10_ids)
    if not extra_ids:
        return orig[:total_k]
    slots = max(0, total_k - retain_k)
    kept = orig[:retain_k]
    kept_set = set(kept)
    new_extra = []
    for cid in extra_ids:
        if len(new_extra) >= slots:
            break
        if cid not in kept_set and cid not in new_extra:
            new_extra.append(cid)

    if placement == 'append':
        candidate_seq = kept + new_extra + orig[retain_k:]
    elif placement == 'insert_rank2':
        head = kept[:1]
        rest_kept = kept[1:]
        candidate_seq = head + new_extra + rest_kept + orig[retain_k:]
    elif placement == 'insert_rank1':
        candidate_seq = new_extra[:1] + kept + new_extra[1:] + orig[retain_k:]
    else:
        raise ValueError(f'unknown_placement_{placement}')

    out = []
    seen = set()
    for cid in candidate_seq:
        if len(out) >= total_k:
            break
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out[:total_k]


def _norm_text(text):
    return unicodedata.normalize('NFKC', text or '').lower()


def _char_ngrams(text, n=2):
    cleaned = re.sub(r'\s+', '', _norm_text(text))
    if not cleaned:
        return []
    if len(cleaned) < n:
        return [cleaned]
    return [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]


def _query_terms(query):
    """Split Japanese/ASCII query into meaningful substrings and character bigrams."""
    norm = _norm_text(query)
    spans = re.findall(r'[a-z0-9]+|[一-龥々ヶァ-ヴー]{2,}|[ぁ-ん]{2,}', norm)
    bigrams = _char_ngrams(norm, 2)
    return spans, bigrams


class PoolRetriever:
    """Sub-millisecond in-memory retriever over a pre-fetched TOP300 candidate pool."""

    def __init__(self, pool_docs, k1=1.2, b=0.75):
        self.docs = list(pool_docs)
        self.by_id = {d['chunk_id']: d for d in self.docs}
        self.k1 = k1
        self.b = b
        self._titles = [_norm_text(d.get('title', '')) for d in self.docs]
        self._title_clean = [re.sub(r'\s*\([^)]*\)\s*$', '', t).strip() for t in self._titles]
        self._doc_bigrams = []
        df = Counter()
        lengths = []
        for d, title in zip(self.docs, self._titles):
            bgs = _char_ngrams(title, 2) * 3 + _char_ngrams(d.get('text', ''), 2)
            tf = Counter(bgs)
            self._doc_bigrams.append(tf)
            lengths.append(sum(tf.values()))
            for gram in tf:
                df[gram] += 1
        self._lengths = lengths
        self._avgdl = (sum(lengths) / len(lengths)) if lengths else 1.0
        n_docs = len(self.docs)
        self._idf = {
            gram: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for gram, freq in df.items()
        }

    def search(self, query, *, exclude_ids=(), top_k=5):
        excluded = set(exclude_ids)
        spans, q_bigrams = _query_terms(query)
        q_norm = _norm_text(query)
        q_tf = Counter(q_bigrams)
        scored = []
        for idx, doc in enumerate(self.docs):
            cid = doc['chunk_id']
            if cid in excluded:
                continue
            tf = self._doc_bigrams[idx]
            dl = self._lengths[idx]
            bm25 = 0.0
            for gram, qcount in q_tf.items():
                f = tf.get(gram, 0)
                if not f:
                    continue
                idf = self._idf.get(gram, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(self._avgdl, 1.0))
                bm25 += qcount * idf * (f * (self.k1 + 1.0) / denom)

            title = self._title_clean[idx]
            title_bonus = 0.0
            if title and len(title) >= 2:
                if title in q_norm:
                    title_bonus += 8.0 + min(len(title), 12) * 0.4
                else:
                    matched_spans = sum(1 for sp in spans if len(sp) >= 2 and sp in title)
                    if matched_spans:
                        title_bonus += 2.5 * matched_spans

            body_norm = _norm_text(doc.get('text', ''))
            body_bonus = sum(1.0 for sp in spans if len(sp) >= 2 and sp in body_norm)
            total = bm25 + title_bonus + body_bonus
            scored.append((total, -idx, doc))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item[2] for item in scored[:top_k]]


def _has_required_evidence(doc_ids, question_kind, a_set, b_set):
    s = set(doc_ids)
    if question_kind in ('comparison', 'yesno'):
        return int((not a_set or bool(a_set & s)) and (not b_set or bool(b_set & s)))
    return int(bool(b_set & s))


def compute_query_reward(
    *,
    orig_top10_ids,
    extra_top20_ids,
    question_kind,
    a_chunk_ids=(),
    b_chunk_ids=(),
    bridge_names=(),
    parsed_query,
    unanswerable=False,
    retain_k=7,
    placement='append',
):
    """Pure retrieval delta reward for Track 1 based strictly on final TOP10 hit vs non-search (NONE).

    Key guarantees:
      - If original TOP10 ALREADY contains required evidence (even at ranks retain_k+1..10),
        NONE earns +1.00, searching & keeping earns +0.60, and searching & losing earns -0.30.
      - If original TOP10 is MISSING required evidence, NONE earns 0.00, while searching & rescuing
        into final TOP10 earns 0.85..1.00 (with TOP20/bridge shaping for dense gradient).
    """
    orig10 = list(orig_top10_ids[:10])
    slots = max(1, 10 - retain_k)
    extra_top = list(extra_top20_ids[:slots])
    extra_20 = list(extra_top20_ids[:20])
    a_set = set(a_chunk_ids)
    b_set = set(b_chunk_ids)

    action = parsed_query['action']
    query = parsed_query.get('query') or ''
    clean = bool(parsed_query.get('clean_format'))
    new_top10 = merge_top10_ids(
        orig10, extra_top if action == 'search' else [], retain_k=retain_k, total_k=10, placement=placement
    )

    q_norm = metrics.normalize_answer(query)
    named_bridge = bool(
        q_norm and any(metrics.normalize_answer(y) and metrics.normalize_answer(y) in q_norm for y in bridge_names)
    )

    if unanswerable:
        before_hit10 = 0
        after_hit10 = 0
        hit20 = 0
        needed = 0
        base = 1.00 if action == 'none' else 0.40
    else:
        before_hit10 = _has_required_evidence(orig10, question_kind, a_set, b_set)
        after_hit10 = _has_required_evidence(new_top10, question_kind, a_set, b_set)
        needed = int(before_hit10 == 0 and bool(b_set or a_set))

        if question_kind in ('comparison', 'yesno'):
            head_set = set(orig10[:retain_k])
            target_set = (a_set if (a_set and not (a_set & head_set)) else set()) | (
                b_set if (b_set and not (b_set & head_set)) else set()
            )
            if not target_set:
                target_set = a_set | b_set
        else:
            target_set = b_set

        hit20 = int(after_hit10 == 1 or bool(target_set & set(extra_20)))

        if before_hit10 == 1:
            # Evidence ALREADY in orig TOP10: NONE strictly dominates unnecessary search!
            if action == 'none':
                base = 1.00
            elif after_hit10 == 1:
                base = 0.60
            else:
                base = -0.30
        else:
            # Evidence MISSING from orig TOP10: search that rescues into TOP10 wins!
            if action == 'none':
                base = 0.00
            elif after_hit10 == 1:
                rank = next((i for i, cid in enumerate(extra_top, 1) if cid in target_set), slots)
                base = 0.85 + 0.15 * (slots + 1 - rank) / slots
            elif bool(target_set & set(extra_20)):
                base = 0.45 if named_bridge else 0.35
            elif named_bridge:
                base = 0.20
            else:
                base = 0.00

    penalty = 0.0 if clean else -0.20
    total = round(max(-0.50, base + penalty), 4)
    return dict(
        total=total,
        before_hit10=before_hit10,
        hit10=after_hit10,
        delta_hit10=after_hit10 - before_hit10,
        hit20=hit20,
        needed=needed,
        used_search=int(action == 'search'),
        clean_format=int(clean),
        named_bridge=int(named_bridge),
        new_top10=new_top10,
    )


def build_answer_context_ids(row, rng=None, *, total_k=10):
    """Build 10-chunk context list for Track 2 Answer GRPO.

    If `row` already carries production `rt003_top10` (or `natural_top10`), preserves that
    production distribution directly; otherwise builds from `pool_ids`.
    """
    if rng is None:
        rng = random.Random(42)
    if row.get('rt003_top10'):
        return list(row['rt003_top10'][:total_k])

    pool = list(row.get('pool_ids') or [])
    if row.get('unanswerable'):
        return pool[:total_k]

    a_ids = [cid for cid in (row.get('a_ids') or []) if cid in pool] or list(row.get('a_ids') or [])
    b_ids = [cid for cid in (row.get('b_ids') or []) if cid in pool] or list(row.get('b_ids') or [])
    kind = row.get('kind', 'single')

    must_have = []
    if kind in ('comparison', 'yesno', 'bridge') and a_ids:
        must_have.append(a_ids[0])
    if b_ids:
        b_cid = b_ids[0]
        if b_cid not in must_have:
            must_have.append(b_cid)

    base = list(pool[:total_k])
    for cid in must_have:
        if cid not in base:
            if len(base) < total_k:
                base.append(cid)
            else:
                for idx in range(len(base) - 1, -1, -1):
                    if base[idx] not in must_have:
                        base[idx] = cid
                        break

    if b_ids and b_ids[0] in base and len(base) >= 2:
        b_cid = b_ids[0]
        rank1_prob = 0.50 if kind == 'single' else 0.35
        target_pos = 0 if rng.random() < rank1_prob else rng.randint(1, len(base) - 1)
        cur_pos = base.index(b_cid)
        if cur_pos != target_pos:
            base[cur_pos], base[target_pos] = base[target_pos], base[cur_pos]

    return list(dict.fromkeys(base))[:total_k]


def parse_strict_answer(raw):
    """Parse JSON answer strictly (matching step7.2) with fallback extraction for partial credit diagnostics."""
    text = (raw or '').strip()
    strict_ok = False
    answer, cid = None, None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and set(obj.keys()) == {'answer', 'chunk_id'}:
            ans_v = obj['answer']
            cid_v = obj['chunk_id']
            if isinstance(ans_v, str) and (cid_v is None or (isinstance(cid_v, int) and not isinstance(cid_v, bool) and cid_v >= 0)):
                strict_ok = True
                answer, cid = ans_v, cid_v
    except json.JSONDecodeError:
        pass
    if not strict_ok:
        answer, cid = metrics.parse_answer(text)
    return dict(answer=answer, chunk_id=cid, strict_json=strict_ok)


def strict_yesno_of(answer):
    """Strict Yes/No normalization accepting ONLY exact はい/いいえ/yes/no (no loose prefix match)."""
    norm = metrics.normalize_answer(answer)
    if norm in ('はい', 'yes'):
        return 'yes'
    if norm in ('いいえ', 'no'):
        return 'no'
    return None


def compute_answer_reward(
    *,
    raw,
    gold_answer,
    gold_aliases=(),
    question_kind,
    context_ids,
    a_chunk_ids=(),
    b_chunk_ids=(),
    bridge_names=(),
    unanswerable=False,
    strict_yesno=True,
):
    """Dense RLVR reward for Track 2 Answer GRPO (lt001 baseline, enable_thinking=False)."""
    parsed = parse_strict_answer(raw)
    answer = parsed['answer']
    cid = parsed['chunk_id']
    strict_json = parsed['strict_json']

    displayed = set(context_ids)
    final_set = set(b_chunk_ids)
    all_set = set(a_chunk_ids) | final_set

    valid_cid = cid is None or cid in displayed
    pred = metrics.normalize_answer(answer)
    golds = {metrics.normalize_answer(g) for g in (gold_answer, *gold_aliases)} - {''}
    is_abstain = metrics.is_abstention(answer)

    r_fmt = 0.05 if (strict_json and valid_cid) else -0.20

    if unanswerable:
        em = int(is_abstain)
        f1 = float(em)
        cite_hit = int(cid is None and valid_cid)
        r_shortcut = 0.0
    elif question_kind == 'yesno':
        gold_yn = {metrics.yesno_of(g) for g in golds} - {None}
        if strict_yesno:
            yn_pred = strict_yesno_of(answer)
        else:
            yn_pred = metrics.yesno_of(pred) if (pred and not is_abstain and pred != 'none') else None
        em = int(yn_pred is not None and yn_pred in gold_yn)
        f1 = float(em)
        cite_hit = int(valid_cid and cid is not None and cid in all_set)
        r_shortcut = 0.0
    else:
        em = int(bool(pred) and not is_abstain and pred in golds)
        f1 = 0.0 if (not pred or is_abstain or not golds) else max(metrics.lcs_f1(pred, g) for g in golds)
        if question_kind == 'comparison':
            cite_hit = int(valid_cid and cid is not None and cid in all_set)
        else:
            cite_hit = int(valid_cid and cid is not None and cid in final_set)
        bridge_norms = {metrics.normalize_answer(y) for y in bridge_names if y} - golds
        answered_bridge = bool(pred and not is_abstain and pred in bridge_norms)
        r_shortcut = -0.25 if answered_bridge else 0.0

    r_ans = 0.55 * (0.5 * em + 0.5 * f1)
    r_cite = 0.25 * cite_hit
    r_joint = 0.15 if (em == 1 and cite_hit == 1) else 0.0
    total = round(max(-0.45, r_fmt + r_ans + r_cite + r_joint + r_shortcut), 4)
    return dict(
        total=total,
        em=em,
        f1=round(f1, 4),
        cite_hit=cite_hit,
        valid_format=int(strict_json and valid_cid),
        shortcut_penalty=r_shortcut,
    )
