"""Build & audit `synth_mh_v5_clean_gate.json` using mechanical rule-based composition and surface filters,
zero-leakage against holdout53 + ed004_val_206 + niilc_128 + es002_492).

Runs in ~45s on Colab CPU and saves clean corpus-grounded + AutoWiki-passage 2-hop items.
"""
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
import time
import unicodedata

ROOT = Path('/content/drive/MyDrive/10.学習/LLM2_2026/最終課題')
LOCAL_DATA = '/content/rag_data'
OUT = ROOT / 'rerank/qr001_v2_gate'
PRIV = OUT / 'private'
PRIV.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq

from encoder_tools import et004b_full_eval as fev
from eval_tools import datasets as d
from lora_tools import bridge_data as bd, bridge_data_runtime as bdr
from rerank_tools import qr001_query_rewriter as qr, rt008_train_eval as rt8
from retrieval_tools import check
from rewrite_tools import core as rw_core

t0 = time.monotonic()

# 1. Strict rock-solid Japanese first-question -> description patterns (ZERO noun-as-verb bugs!)
CLEAN_FIRST_PATTERNS = [
    ('v4_school', re.compile(r'^(?P<subj>.+?)(?:は|が)どこの(?P<kind>大学|高校|高等学校|中学校|小学校|学校|専門学校|大学院)(?:を|に)(?P<verb>卒業した|卒業しました|出た|出ました|中退した|修了した|進学した|入学した)(?:のですか|んですか|ですか|でしょうか|か)?[？?]$')),
    ('v4_origin', re.compile(r'^(?P<subj>.+?)(?:は|が)どこの(?:出身|出身地|出生地)(?:ですか|でしょうか|でしょう|か)?[？?]$')),
    ('v4_born', re.compile(r'^(?P<subj>.+?)(?:は|が)どこで(?P<verb>生まれた|誕生した|設立された|結成された|創業された|創設された|開かれた|開催された|製造された|作られた|撮影された|収録された|亡くなった|死去した|没した)(?:のですか|んですか|ですか|でしょうか|か)?[？?]$')),
    ('v4b_loc_ni', re.compile(r'^(?P<subj>.+?)(?:は|が)どこに(?P<verb>ある|あります|位置する|位置している|所在する|所在している|存在する|本社を置く|本部を置く|本拠地を置く|建てられた|建設された|属する|属している|所属する|所属している)(?:のですか|んですか|ですか|でしょうか|か)?[？?]$')),
    ('v4b_dono_verb', re.compile(r'^(?P<subj>.+?)(?:は|が)どの(?P<noun>国|都道府県|都市|県|州|地域|チーム|球団|クラブ|政党|組織|団体|事務所|レーベル)(?:に|で)(?P<verb>所属している|所属する|所属していた|位置している|位置する|ある|所在する|属する|属している|活動している|活動していた)(?:のですか|んですか|ですか|でしょうか|か)?[？?]$')),
]

HOMONYM_TRAP_RE = re.compile(r'略称|通称|愛称|別名|読み方|仮名|漢字表記|英語表記|別称|頭文字')
NEXT_PARTICLE_RE = re.compile(r'^(?:[のはがにでをへとやも、,？?」』]|から|まで|より|について|において|における|に対して|にとって|による|により|という|といった|とは)')
PREV_ALLOWED_END_RE = re.compile(r'(?:^|[のはがにでをへとやも、,「『（( ])$')
ROLE_PREFIX_RE = re.compile(r'(?:株式会社|有限会社|合同会社|財団法人|社団法人|学校法人|県立|市立|国立|私立|公立|大学|高校|中学|映画|小説|漫画|アニメ|ドラマ|テレビ|歌手|俳優|女優|選手|監督|首相|大統領|市長|知事|県|市|区|町|村|初代|元|旧|新|大|小)$')
DUP_PARTICLE_RE = re.compile(r'のの|がが|はは|をを|にに|でで|とと|からから|までまで|場所場所|人物人物|大学大学')


def make_clean_description(question):
    q = str(question or '').strip()
    if HOMONYM_TRAP_RE.search(q):
        return None, None, 'homonym_trap'
    desc, reason = bd.rules['make_description'](q)
    if desc is not None:
        return desc, 'base_desc', None
    for pat_name, rx in CLEAN_FIRST_PATTERNS:
        m = rx.match(q)
        if not m:
            continue
        gd = m.groupdict()
        subj = gd['subj'].strip()
        if pat_name == 'v4_school':
            verb = gd['verb'].replace('卒業しました', '卒業した').replace('出ました', '出た')
            return f"{subj}が{verb}{gd['kind']}", pat_name, None
        if pat_name == 'v4_origin':
            return f"{subj}の出身地", pat_name, None
        if pat_name == 'v4_born':
            return f"{subj}が{gd['verb']}場所", pat_name, None
        if pat_name == 'v4b_loc_ni':
            verb = gd['verb'].replace('あります', 'ある')
            return f"{subj}が{verb}場所", pat_name, None
        if pat_name == 'v4b_dono_verb':
            return f"{subj}が{gd['verb']}{gd['noun']}", pat_name, None
    return None, None, reason or 'first_question_form'


def first_cand_clean(row, title_lookup):
    y = title_lookup.get(rw_core.title_key(row['answer']))
    if y is None:
        return None, 'answer_not_title'
    if rw_core.title_key(y) == rw_core.title_key(row['x']):
        return None, 'answer_is_own_article'
    if bd.rules['_DATE_TITLE_RE'].match(unicodedata.normalize('NFKC', y)):
        return None, 'answer_is_date'
    if len(rw_core.base_title(y)) < 2:
        return None, 'bridge_too_short'
    desc, pat, reason = make_clean_description(row['question'])
    if reason or not desc:
        return None, reason or 'first_question_form'
    nd, bx = rw_core.normalize_answer(desc), rw_core.normalize_answer(rw_core.base_title(row['x']))
    if not 4 <= len(desc) <= 40:
        return None, 'description_length'
    if rw_core.normalize_answer(rw_core.base_title(y)) in nd:
        return None, 'bridge_in_description'
    if bx not in nd:
        return None, 'description_without_x'
    if nd == bx:
        return None, 'description_only_x'
    if bd.rules['has_passage_word'](desc.replace(rw_core.base_title(row['x']), '')):
        return None, 'refers_to_context'
    return dict(row, y=y, description=desc, first_pattern=pat), None


def second_cand_clean(row):
    q, y = row['question'].strip(), row['x']
    bridge = rw_core.base_title(y)
    if bridge not in q:
        return None, 'bridge_not_literal_in_second'
    na, ny = rw_core.normalize_answer(row['answer']), rw_core.normalize_answer(bridge)
    if not q.endswith(('？', '?')):
        return None, 'second_not_question'
    if na in ('はい', 'いいえ', 'yes', 'no'):
        return None, 'answer_yesno'
    if not 1 <= len(na) <= 80:
        return None, 'answer_length'
    if ny in na:
        return None, 'answer_has_bridge'
    span, reason = bd.rules['find_bridge'](q, y)
    if reason:
        return None, reason
    s, e = span
    before, after = q[:s], q[e:]
    # STRICT particle/boundary checks (v4b-grade + tighter!)
    if not NEXT_PARTICLE_RE.match(after):
        return None, 'bridge_next_nonparticle'
    if before and (not PREV_ALLOWED_END_RE.search(before) or ROLE_PREFIX_RE.search(before)):
        return None, 'bridge_prev_role_or_compound'
    if bd.rules['has_passage_word'](before + after):
        return None, 'refers_to_context'
    if na and na in rw_core.normalize_answer(q):
        return None, 'answer_in_question'
    return dict(row, question=q, y=y, span=list(span)), None


prot_arts, prot_cids, prot_qs, prot_meta = qr._build_strict_article_protection(ROOT, local_data=LOCAL_DATA)
title_index = fev._open_prebuilt_title_index(ROOT, Path(LOCAL_DATA) / 'et004b_eval_scratch')
reader = rt8._prepare_chunk_reader(LOCAL_DATA)

v4b_rows = check.read_json(ROOT / 'synth/synth_mh_v4b.json')
existing_q_norms = {rw_core.normalize_answer(r['question']) for r in v4b_rows}
existing_pairs = {
    ((r.get('source') or {}).get('first', {}).get('src_id'), (r.get('source') or {}).get('second', {}).get('src_id'))
    for r in v4b_rows
}

all_titles = [row[0] for row in title_index.db.execute('SELECT title FROM titles')]
title_lookup, ambiguous = bd.unique_titles(all_titles)
title_to_cids = defaultdict(list)
for cid, title in title_index.db.execute('SELECT cid, title FROM chunks ORDER BY cid'):
    title_to_cids[title].append(int(cid))

files = bdr.source_files()
by_first_in = defaultdict(list)
by_first_out = defaultdict(list)
by_second = defaultdict(list)
f_counts = Counter()
s_counts = Counter()

for name, ppath in files.items():
    offset = 0
    pf = pq.ParquetFile(ppath)
    for batch in pf.iter_batches(batch_size=4096, columns=['title', 'query', 'answer', 'text']):
        for idx, raw in enumerate(batch.to_pylist(), offset):
            raw_title = (raw.get('title') or '').strip()
            q_txt = (raw.get('query') or '').strip()
            a_txt = (raw.get('answer') or '').strip()
            p_txt = raw.get('text') or ''
            if not (raw_title and q_txt and a_txt and p_txt):
                continue
            tk = rw_core.title_key(raw_title)
            if tk in ambiguous:
                continue
            x_in_corpus = tk in title_lookup
            x = title_lookup[tk] if x_in_corpus else raw_title
            if qr.canon_article_key(x) in prot_arts or d.question_key(q_txt) in prot_qs:
                continue
            src_id = f'{name}:{idx}'
            row = dict(x=x, x_in_corpus=x_in_corpus, question=q_txt, answer=a_txt, passage=p_txt, src_id=src_id,
                       priority=rw_core.stable_hash([42, src_id]))
            fc, freason = first_cand_clean(row, title_lookup)
            if fc is not None:
                if qr.canon_article_key(fc['y']) not in prot_arts:
                    f_counts['ok_in' if x_in_corpus else 'ok_out'] += 1
                    f_counts[f"pat:{fc['first_pattern']}"] += 1
                    bd.keep(by_first_in if x_in_corpus else by_first_out, fc['y'], fc, 15)
            else:
                f_counts[freason] += 1
            if x_in_corpus:
                sc, sreason = second_cand_clean(row)
                if sc is not None:
                    s_counts['ok'] += 1
                    bd.keep(by_second, x, sc, 15)
                else:
                    s_counts[sreason] += 1
        offset += batch.num_rows

shared_ys = sorted((set(by_first_in.keys()) | set(by_first_out.keys())) & set(by_second.keys()),
                   key=lambda t: rw_core.stable_hash([42, t]))
print(f'[clean_v5] Scanned AutoWiki in {time.monotonic()-t0:.1f}s: first_in={f_counts["ok_in"]}, first_out={f_counts["ok_out"]}, '
      f'second_ok={s_counts["ok"]} (dropped next_nonp={s_counts["bridge_next_nonparticle"]}, prev_role={s_counts["bridge_prev_role_or_compound"]}), shared_Y={len(shared_ys)}', flush=True)

# Assemble up to 4 diverse pairs per Y (prefer x_in_corpus first, then x_out_corpus; max 1 per first_src_id for max diversity!)
MAX_PER_Y = 4
cand_pairs = []
seen_q = set(existing_q_norms)
for y in shared_ys:
    f_in = sorted(by_first_in.get(y, []), key=lambda r: (0 if r['first_pattern'] != 'base_desc' else 1, r['priority']))
    f_out = sorted(by_first_out.get(y, []), key=lambda r: (0 if r['first_pattern'] != 'base_desc' else 1, r['priority']))
    firsts = (f_in + f_out)[:16]
    seconds = sorted(by_second[y], key=lambda r: r['priority'])[:12]
    bridge = rw_core.base_title(y)
    used_f, used_s = set(), set()
    y_added = 0
    for f in firsts:
        if y_added >= MAX_PER_Y or f['src_id'] in used_f:
            continue
        if rw_core.normalize_answer(bridge) not in rw_core.normalize_answer(f['passage']):
            continue
        for s in seconds:
            if y_added >= MAX_PER_Y or s['src_id'] in used_s or (f['src_id'], s['src_id']) in existing_pairs:
                continue
            q_comp, creason = bd.rules['compose'](f, s, [rw_core.normalize_answer(f['passage'])], seen_q)
            if creason or not q_comp or len(q_comp) > 85 or len(q_comp) < 12:
                continue
            if DUP_PARTICLE_RE.search(q_comp) or d.question_key(q_comp) in prot_qs:
                continue
            cand_pairs.append((f, s, q_comp, bridge, y))
            seen_q.add(rw_core.normalize_answer(q_comp))
            used_f.add(f['src_id'])
            used_s.add(s['src_id'])
            y_added += 1
            break  # 1 pair per first_src_id -> maximum X diversity!

print(f'[clean_v5] Candidate pairs before grounding: {len(cand_pairs)} '
      f'(x_in={sum(1 for x in cand_pairs if x[0]["x_in_corpus"])}, x_out={sum(1 for x in cand_pairs if not x[0]["x_in_corpus"])})', flush=True)

# Hydrate corpus chunks for x_in_corpus + all Hop-B chunks!
need_cids = set()
for f, s, _, _, y in cand_pairs:
    if f['x_in_corpus']:
        need_cids.update(title_to_cids.get(f['x'], [])[:8])
    need_cids.update(title_to_cids.get(y, [])[:4])
docs_map = reader.get(need_cids)

clean_items = []
pat_counts = Counter()
drops = Counter()
mentions_cache_cid = {}

for f, s, q_comp, bridge, y in cand_pairs:
    b_cands = [c for c in title_to_cids.get(y, [])[:4] if c in docs_map and c not in prot_cids]
    if not b_cands:
        drops['no_b_chunk'] += 1
        continue
    na = rw_core.normalize_answer(s['answer'])
    best_b = next((c for c in b_cands if na and na in rw_core.normalize_answer(docs_map[c]['text'])), b_cands[0])
    if f['x_in_corpus']:
        a_cands = [c for c in title_to_cids.get(f['x'], [])[:8] if c in docs_map and c not in prot_cids]
        f_grams = rw_core.char_bigrams(f['passage'])
        b_norm = rw_core.normalize_answer(bridge)
        best_a, best_ov = None, -1.0
        for cid in a_cands:
            doc = docs_map[cid]
            if b_norm not in rw_core.normalize_answer(doc['text']):
                continue
            ov = len(f_grams & rw_core.char_bigrams(doc['text'])) / max(1, min(len(f_grams), len(rw_core.char_bigrams(doc['text']))))
            if ov > best_ov:
                best_ov, best_a = ov, cid
        if best_a is None or best_ov < 0.35:
            drops['hop_a_not_grounded'] += 1
            continue
        anc_doc = docs_map[best_a]
        if len(na) >= 2 and na in rw_core.normalize_answer(anc_doc['text']):
            drops['answer_in_a'] += 1
            continue
        if best_a not in mentions_cache_cid:
            ms = title_index.mentions(anc_doc['text'], anc_doc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS)
            mentions_cache_cid[best_a] = qr.select_candidate_entities(ms, anchor_title=anc_doc['title'], max_candidates=40)
        c40 = mentions_cache_cid[best_a]
        anc_title, anc_text, anc_cid = anc_doc['title'], anc_doc['text'], int(best_a)
    else:
        # Out-of-corpus X: use AutoWiki Wikipedia passage directly, strictly verified with title_index.mentions!
        anc_title, anc_text, anc_cid = f['x'], f['passage'], None
        if len(na) >= 2 and na in rw_core.normalize_answer(anc_text):
            drops['answer_in_a'] += 1
            continue
        ms = title_index.mentions(anc_text, anc_title, fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS)
        c40 = qr.select_candidate_entities(ms, anchor_title=anc_title, max_candidates=40)

    if not qr.entity_in_candidates(bridge, c40, min_chars=2):
        drops['y_not_in_40list'] += 1
        continue
    if not qr.entity_in_text(bridge, anc_text[:700], min_chars=2):
        drops['y_after_700'] += 1
        continue
    chk_cids = ([anc_cid] if anc_cid is not None else []) + [best_b]
    if qr._has_leak([f['x'], y, bridge, anc_title, docs_map[best_b]['title']], chk_cids, q_comp, prot_arts, prot_cids, prot_qs):
        drops['leak_blocked'] += 1
        continue

    clean_items.append(dict(
        sid=f'synth_mh_v5c-{len(clean_items)+1:05d}',
        x_in_corpus=bool(f['x_in_corpus']),
        first_pattern=f['first_pattern'],
        question=q_comp,
        oracle_question=s['question'],
        bridge=bridge,
        x=f['x'],
        y=y,
        a_cid=anc_cid,
        anchor_title=anc_title,
        anchor_text=(None if anc_cid is not None else anc_text[:1000]),
        b_cid=int(best_b),
        cands40=c40,
        first_src_id=f['src_id'],
        second_src_id=s['src_id'],
    ))
    pat_counts[f['first_pattern']] += 1

check.write_json(PRIV / 'synth_mh_v5_clean_gate.json', clean_items)
meta = dict(
    status='complete',
    n_total=len(clean_items),
    n_x_in_corpus=sum(1 for it in clean_items if it['x_in_corpus']),
    n_x_out_corpus=sum(1 for it in clean_items if not it['x_in_corpus']),
    n_unique_y=len({it['y'] for it in clean_items}),
    n_unique_x=len({it['x'] for it in clean_items}),
    patterns=dict(pat_counts),
    drops=dict(drops),
    elapsed_seconds=round(time.monotonic() - t0, 1),
)
check.write_json(OUT / 'synth_mh_v5_clean_meta.json', meta)
title_index.close()
reader.close()
print(f'[clean_v5] DONE in {meta["elapsed_seconds"]}s: total={meta["n_total"]} (x_in={meta["n_x_in_corpus"]}, x_out={meta["n_x_out_corpus"]}), '
      f'uniq_y={meta["n_unique_y"]}, uniq_x={meta["n_unique_x"]}, pats={dict(pat_counts)}, drops={dict(drops)}', flush=True)
