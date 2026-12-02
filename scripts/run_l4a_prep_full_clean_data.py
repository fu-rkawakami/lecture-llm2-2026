"""Build and audit full-submit rule-based clean datasets:
  1. `rerank/qr001_v3_full/private/synth_mh_v5_clean_full.json` (rule-based AutoWiki 2-hop, full_submit mode)
  2. `lora/ld023_full_clean_v2/private/train.jsonl` (Precision Filter v2 + old2way + r90 + q2=50%)
     & `lora/ld023_gate_clean_v2/private/train.jsonl` (0/0/0 leak-audited Gate counterpart)
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

ROOT = Path('/content/drive/MyDrive/10.学習/LLM2_2026/最終課題')
LOCAL_DATA = '/content/rag_data'
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq

from encoder_tools import et004b_full_eval as fev
from eval_tools import dataset_runtime as dr
from lora_tools import bridge_data as bd, bridge_data_runtime as bdr
from lora_tools import lt012_rt009_sft as lt12, lt013_q1q2_sft as lt13
from rerank_tools import qr001_query_rewriter as qr, rt008_train_eval as rt8
from retrieval_tools import check
from rewrite_tools import core as rw_core

t_all = time.monotonic()

# ===========================================================================
# PART 1: Build rule-based clean `synth_mh_v5_clean_full.json` (mode='full_submit')
# ===========================================================================
V5_FULL_OUT = ROOT / 'rerank/qr001_v3_full'
V5_FULL_PRIV = V5_FULL_OUT / 'private'
V5_FULL_PRIV.mkdir(parents=True, exist_ok=True)
V5_FULL_JSON = V5_FULL_PRIV / 'synth_mh_v5_clean_full.json'
V5_FULL_META = V5_FULL_OUT / 'synth_mh_v5_clean_full_meta.json'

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
        if not m: continue
        gd = m.groupdict()
        subj = gd['subj'].strip()
        if pat_name == 'v4_school':
            verb = gd['verb'].replace('卒業しました', '卒業した').replace('出ました', '出た')
            return f"{subj}が{verb}{gd['kind']}", pat_name, None
        if pat_name == 'v4_origin': return f"{subj}の出身地", pat_name, None
        if pat_name == 'v4_born': return f"{subj}が{gd['verb']}場所", pat_name, None
        if pat_name == 'v4b_loc_ni':
            return f"{subj}が{gd['verb'].replace('あります', 'ある')}場所", pat_name, None
        if pat_name == 'v4b_dono_verb': return f"{subj}が{gd['verb']}{gd['noun']}", pat_name, None
    return None, None, reason or 'first_question_form'

def first_cand_clean(row, title_lookup):
    y = title_lookup.get(rw_core.title_key(row['answer']))
    if y is None: return None, 'answer_not_title'
    if rw_core.title_key(y) == rw_core.title_key(row['x']): return None, 'answer_is_own_article'
    if bd.rules['_DATE_TITLE_RE'].match(unicodedata.normalize('NFKC', y)): return None, 'answer_is_date'
    if len(rw_core.base_title(y)) < 2: return None, 'bridge_too_short'
    desc, pat, reason = make_clean_description(row['question'])
    if reason or not desc: return None, reason or 'first_question_form'
    nd, bx = rw_core.normalize_answer(desc), rw_core.normalize_answer(rw_core.base_title(row['x']))
    if not 4 <= len(desc) <= 40: return None, 'description_length'
    if rw_core.normalize_answer(rw_core.base_title(y)) in nd: return None, 'bridge_in_description'
    if bx not in nd: return None, 'description_without_x'
    if nd == bx: return None, 'description_only_x'
    if bd.rules['has_passage_word'](desc.replace(rw_core.base_title(row['x']), '')): return None, 'refers_to_context'
    return dict(row, y=y, description=desc, first_pattern=pat), None

def second_cand_clean(row):
    q, y = row['question'].strip(), row['x']
    bridge = rw_core.base_title(y)
    if bridge not in q: return None, 'bridge_not_literal_in_second'
    na, ny = rw_core.normalize_answer(row['answer']), rw_core.normalize_answer(bridge)
    if not q.endswith(('？', '?')): return None, 'second_not_question'
    if na in ('はい', 'いいえ', 'yes', 'no'): return None, 'answer_yesno'
    if not 1 <= len(na) <= 80: return None, 'answer_length'
    if ny in na: return None, 'answer_has_bridge'
    span, reason = bd.rules['find_bridge'](q, y)
    if reason: return None, reason
    s, e = span
    before, after = q[:s], q[e:]
    if not NEXT_PARTICLE_RE.match(after): return None, 'bridge_next_nonparticle'
    if before and (not PREV_ALLOWED_END_RE.search(before) or ROLE_PREFIX_RE.search(before)):
        return None, 'bridge_prev_role_or_compound'
    if bd.rules['has_passage_word'](before + after): return None, 'refers_to_context'
    if na and na in rw_core.normalize_answer(q): return None, 'answer_in_question'
    return dict(row, question=q, y=y, span=list(span)), None

title_index = fev._open_prebuilt_title_index(ROOT, Path(LOCAL_DATA) / 'et004b_eval_scratch')
reader = rt8._prepare_chunk_reader(LOCAL_DATA)

if V5_FULL_JSON.is_file() and V5_FULL_META.is_file() and check.read_json(V5_FULL_META).get('status') == 'complete':
    print(f'[part1] Reusing cached synth_mh_v5_clean_full: {check.read_json(V5_FULL_META)}', flush=True)
else:
    t1 = time.monotonic()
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
    by_first_in, by_first_out, by_second = defaultdict(list), defaultdict(list), defaultdict(list)
    for name, ppath in files.items():
        offset = 0
        pf = pq.ParquetFile(ppath)
        for batch in pf.iter_batches(batch_size=4096, columns=['title', 'query', 'answer', 'text']):
            for idx, raw in enumerate(batch.to_pylist(), offset):
                raw_title = (raw.get('title') or '').strip()
                q_txt = (raw.get('query') or '').strip()
                a_txt = (raw.get('answer') or '').strip()
                p_txt = raw.get('text') or ''
                if not (raw_title and q_txt and a_txt and p_txt): continue
                tk = rw_core.title_key(raw_title)
                if tk in ambiguous: continue
                x_in = tk in title_lookup
                x = title_lookup[tk] if x_in else raw_title
                src_id = f'{name}:{idx}'
                row = dict(x=x, x_in_corpus=x_in, question=q_txt, answer=a_txt, passage=p_txt, src_id=src_id,
                           priority=rw_core.stable_hash([42, src_id]))
                fc, _ = first_cand_clean(row, title_lookup)
                if fc is not None:
                    bd.keep(by_first_in if x_in else by_first_out, fc['y'], fc, 15)
                if x_in:
                    sc, _ = second_cand_clean(row)
                    if sc is not None:
                        bd.keep(by_second, x, sc, 15)
            offset += batch.num_rows

    shared_ys = sorted((set(by_first_in.keys()) | set(by_first_out.keys())) & set(by_second.keys()),
                       key=lambda t: rw_core.stable_hash([42, t]))
    cand_pairs, seen_q = [], set(existing_q_norms)
    for y in shared_ys:
        f_in = sorted(by_first_in.get(y, []), key=lambda r: (0 if r['first_pattern'] != 'base_desc' else 1, r['priority']))
        f_out = sorted(by_first_out.get(y, []), key=lambda r: (0 if r['first_pattern'] != 'base_desc' else 1, r['priority']))
        firsts = (f_in + f_out)[:16]
        seconds = sorted(by_second[y], key=lambda r: r['priority'])[:12]
        bridge = rw_core.base_title(y)
        used_f, used_s = set(), set()
        y_added = 0
        for f in firsts:
            if y_added >= 4 or f['src_id'] in used_f: continue
            if rw_core.normalize_answer(bridge) not in rw_core.normalize_answer(f['passage']): continue
            for s in seconds:
                if y_added >= 4 or s['src_id'] in used_s or (f['src_id'], s['src_id']) in existing_pairs: continue
                q_comp, creason = bd.rules['compose'](f, s, [rw_core.normalize_answer(f['passage'])], seen_q)
                if creason or not q_comp or not 12 <= len(q_comp) <= 85 or DUP_PARTICLE_RE.search(q_comp): continue
                cand_pairs.append((f, s, q_comp, bridge, y))
                seen_q.add(rw_core.normalize_answer(q_comp))
                used_f.add(f['src_id']); used_s.add(s['src_id']); y_added += 1
                break

    need_cids = set()
    for f, s, _, _, y in cand_pairs:
        if f['x_in_corpus']: need_cids.update(title_to_cids.get(f['x'], [])[:8])
        need_cids.update(title_to_cids.get(y, [])[:4])
    docs_map = reader.get(need_cids)

    full_items, pat_counts, drops, mcache = [], Counter(), Counter(), {}
    for f, s, q_comp, bridge, y in cand_pairs:
        b_cands = [c for c in title_to_cids.get(y, [])[:4] if c in docs_map]
        if not b_cands: continue
        na = rw_core.normalize_answer(s['answer'])
        best_b = next((c for c in b_cands if na and na in rw_core.normalize_answer(docs_map[c]['text'])), b_cands[0])
        if f['x_in_corpus']:
            a_cands = [c for c in title_to_cids.get(f['x'], [])[:8] if c in docs_map]
            f_grams = rw_core.char_bigrams(f['passage'])
            b_norm = rw_core.normalize_answer(bridge)
            best_a, best_ov = None, -1.0
            for cid in a_cands:
                doc = docs_map[cid]
                if b_norm not in rw_core.normalize_answer(doc['text']): continue
                ov = len(f_grams & rw_core.char_bigrams(doc['text'])) / max(1, min(len(f_grams), len(rw_core.char_bigrams(doc['text']))))
                if ov > best_ov: best_ov, best_a = ov, cid
            if best_a is None or best_ov < 0.35:
                drops['hop_a_not_grounded'] += 1; continue
            anc_doc = docs_map[best_a]
            if len(na) >= 2 and na in rw_core.normalize_answer(anc_doc['text']):
                drops['answer_in_a'] += 1; continue
            if best_a not in mcache:
                ms = title_index.mentions(anc_doc['text'], anc_doc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS)
                mcache[best_a] = qr.select_candidate_entities(ms, anchor_title=anc_doc['title'], max_candidates=40)
            c40 = mcache[best_a]
            anc_title, anc_text, anc_cid = anc_doc['title'], anc_doc['text'], int(best_a)
        else:
            anc_title, anc_text, anc_cid = f['x'], f['passage'], None
            if len(na) >= 2 and na in rw_core.normalize_answer(anc_text):
                drops['answer_in_a'] += 1; continue
            ms = title_index.mentions(anc_text, anc_title, fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS)
            c40 = qr.select_candidate_entities(ms, anchor_title=anc_title, max_candidates=40)
        if not qr.entity_in_candidates(bridge, c40, min_chars=2):
            drops['y_not_in_40list'] += 1; continue
        if not qr.entity_in_text(bridge, anc_text[:700], min_chars=2):
            drops['y_after_700'] += 1; continue
        full_items.append(dict(
            sid=f'synth_mh_v5cf-{len(full_items)+1:05d}', x_in_corpus=bool(f['x_in_corpus']),
            first_pattern=f['first_pattern'], question=q_comp, oracle_question=s['question'],
            bridge=bridge, x=f['x'], y=y, a_cid=anc_cid, anchor_title=anc_title,
            anchor_text=(None if anc_cid is not None else anc_text[:1000]),
            b_cid=int(best_b), cands40=c40, first_src_id=f['src_id'], second_src_id=s['src_id'],
        ))
        pat_counts[f['first_pattern']] += 1

    check.write_json(V5_FULL_JSON, full_items)
    meta_v5 = dict(
        status='complete', mode='full_submit', n_total=len(full_items),
        n_x_in_corpus=sum(1 for it in full_items if it['x_in_corpus']),
        n_x_out_corpus=sum(1 for it in full_items if not it['x_in_corpus']),
        n_unique_y=len({it['y'] for it in full_items}), n_unique_x=len({it['x'] for it in full_items}),
        patterns=dict(pat_counts), drops=dict(drops), elapsed_seconds=round(time.monotonic()-t1, 1),
    )
    check.write_json(V5_FULL_META, meta_v5)
    print(f'[part1] DONE synth_mh_v5_clean_full in {meta_v5["elapsed_seconds"]}s: total={meta_v5["n_total"]} '
          f'(x_in={meta_v5["n_x_in_corpus"]}, x_out={meta_v5["n_x_out_corpus"]}, uniq_y={meta_v5["n_unique_y"]}, pats={dict(pat_counts)})', flush=True)


# ===========================================================================
# PART 2: Build & Pre-Audit `ld023_full_clean_v2` AND `ld023_gate_clean_v2`
#         (Strengthened Precision Exclusion Filter v2 + exact old2way orders!)
# ===========================================================================
def _strip_book_titles(s):
    return re.sub(r'『[^』]*』', '', str(s or ''))

LOC_Q_RE = re.compile(r'(出身|どこ|所在地|本拠地|都道府県|都市|国はどこ|州はどこ)')
LOC_MOD_ANS_RE = re.compile(r'^(?:日本|アメリカ|米国|イギリス|英国|フランス|ドイツ|イタリア|スペイン|ロシア|中国|韓国|カナダ|オーストラリア|アイルランド|スコットランド|インド|ブラジル|メキシコ|オランダ|スイス|スウェーデン|ベルギー|オーストリア|ポーランド|ギリシャ|トルコ|エジプト|現在|当時|かつて|旧|新|北|南|東|西|中央|北部|南部|東部|西部).{0,6}の')
DEMONSTRATIVE_ANS_RE = re.compile(r'^(?:この|その|あの|当該|上記|下記|同|これ|それ|ここ|そこ)(?:期間|時期|時代|年|場所|人物|作品|会社|国|地域|こと|もの)?$')

def answer_noise_reasons_v2(question, answer, chunk_text=''):
    a = str(answer or '').strip()
    q = str(question or '').strip()
    if not a: return ['empty']
    reasons = []
    if re.search(r'[（()）]', _strip_book_titles(a)): reasons.append('has_paren')
    if re.search(r'[、。]', a): reasons.append('jp_punct')
    if re.search(r'^[\)）\]」・]|[\(（\[「・]$|^ギリス', a): reasons.append('broken_boundary')
    if re.search(r'(から|〜|～|に位置する|の近く|近く$|程度$|ら$|の世界$|など$|のこと$|^現在の|^「.*」$)', a): reasons.append('noisy_span')
    if re.search(r'(何年[にでか？?]|いつ.*年)', q) and re.search(r'月.*日', a): reasons.append('year_q_got_md')
    if re.search(r'何月何日', q) and re.search(r'年', a): reasons.append('md_q_got_year')
    if len(a) > 15 and re.search(r'[のをにがでと]', a): reasons.append('long_particle_phrase')
    if re.search(r'(生年月日|年月日|何年何月何日|誕生日)', q) and not re.search(r'月.*日', a): reasons.append('ymd_q_missing_md')
    if re.fullmatch(r'[0-9]{4}年', a) and not re.search(r'何年', q) and chunk_text:
        if re.search(re.escape(a) + r'(?:[（(][^）)]{1,14}[）)])?\s*[0-9]{1,2}月\s*[0-9]{1,2}日', chunk_text):
            reasons.append('year_only_when_chunk_has_ymd')
    if DEMONSTRATIVE_ANS_RE.match(a): reasons.append('demonstrative_garbage')
    if LOC_Q_RE.search(q) and LOC_MOD_ANS_RE.search(a) and len(a) >= 6: reasons.append('loc_extra_modifier')
    return reasons

def classify_ans_type(a):
    a = str(a or '').strip()
    if re.fullmatch(r'[0-9]{4}年[0-9]{1,2}月[0-9]{1,2}日', a): return 'Date_YMD'
    if re.fullmatch(r'[0-9]{4}年', a): return 'Date_Y'
    if re.search(r'年|月.*日|世紀|時代', a): return 'Date_Other'
    if re.search(r'^[0-9,.０-９一二三四五六七八九十百千万億]+(?:人|回|個|本|m|km|%|％|歳|日|時間|分|秒|円|ドル|位|種|冊|曲|話|章|台|階|両|番|勝|敗|点|号|巻|駅|校|社|国|県|市|区|町|村|島|山|度|℃|kg|g|cm|mm|t|トン|万|億|兆|名|件|軒|つ)', a):
        return 'Numex_Unit'
    if len(a) <= 12: return 'Short_Entity'
    return 'Long_Entity'


def build_and_audit_ld023(mode, out_rel, *, r1_target=0.90, q2_share=0.50):
    t2 = time.monotonic()
    out_dir = ROOT / out_rel
    priv = out_dir / 'private'
    priv.mkdir(parents=True, exist_ok=True)
    if mode == 'gate_test':
        prot_arts, prot_cids, prot_qs, confirm_cids, prot_raw_sids = lt12._build_strict_gate_protection(ROOT)
        bdir = ROOT / lt13.CACHE_REL / 'private/bridge_chain_gate_test'
        sdir = ROOT / lt12.CACHE_REL / 'private/rerank_train_gate_all_w50'
    else:
        prot_arts, prot_cids, prot_qs, confirm_cids, prot_raw_sids = set(), set(), set(), set(), set()
        bdir = ROOT / lt13.CACHE_REL / 'private/bridge_chain_full_submit'
        sdir = ROOT / lt12.CACHE_REL / 'private/rerank_lt013_full_singles_w50'

    human_bridges, _ = lt12.collect_human_bridge_candidates(ROOT, mode=mode, prot_raw_sids=prot_raw_sids)
    synth_bridges, _ = lt12.collect_synth_v4b_candidates(ROOT, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs, max_candidates=380, seed=42)
    singles, _ = lt12.collect_single_hop_candidates(ROOT, mode=mode, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs, prot_raw_sids=prot_raw_sids, seed=42)

    base_bundle = check.read_json(bdir / 'bridge_chain_bundle.json')
    s_top10_saved = check.read_json(sdir / 'top10_orders.json')['orders_by_weight'][lt12.PRIMARY_WTAG]

    need = set()
    for s, t10 in base_bundle['qd001_top10'].items(): need.update(int(x) for x in t10[:10])
    for s, t10 in base_bundle['chain_top10'].items(): need.update(int(x) for x in t10[:10])
    for s, t10 in s_top10_saved.items(): need.update(int(x) for x in t10[:10])
    for c in human_bridges + synth_bridges:
        for h in c['hops']: need.update(int(x) for x in h)
    for c in singles: need.update(int(x) for x in c['gold_cids'])
    doc_store = reader.get(need)

    human_dual_raw, _, _ = lt13._resolve_bridge_candidates_dual_view(ROOT, candidates=human_bridges, bridge_bundle=base_bundle, doc_store=doc_store, is_human=True, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs, protect_top10_cids=confirm_cids, prot_raw_sids=prot_raw_sids)
    synth_dual_raw, _, _ = lt13._resolve_bridge_candidates_dual_view(ROOT, candidates=synth_bridges, bridge_bundle=base_bundle, doc_store=doc_store, is_human=False, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs, protect_top10_cids=confirm_cids, prot_raw_sids=prot_raw_sids)

    pool_drops_reason = Counter()
    pool_drops_src = Counter()

    def _filt_dual(items, label):
        out = []
        for c in items:
            ref = c.get('row_p0') or c.get('row_q2')
            if ref is None: continue
            ans = json.loads(ref['target'])['answer']
            ctext = doc_store.get(int(ref['chunk_id']), {}).get('text', '')
            rs = answer_noise_reasons_v2(ref['question'], ans, ctext)
            if rs:
                pool_drops_src[f'{label}:{ref.get("source","")}'] += 1
                for x in rs: pool_drops_reason[x] += 1
                continue
            out.append(c)
        return out

    human_dual = _filt_dual(human_dual_raw, 'human_bridge')
    synth_dual = _filt_dual(synth_dual_raw, 'synth_bridge')

    single_adopted = []
    for c in singles:
        if c['sid'] not in s_top10_saved: continue
        row, _ = lt12.resolve_single_sft_row(
            sid=c['sid'], source=c['source'], question=c['question'], answers=c['answers'], gold_cids=c['gold_cids'],
            top10=[int(x) for x in s_top10_saved[c['sid']][:10]], doc_store=doc_store, article_key=c['article_key'],
            tier=c['tier'], question_type=c['question_type'], answer_type_raw=c['answer_type_raw'], max_answer_chars=c['max_answer_chars'],
            prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs, protect_top10_cids=confirm_cids, prot_raw_sids=prot_raw_sids,
        )
        if row is None: continue
        ans = json.loads(row['target'])['answer']
        ctext = doc_store.get(int(row['chunk_id']), {}).get('text', '')
        rs = answer_noise_reasons_v2(row['question'], ans, ctext)
        if rs:
            pool_drops_src[f'single:{c["source"]}'] += 1
            for x in rs: pool_drops_reason[x] += 1
            continue
        single_adopted.append(row)

    rows, stats = lt13.select_lt013_dataset_rows(
        human_bridge_candidates=human_dual, synth_bridge_candidates=synth_dual, single_rows=single_adopted,
        single_rank1_target=r1_target, bridge_rank1_target=r1_target, non_r1_r24_share=0.60,
        target_q2_share=q2_share, target_bridge_ratio=0.50, human_bridge_upsample=2,
        synth_bridge_cap=200, max_base_desc_share=0.25, seed=42,
    )
    audit = lt12.audit_zero_leakage(rows, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs, confirm_cids=confirm_cids, prot_raw_sids=prot_raw_sids) if mode == 'gate_test' else {'mode': 'full_submit'}
    dr.write_jsonl(priv / 'train.jsonl', rows)

    by_src = Counter(r['source'] for r in rows)
    by_type = Counter(classify_ans_type(json.loads(r['target'])['answer']) for r in rows)
    r1_actual = sum(1 for r in rows if int(r['b_rank']) == 1) / max(1, len(rows))
    q2_actual = sum(1 for r in rows if r.get('q2_used')) / max(1, len(rows))
    meta = dict(
        status='complete', mode=mode, n_rows=len(rows), r1_actual=round(r1_actual, 4), q2_actual=round(q2_actual, 4),
        pool_after_filter=dict(human_bridge=f'{len(human_dual)}/{len(human_dual_raw)}', synth_bridge=f'{len(synth_dual)}/{len(synth_dual_raw)}', single=len(single_adopted)),
        pool_drops_reason=dict(pool_drops_reason), pool_drops_src=dict(pool_drops_src),
        selected_by_src=dict(by_src), selected_by_type=dict(by_type), audit=audit,
        elapsed_seconds=round(time.monotonic()-t2, 1),
    )
    check.write_json(out_dir / 'manifest.json', meta)
    print(f'\n[part2:{mode}] SAVED {out_rel}: n={len(rows)}, r1={r1_actual:.1%}, q2={q2_actual:.1%}, audit={audit}', flush=True)
    print(f'  pool_after_filter={meta["pool_after_filter"]}', flush=True)
    print(f'  pool_drops_reason={dict(pool_drops_reason)}', flush=True)
    print(f'  selected_by_src={dict(by_src)}', flush=True)
    print(f'  selected_by_type={dict(by_type)}', flush=True)

build_and_audit_ld023('full_submit', 'lora/ld023_full_clean_v2', r1_target=0.90, q2_share=0.50)
build_and_audit_ld023('gate_test', 'lora/ld023_gate_clean_v2', r1_target=0.90, q2_share=0.50)

title_index.close()
reader.close()
print(f'\n[prep_all] ALL DONE in {time.monotonic()-t_all:.1f}s!', flush=True)
