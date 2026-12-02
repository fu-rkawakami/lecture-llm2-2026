"""Legacy 743 + jemhop_extension 46 evaluation-case loaders used by dataset builders."""

from pathlib import Path

from eval_tools import bridge_prep_runtime as prep, dataset_runtime as dr
from retrieval_tools import check


LEGACY_GROUPS = (
    'jemhop:compositional',
    'jemhop:comparison',
    'jemhop:yesno',
    'synth:synth',
    'synth_mh:synth_mh',
)
_VALIDATION_REL = 'rerank_check/rrkv001_Ruri'
_RD_SHA = '260369cf2d9a6df847bc987f7a0a5b3f1d9ae3102b91d3c3c3f2e2ebfe069de5'
_QWEN_EXT_OUT = 'rerank/rt006_Qwen'


def _resolve_run_file(root, rel):
    """Resolve archived run metadata path (`root/<rel>`, falling back to `root/OLD/<rel>`)."""
    p = Path(root) / rel
    if p.exists():
        return p
    archived = Path(root) / 'OLD' / rel
    if archived.exists():
        return archived
    return p


def _release(root):
    folder = root / _VALIDATION_REL
    spec = check.read_json(prep.verified(folder / 'request.json', _RD_SHA))
    official = check.read_json(_resolve_run_file(root, 'run019/official_score.json'))
    cfg = official['saved_configuration']['conditional_rerank']
    if (cfg['validation_request_sha256'] != _RD_SHA
            or cfg['method'] != {k: spec['method'][k] for k in ('model', 'mode', 'delta', 'variant')}
            or cfg['model_manifest'] != spec['model_manifest'] or cfg['scope'] != 'all_D27'
            or cfg['precision'] != 'float16' or cfg['method']['variant'] != 'lr2e-4_d0'):
        raise ValueError('run019_reranker_release_identity')
    return folder, spec, cfg


def _checked_envelope(path):
    value = check.read_json(path)
    if check.digest(value['data']) != value['data_sha256']:
        raise ValueError('rt003_saved_data_digest')
    return value


def _possible_move(features):
    return not features['same_as_q'] and not features['same_as_J27']


def _final_order(row, method):
    order = row['J27']
    if method['mode'] == 'disabled':
        return order[:10]
    values = row['features'][method['model']]
    if not _possible_move(values) or values['gap'] < method['delta']:
        return order[:10]
    d = values['d']
    return ([d] + [cid for cid in order if cid != d])[:10]


def _load_extension(root):
    train_dir = Path(root) / _QWEN_EXT_OUT / 'train'
    done = prep.prior_result(train_dir)
    rows = check.read_json(train_dir / 'private/evaluation_extension.json')
    if done is None or len(rows) != done['new_jemhop_eval'] or not rows:
        raise ValueError('qwen_extension_coverage_changed')
    return rows


def find_ld001_overlap_extension_sids(root):
    """Return jemhop_extension sids whose gold chunks overlap ld001_data.jsonl (Colab-only)."""
    root = Path(root)
    ld001_path = root / 'lora/ld001_data.jsonl'
    if not ld001_path.is_file():
        return set()
    ld001_gold = set()
    for row in dr.jsonl(ld001_path):
        cid = row.get('chunk_id')
        if isinstance(cid, int):
            ld001_gold.add(cid)
    overlap = set()
    for case in _load_extension(root):
        p = case['parent']
        cids = set(p.get('a_ids') or []) | set(p.get('b_ids') or [])
        if cids & ld001_gold:
            overlap.add(case['item']['sid'])
    return overlap


def load_eval_cases_with_anchors(root):
    """Load legacy 743 + jemhop_extension 46 (= 789 cases) including J27, rt003, and anchor chunk IDs."""
    root = Path(root)
    folder, spec, _ = _release(root)
    rank = check.read_json(folder / 'rank_summary.json')
    ranked = _checked_envelope(
        prep.verified(folder / 'rank/private/validated_cases.json', rank['full_cases_sha256'])
    )
    legacy_rows = sorted(
        [r for r in ranked['data'] if r['item']['group'] in LEGACY_GROUPS],
        key=lambda r: r['item']['sid'],
    )
    if len(legacy_rows) != 743:
        raise ValueError(f'expected_743_legacy_got_{len(legacy_rows)}')

    cases = []
    for r in legacy_rows:
        anchor_cid = r['c']['chunk_id'] if isinstance(r.get('c'), dict) and 'chunk_id' in r['c'] else r['J27'][0]
        cases.append(dict(
            item=r['item'],
            rt003=_final_order(r, spec['method']),
            J27=r['J27'],
            anchor_cid=anchor_cid,
            parent=None,
        ))
    ext_rows = sorted(_load_extension(root), key=lambda r: r['item']['sid'])
    seen = {c['item']['sid'] for c in cases}
    for r in ext_rows:
        if r['item']['sid'] in seen:
            continue
        anchor_cid = r['c']['chunk_id'] if isinstance(r.get('c'), dict) and 'chunk_id' in r['c'] else r['J27'][0]
        cases.append(dict(
            item=r['item'],
            rt003=r['rt003'],
            J27=r['J27'],
            anchor_cid=anchor_cid,
            parent=r['parent'],
        ))
    return cases
