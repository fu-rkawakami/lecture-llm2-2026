"""Shared evaluation & sealed-confirm guard helpers for dataset builders."""

from pathlib import Path

from eval_tools import bridge_prep_runtime as prep, dataset_runtime as dr, metrics
from lora_tools import bridge_answer_data as guard_mod
from retrieval_tools import check


CONFIRM_OUT = 'lora/ld031_confirm'
SYNTH_CONFIRM_OUT = 'lora/ld031_confirm_synth'
SYNTH_CONFIRM_GROUP = 'synth_bridge_confirm'
SYNTH_CONFIRM_TARGET_COUNT = 60


def _norm(text):
    return metrics.normalize_answer(text)


def load_eval_guard(root, *, include_confirm=True):
    """Protect legacy 743 + es002 492 + rt006 extension 46 (+ sealed human confirm set) questions, articles, and chunks."""
    root = Path(root)
    guard = guard_mod.Guard()
    for spec in prep.evaluation_inputs(root).values():
        for row in check.read_json(prep.verified(Path(spec['path']), spec['sha256'])):
            guard.add(row, include_context=True)
    catalog = check.read_json(prep.verified(root / prep.CORPUS_CATALOG, prep.CORPUS_CATALOG_SHA))
    for row in dr.jsonl(prep.verified(root / 'eval_sets/es002/items.jsonl', catalog['items_sha256'])):
        guard.add(row, include_context=True)
    # Also protect the 46 additional human JEMHopQA bridge questions (total human bridge = 108).
    ext_path = root / 'rerank/rt006_Qwen/train/private/evaluation_extension.json'
    if ext_path.is_file():
        for case in check.read_json(ext_path):
            item = case.get('item') or case
            guard.add(item, include_context=True)
            parent = case.get('parent')
            if isinstance(parent, dict):
                guard.add(parent, include_context=True)
    # Also protect sealed confirmation sets (human JEMHopQA if present + synthetic 60-component bridge confirm).
    if include_confirm:
        for rel_dir in (CONFIRM_OUT, SYNTH_CONFIRM_OUT):
            cg_path = root / rel_dir / 'private/confirm_guard.json'
            if cg_path.is_file():
                cg = check.read_json(cg_path)
                guard.articles.update(cg.get('articles') or ())
                guard.chunks.update(cg.get('chunks') or ())
                guard.questions.update(cg.get('questions') or ())
    return guard


def verify_sealed_synth_confirm(root, *, out_dir=SYNTH_CONFIRM_OUT, target_count=SYNTH_CONFIRM_TARGET_COUNT):
    """Return `(summary, guard)` if sealed synthetic confirm set exists and passes strict integrity checks, else `(None, None)`."""
    root = Path(root)
    out = root / out_dir
    summary_path = out / 'summary.json'
    confirm_path = out / 'private/confirm.jsonl'
    guard_path = out / 'private/confirm_guard.json'
    exists = [summary_path.is_file(), confirm_path.is_file(), guard_path.is_file()]
    if not any(exists):
        return None, None
    if not all(exists):
        raise ValueError(f'sealed_synth_confirm_partial_files: {out}')
    saved = check.read_json(summary_path)
    saved_rows = list(dr.jsonl(confirm_path))
    saved_guard = check.read_json(guard_path)
    target_count = int(target_count)
    if (
        saved.get('reserved_count') != target_count
        or not saved.get('historical_checked')
        or saved.get('group') != SYNTH_CONFIRM_GROUP
        or len(saved_rows) != target_count
        or any(r.get('group') != SYNTH_CONFIRM_GROUP for r in saved_rows)
        or len(set(saved_guard.get('components') or ())) != target_count
    ):
        raise ValueError(
            f'sealed_synth_confirm_cache_invalid: expected={target_count}, '
            f'saved={saved.get("reserved_count")}, group={saved.get("group")}'
        )
    g = guard_mod.Guard(
        articles=set(saved_guard.get('articles') or ()),
        chunks=set(saved_guard.get('chunks') or ()),
        questions=set(saved_guard.get('questions') or ()),
    )
    return saved, g
