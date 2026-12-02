"""検索器ごとの重み付きRRF。標準ライブラリのみ。実データ・モデルは読み込まない。"""


def selected_rrf_weights(retrievers, weights):
    from math import isfinite
    if not isinstance(weights, dict):
        raise ValueError('RRF_WEIGHTSは検索器名と重みの辞書で指定してください')
    selected = {}
    for name in retrievers:
        value = weights.get(name)
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError('使用する検索器のRRF_WEIGHTSは、0より大きい有限の数で指定してください: ' + name)
        selected[name] = float(value)
    return selected


def weighted_rrf(results, weights, k=60):
    """検索スコアには触れず、weight/(k+rank)を加算。同点はchunk_id昇順。"""
    if type(k) is not int or k < 1:
        raise ValueError('重み付きRRFのRRF_Kは1以上の整数で指定してください')
    selected = selected_rrf_weights(results, weights)
    scores = {}
    for name, ranked in results.items():
        for rank, (cid, _) in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + selected[name] / (k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))
