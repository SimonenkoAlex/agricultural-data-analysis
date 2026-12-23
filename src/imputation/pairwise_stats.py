# -*- coding: utf-8 -*-
"""pairwise_stats.py — попарные тесты Уилкоксона между методами импутации
с поправкой Холма на множественность.

Подключение к experiment_imputation.py:
    from pairwise_stats import pairwise_wilcoxon
    # raw — сырые результаты по сидам (то, что пишется в demo_raw.csv):
    # колонки mechanism, frac, method, model, seed, r2
    res = pairwise_wilcoxon(raw, metric="r2", model="linreg")
    res.to_csv("pairwise_linreg.csv", index=False)
"""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def _holm(pvals):
    """Поправка Холма: p_i * (m - ранг + 1) по возрастанию, кумулятивный max."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        prev = max(prev, min(1.0, p[order[rank]] * (m - rank)))
        adj[idx] = prev
    return adj


def pairwise_wilcoxon(raw, metric="r2", model="linreg", alpha=0.05,
                      methods=None, exclude=("ORACLE", "oracle")):
    """
    Попарные тесты Уилкоксона по повторам (сидам) для каждой ячейки
    сетки «механизм × доля пропусков» с поправкой Холма.

    Возвращает tidy-таблицу:
      mechanism, frac, model, method_a, method_b, median_diff,
      p_raw, p_holm, significant, n_pairs, n_pairs_significant
    """
    df = raw[raw["model"] == model].copy()
    if methods is None:
        methods = sorted(m for m in df["method"].unique() if m not in exclude)

    out = []
    for (mech, frac), cell in df.groupby(["mechanism", "frac"]):
        # pivot: строки — сиды, столбцы — методы (парность по сидам обязательна)
        piv = cell.pivot_table(index="seed", columns="method", values=metric).dropna()
        if len(piv) < 2:
            continue
        pairs = [(a, b) for a, b in combinations(methods, 2)
                 if a in piv.columns and b in piv.columns]
        if not pairs:
            continue
        p_raw, diffs = [], []
        for a, b in pairs:
            d = (piv[a] - piv[b]).to_numpy()
            if np.allclose(d, 0):
                p = 1.0                     # разности нулевые — тест не определён
            else:
                try:
                    p = wilcoxon(piv[a], piv[b],
                                 zero_method="wilcox",
                                 alternative="two-sided").pvalue
                except ValueError:
                    p = 1.0
            p_raw.append(p)
            diffs.append(float(np.median(d)))
        adj = _holm(p_raw)
        for (a, b), md, pr, ph in zip(pairs, diffs, p_raw, adj):
            out.append({
                "mechanism": mech, "frac": frac, "model": model,
                "method_a": a, "method_b": b,
                "median_diff": round(md, 4),   # > 0: метод a лучше при большем r2
                "p_raw": pr, "p_holm": round(ph, 4),
                "significant": ph < alpha,
                "n_pairs": len(pairs),
                "n_pairs_significant": int(np.sum(np.array(adj) < alpha)),
            })
    return pd.DataFrame(out)
