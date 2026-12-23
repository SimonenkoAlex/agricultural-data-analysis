# -*- coding: utf-8 -*-
"""
Скелет эксперимента для статьи
"The Price of Missing Data: Impact of Imputation Strategies on
 Crop Yield Forecasting Accuracy" (Статья 4).

Каскад: порча данных (MCAR/MAR x 5-40%) -> импутация -> модель прогноза
        -> метрики прогноза + метрики импутации -> статистика -> графики.

Запуск:
  python experiment_imputation.py --data agri_long.csv --subset mean,knn,corr_vkr
  python experiment_imputation.py --data agri_long.csv --wilcoxon-all   # + попарные тесты
Без файла строит синтетические данные (демо-режим).

Зависимости: numpy, pandas, scikit-learn, scipy, matplotlib
Опционально: catboost (тогда в реестр добавляется нативная обработка NaN)
"""

import argparse
import itertools
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

# =====================================================================
# 1. КОНФИГУРАЦИЯ
# =====================================================================
FEATURES = ["tmax", "tmin", "tmean", "wind", "precip"]
TARGET, GROUP, KEY = "yield", "year", "region"   # поправьте под ваш файл
MISSING_FRACS = [0.05, 0.10, 0.20, 0.40]
MECHANISMS = ["MCAR", "MAR"]
SEEDS = [1, 2, 3, 4, 5, 6, 7]
MAR_DRIVER = "precip"          # признак-драйвер для сценария MAR
MODELS = ["linreg", "hgb"]     # даунстрим-модели (+ "catboost", если установлен)

# =====================================================================
# 2. ПОРЧА ДАННЫХ (контролируемое удаление значений)
# =====================================================================
def mask_mcar(X, frac, rng):
    """Пропуски равновероятны для всех ячеек."""
    Xc = X.copy()
    M = rng.random(X.shape) < frac
    M &= ~np.isnan(Xc)
    Xc[M] = np.nan
    return Xc

def mask_mar(X, frac, rng, driver_idx):
    """
    MAR: вероятность пропуска зависит от наблюдаемого драйвера
    (в 'неблагоприятных' по драйверу строках пропуски чаще).
    Средняя доля пропусков примерно равна frac.
    """
    Xc = X.copy()
    d = Xc[:, driver_idx]
    lo, hi = np.nanpercentile(d, 5), np.nanpercentile(d, 95)
    dn = np.clip((d - lo) / (hi - lo + 1e-12), 0.0, 1.0)
    p_row = frac * 2.0 * (1.0 - dn)
    M = rng.random(X.shape) < p_row[:, None]
    M[:, driver_idx] = False
    M &= ~np.isnan(Xc)
    Xc[M] = np.nan
    return Xc

# =====================================================================
# 3. АВТОРСКИЕ АЛГОРИТМЫ ИЗ ВКР (формулы (4), (8)-(9))
# =====================================================================
def _dist(a, b, metric):
    d = np.abs(a - b)
    return {"euclidean": float(np.sqrt(np.sum(d ** 2))),
            "manhattan": float(np.sum(d)),
            "max":       float(np.max(d))}[metric]

def impute_metric(X, metric="euclidean"):
    """
    Метрический метод, формула (4):
        P(A) = [SUM_i 1/rho(A,Ai) * P(Ai)] / SUM_i 1/rho(A,Ai)
    Расстояние считаем по столбцам, наблюдаемым в обеих строках.
    """
    X = X.copy().astype(float)
    m = X.shape[1]
    for j in range(m):
        miss = np.where(np.isnan(X[:, j]))[0]
        obs_j = np.where(~np.isnan(X[:, j]))[0]
        col_mean = np.nanmean(X[:, j]) if len(obs_j) else 0.0
        for r in miss:
            preds, weights = [], []
            for i in obs_j:
                valid = ~np.isnan(X[r, :]) & ~np.isnan(X[i, :])
                valid[j] = False
                if not valid.any():
                    continue
                preds.append(X[i, j])
                weights.append(1.0 / max(_dist(X[r, valid], X[i, valid], metric), 1e-6))
            X[r, j] = np.dot(weights, preds) / np.sum(weights) if preds else col_mean
    return X

def impute_corr(X):
    """
    КК-метод, формулы (8)-(9):
        P(A) = P̄ + SUM_j r(P,Pj)*(Pj(A) - P̄j) / SUM_i |r(P,Pi)|
    """
    X = X.copy().astype(float)
    col_mean = np.nanmean(X, axis=0)
    Xf = np.where(np.isnan(X), col_mean, X)
    m = X.shape[1]
    C = np.corrcoef(Xf, rowvar=False) if m > 1 else np.ones((1, 1))
    for r in range(X.shape[0]):
        for j in range(m):
            if not np.isnan(X[r, j]):
                continue
            denom = max(np.sum(np.abs(C[j, :])) - abs(C[j, j]), 1e-12)
            num, ksum = 0.0, 0.0
            for k in range(m):
                if k == j:
                    continue
                ksum += abs(C[j, k])
                if not np.isnan(X[r, k]):
                    num += C[j, k] * (X[r, k] - col_mean[k])
            X[r, j] = col_mean[j] + num / denom
    return X

def impute_hybrid(X):
    """Медианный ансамбль из ВКР: покомпонентная медиана трёх оценок."""
    parts = [impute_metric(X, "euclidean"),
             impute_metric(X, "manhattan"),
             impute_corr(X)]
    return np.nanmedian(np.stack(parts), axis=0)

def impute_softimpute(X, n_iter=30, lam=1.0):
    """SoftImpute: итеративное ядерное сужение через SVD."""
    X = X.copy().astype(float)
    M = np.isnan(X)
    X[M] = np.nanmean(X) if np.any(~M) else 0.0
    for _ in range(n_iter):
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        X[M] = (U @ np.diag(np.maximum(s - lam, 0.0)) @ Vt)[M]
    return X

# =====================================================================
# 4. РЕЕСТР ИМПУТЕРОВ (fit/transform или callable(X) -> X)
# =====================================================================
def make_imputers(subset=None):
    reg = {
        "mean":        SimpleImputer(strategy="mean"),
        "median":      SimpleImputer(strategy="median"),
        "knn":         KNNImputer(n_neighbors=5),
        "mice":        IterativeImputer(random_state=0, max_iter=10),
        "missforest":  IterativeImputer(
            estimator=RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                            n_jobs=-1, random_state=0),
            max_iter=5, random_state=0),
        "metric_eucl": impute_metric,
        "metric_manh": lambda X: impute_metric(X, "manhattan"),
        "metric_max":  lambda X: impute_metric(X, "max"),
        "corr_vkr":    impute_corr,
        "hybrid_vkr":  impute_hybrid,
        "softimpute":  impute_softimpute,
    }
    if HAS_CATBOOST:
        reg["catboost_nan"] = None      # нативная обработка NaN бустингом
    return {k: v for k, v in reg.items() if subset is None or k in subset}

def new_model(name, seed=0):
    if name == "linreg":
        return LinearRegression()
    if name == "hgb":                     # бустинг с нативной поддержкой NaN
        return HistGradientBoostingRegressor(random_state=seed)
    if name == "catboost" and HAS_CATBOOST:
        return CatBoostRegressor(verbose=0, random_seed=seed)
    raise ValueError(name)

# =====================================================================
# 5. OUT-OF-TIME ВАЛИДАЦИЯ (обучение на прошлых годах -> прогноз на будущих)
# =====================================================================
def out_of_time_split(df, test_years=1):
    yrs = np.sort(df[GROUP].unique())
    ty = yrs[-test_years:]
    return df[~df[GROUP].isin(ty)], df[df[GROUP].isin(ty)]

# =====================================================================
# 6. ОДИН ЗАПУСК: порча -> импутация -> прогноз
# =====================================================================
def run_once(df, frac, mechanism, seed, imputer_subset=None):
    rng = np.random.default_rng(seed)
    tr, te = out_of_time_split(df)
    Xtr, ytr = tr[FEATURES].values, tr[TARGET].values
    Xte, yte = te[FEATURES].values, te[TARGET].values

    corrupt = mask_mcar if mechanism == "MCAR" else (
        lambda a, f, r: mask_mar(a, f, r, FEATURES.index(MAR_DRIVER)))
    Xbad = corrupt(Xtr, frac, rng)
    miss = np.isnan(Xbad)

    res = []
    # --- Oracle: верхняя планка качества (данные без пропусков) ---
    for mname in MODELS:
        if mname == "catboost" and not HAS_CATBOOST:
            continue
        mdl = new_model(mname, seed)
        mdl.fit(Xtr, ytr)
        pred = mdl.predict(Xte)
        res.append(dict(method="ORACLE", model=mname, seed=seed, frac=frac,
                        mechanism=mechanism, r2=r2_score(yte, pred),
                        rmse=np.sqrt(mean_squared_error(yte, pred)),
                        mae=mean_absolute_error(yte, pred),
                        nrmse_imp=np.nan, var_ratio=np.nan))

    # --- Стратегии импутации ---
    for iname, imp in make_imputers(imputer_subset).items():
        if imp is None:                                    # native NaN (catboost)
            for mname in ["catboost"]:
                if mname not in MODELS or not HAS_CATBOOST:
                    continue
                mdl = new_model(mname, seed); mdl.fit(Xbad, ytr)
                pred = mdl.predict(Xte)
                res.append(dict(method=iname, model=mname, seed=seed, frac=frac,
                                mechanism=mechanism, r2=r2_score(yte, pred),
                                rmse=np.sqrt(mean_squared_error(yte, pred)),
                                mae=mean_absolute_error(yte, pred),
                                nrmse_imp=np.nan, var_ratio=np.nan))
            continue
        Ximp = imp(Xbad) if callable(imp) else imp.fit(Xbad).transform(Xbad)
        # Метрики качества импутации (на замаскированных ячейках train)
        nrmse = np.sqrt(np.mean((Ximp[miss] - Xtr[miss]) ** 2)) / np.nanstd(Xtr)
        var_ratio = np.var(Ximp[miss]) / (np.var(Xtr[miss]) + 1e-12)
        for mname in MODELS:
            if mname == "catboost" and not HAS_CATBOOST:
                continue
            mdl = new_model(mname, seed); mdl.fit(Ximp, ytr)
            pred = mdl.predict(Xte)
            res.append(dict(method=iname, model=mname, seed=seed, frac=frac,
                            mechanism=mechanism, r2=r2_score(yte, pred),
                            rmse=np.sqrt(mean_squared_error(yte, pred)),
                            mae=mean_absolute_error(yte, pred),
                            nrmse_imp=nrmse, var_ratio=var_ratio))
    return res

# =====================================================================
# 7. ПОЛНЫЙ ЭКСПЕРИМЕНТ, АГРЕГАЦИЯ, СТАТИСТИКА, ГРАФИКИ
# =====================================================================
def run_all(df, imputer_subset=None, out_prefix="results"):
    rows = []
    t0 = time.time()
    combos = list(itertools.product(MISSING_FRACS, MECHANISMS, SEEDS))
    for k, (frac, mech, seed) in enumerate(combos, 1):
        rows += run_once(df, frac, mech, seed, imputer_subset)
        if k % 10 == 0:
            print(f"  [{k}/{len(combos)}] {time.time()-t0:.0f} c")
    res = pd.DataFrame(rows)
    res.to_csv(f"{out_prefix}_raw.csv", index=False)

    agg = (res.groupby(["mechanism", "frac", "method", "model"])
              [["r2", "rmse", "mae", "nrmse_imp", "var_ratio"]].mean().round(4))
    agg.to_csv(f"{out_prefix}_agg.csv")
    print(agg.unstack("frac")["r2"].round(3).to_string())
    return res, agg

# ------------------- Попарные тесты Уилкоксона + Холм ----------------
def _holm(pvals):
    """Поправка Холма: p * (m - ранг + 1) по возрастанию, кумулятивный max."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        prev = max(prev, min(1.0, p[order[rank]] * (m - rank)))
        adj[idx] = prev
    return adj

def pairwise_wilcoxon(res, metric="r2", model="linreg", alpha=0.05,
                      methods=None, exclude=("ORACLE",)):
    """
    Попарные тесты Уилкоксона по повторам (сидам) для каждой ячейки
    сетки 'механизм x доля пропусков' с поправкой Холма.
    Возвращает tidy-таблицу.
    """
    df = res[res["model"] == model].copy()
    if methods is None:
        methods = sorted(m for m in df["method"].unique() if m not in exclude)

    out = []
    for (mech, frac), cell in df.groupby(["mechanism", "frac"]):
        # pivot: строки — сиды, столбцы — методы (парность по сидам обязательна)
        piv = cell.pivot_table(index="seed", columns="method", values=metric).dropna()
        if len(piv) < 2:
            continue
        pairs = [(a, b) for a, b in itertools.combinations(methods, 2)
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
                "median_diff": round(md, 4),   # > 0: метод a лучше (для r2)
                "p_raw": round(pr, 4), "p_holm": round(ph, 4),
                "significant": ph < alpha,
                "n_pairs": len(pairs),
                "n_pairs_significant": int(np.sum(np.array(adj) < alpha)),
            })
    return pd.DataFrame(out)

def run_pairwise_all(res, out_prefix="results", alpha=0.05):
    """Запуск попарных тестов для обеих даунстрим-моделей + печать сводки."""
    for model in ("linreg", "hgb"):
        tbl = pairwise_wilcoxon(res, metric="r2", model=model, alpha=alpha)
        if tbl.empty:
            print(f"--- {model}: нет данных для попарных тестов")
            continue
        tbl.to_csv(f"{out_prefix}_pairwise_{model}.csv", index=False)

        summ = (tbl.groupby(["mechanism", "frac"])
                   .agg(pairs=("n_pairs", "first"),
                        signif=("significant", "sum"))
                   .reset_index())
        print(f"\n=== Попарные тесты Уилкоксона (+Холм), {model} ===")
        print(summ.to_string(index=False))

        sig = tbl[tbl["significant"]]
        if not sig.empty:
            print("\nЗначимые различия (после поправки Холма):")
            print(sig[["mechanism", "frac", "method_a", "method_b",
                       "median_diff", "p_holm"]].to_string(index=False))
        else:
            print("\nЗначимых различий после поправки Холма нет.")

def pairwise_tests(res, method_a="corr_vkr", method_b="mean", frac=0.40,
                   mechanism="MAR", model="linreg"):
    """Тест Уилкоксона по повторам: различие R2 двух методов значимо?"""
    sub = res[(res.frac == frac) & (res.mechanism == mechanism) &
              (res.model == model)]
    present = set(sub["method"].unique())
    if method_a not in present or method_b not in present:
        missing = [m for m in (method_a, method_b) if m not in present]
        print(f"Уилкоксон {method_a} vs {method_b}: пропущено в прогоне "
              f"{missing} — используйте --wilcoxon-all для доступных пар")
        return np.nan
    a = sub[sub.method == method_a].sort_values("seed")["r2"]
    b = sub[sub.method == method_b].sort_values("seed")["r2"]
    stat, p = wilcoxon(a.values, b.values)
    print(f"Уилкоксон {method_a} vs {method_b} | {mechanism}, {frac:.0%}, {model}: "
          f"p = {p:.4f} {'(значимо)' if p < 0.05 else '(не значимо)'}")
    return p

def plot_curves(res, out_prefix="results"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for mech in MECHANISMS:
        sub = res[(res.mechanism == mech) & (res.model == "linreg")]
        g = (sub.groupby(["method", "frac"])["r2"].mean().unstack())
        oracle = sub[sub.method == "ORACLE"].groupby("frac")["r2"].mean()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for meth in g.index:
            if meth == "ORACLE":
                continue
            ax.plot(g.columns, g.loc[meth], marker="o", label=meth)
        ax.plot(oracle.index, oracle, "k--", lw=2, label="ORACLE (без пропусков)")
        ax.set_xlabel("Доля пропусков"); ax.set_ylabel("R2 прогноза (out-of-time)")
        ax.set_title(f"Механизм {mech}: R2 прогноза vs доля пропусков")
        ax.legend(fontsize=8, ncol=2); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(f"{out_prefix}_curves_{mech}.png", dpi=150)

    # Тепловая карта: NRMSE импутации (методы x сценарии)
    sub = res[(res.model == "linreg") & res.nrmse_imp.notna()]
    g = sub.pivot_table(index=["method", "mechanism"], columns="frac",
                        values="nrmse_imp")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(g.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(g.columns)))
    ax.set_xticklabels([f"{c:.0%}" for c in g.columns])
    ax.set_yticks(range(len(g.index)))
    ax.set_yticklabels([f"{m} | {mech}" for m, mech in g.index])
    fig.colorbar(im, label="NRMSE импутации")
    ax.set_title("Качество восстановления: методы x доля пропусков x механизм")
    fig.tight_layout(); fig.savefig(f"{out_prefix}_heatmap.png", dpi=150)

# =====================================================================
# 8. ДЕМО-ДАННЫЕ (синтетика) И ТОЧКА ВХОДА
# =====================================================================
def make_synthetic(n_regions=30, years=(2018, 2023), seed=0):
    rng = np.random.default_rng(seed)
    rows, region_eff = [], rng.normal(0, 0.5, n_regions)
    for reg in range(n_regions):
        base = rng.normal(0, 1, 6)
        for y in range(years[0], years[1] + 1):
            t = (y - years[0]) / (years[1] - years[0])
            tmax = base[0] + rng.normal(0, .3) + 0.02 * t
            tmin = base[0] * .7 + rng.normal(0, .3) - 0.05 * t
            tavg = (tmax + tmin) / 2
            pr   = base[1] + rng.normal(0, .4) - 0.03 * t
            wnd  = base[2] + rng.normal(0, .3)
            hum  = 0.5 * pr + rng.normal(0, .3)
            gdd  = 2.0 * (tavg - 0.2) + rng.normal(0, .3)
            yld  = (2.0 + 0.9 * gdd + 0.6 * pr - 0.3 * wnd
                    + 0.2 * hum + region_eff[reg] + rng.normal(0, .25))
            rows.append([reg, y, tmax, tmin, tavg, pr, wnd, hum, gdd, yld])
    return pd.DataFrame(rows, columns=["region", "year"] + FEATURES + [TARGET])

def main():
    ap = argparse.ArgumentParser(description="Эксперимент: импутация -> прогноз урожайности")
    ap.add_argument("--data", default=None, help="CSV с колонками region, year, FEATURES..., yield")
    ap.add_argument("--subset", default=None,
                    help="через запятую: mean,median,knn,mice,missforest,"
                         "metric_eucl,metric_manh,metric_max,corr_vkr,hybrid_vkr,softimpute"
                         + (",catboost_nan" if HAS_CATBOOST else ""))
    ap.add_argument("--prefix", default="results", help="префикс выходных файлов")
    ap.add_argument("--wilcoxon-all", action="store_true",
                    help="попарные тесты Уилкоксона с поправкой Холма по всем парам")
    args = ap.parse_args()

    if args.data:
        df = pd.read_csv(args.data)
        print(f"Загружено {len(df)} строк из {args.data}")
    else:
        df = make_synthetic()
        print("Файл не задан — работаю на синтетике (демо-режим)")

    subset = [s.strip() for s in args.subset.split(",")] if args.subset else None

    res, agg = run_all(df, subset, args.prefix)

    # Фиксированный тест статьи: corr_vkr vs mean при 40% MAR (linreg)
    pairwise_tests(res)

    # Полные попарные тесты по флагу
    if args.wilcoxon_all:
        run_pairwise_all(res, args.prefix)

    plot_curves(res, args.prefix)
    print(f"\nГотово. Файлы: {args.prefix}_raw.csv, {args.prefix}_agg.csv, "
          f"{args.prefix}_curves_MCAR.png, {args.prefix}_curves_MAR.png, "
          f"{args.prefix}_heatmap.png"
          + (f", {args.prefix}_pairwise_linreg.csv, {args.prefix}_pairwise_hgb.csv"
             if args.wilcoxon_all else ""))

if __name__ == "__main__":
    main()
