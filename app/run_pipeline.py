"""
run_pipeline.py — ядро прототипа системы прогнозирования урожайности.

Полная цепочка: загрузка → очистка → импутация → признаки → обучение → прогноз → отчёт.

Запуск:
    python run_pipeline.py --config config.yaml
    python run_pipeline.py --config config.yaml --stage forecast   # только прогноз без переобучения
"""

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

logger = logging.getLogger("pipeline")


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

@dataclass
class Config:
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    reports_dir: Path = Path("reports")
    # учебный период и тестовый год для out-of-time оценки
    train_years: tuple = (2018, 2019, 2020)
    test_year: int = 2021
    target_col: str = "yield"            # урожайность, ц/га
    # импутация: None = обучать на полных данных (база сравнения)
    imputer: str | None = "missforest"
    imputer_params: dict = field(default_factory=dict)
    model: str = "hgb"                   # "linear" | "hgb"
    random_state: int = 42

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg = cls(
            raw_dir=Path(raw.get("raw_dir", "data/raw")),
            processed_dir=Path(raw.get("processed_dir", "data/processed")),
            reports_dir=Path(raw.get("reports_dir", "reports")),
            test_year=raw.get("test_year", 2021),
            target_col=raw.get("target_col", "yield"),
            imputer=raw.get("imputer"),
            imputer_params=raw.get("imputer_params", {}),
            model=raw.get("model", "hgb"),
        )
        cfg.train_years = tuple(raw.get("train_years", [2018, 2019, 2020]))
        return cfg


# ---------------------------------------------------------------------------
# Стадия 1. Загрузка сырых данных
# ---------------------------------------------------------------------------

def load_raw(cfg: Config) -> pd.DataFrame:
    """Панель собрана отдельным шагом ingestion (build_panel.py)."""
    panel = pd.read_csv(cfg.raw_dir.parent / "processed" / "panel.csv",
                        encoding="utf-8-sig")
    logger.info("Загружена панель: %d строк, %d столбцов", *panel.shape)
    return panel


# ---------------------------------------------------------------------------
# Стадия 2. Очистка и валидация
# ---------------------------------------------------------------------------

def clean_panel(panel: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Дедупликация, типы, контроль ключевых полей."""
    before = len(panel)
    panel = panel.drop_duplicates(subset=["region", "crop", "year"])
    panel = panel[panel["year"].between(min(cfg.train_years), cfg.test_year)]

    # явные некорректные значения урожайности -> NaN (импутация разберётся)
    if cfg.target_col in panel:
        panel.loc[panel[cfg.target_col] <= 0, cfg.target_col] = np.nan

    logger.info("Очистка: %d -> %d строк", before, len(panel))
    if panel.empty:
        raise ValueError("После очистки не осталось данных — проверьте сырые файлы")
    return panel.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Стадия 3. Импутация (регламент выбора — единая точка)
# ---------------------------------------------------------------------------

def choose_imputer(panel: pd.DataFrame, cfg: Config):
    """
    Автоматический выбор стратегии по регламенту из статьи:
      - мало пропусков (<= 10 %) и MCAR-подобный механизм -> простые подстановки;
      - табличные данные с смешанными типами -> missForest;
      - сильные корреляции между признаками -> MICE / SoftImpute.
    """
    miss_rate = panel.isna().mean().mean()
    logger.info("Общий уровень пропусков: %.1f%%", 100 * miss_rate)

    if miss_rate <= 0.10:
        return ("median", {})
    if cfg.imputer == "missforest" or (panel.select_dtypes("object").shape[1] > 0):
        return ("missforest", cfg.imputer_params)
    return ("mice", cfg.imputer_params)


def apply_imputation(panel: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    method, params = choose_imputer(panel, cfg)
    logger.info("Импутация: %s %s", method, params or "")

    if method == "median":
        out = panel.copy()
        num_cols = out.select_dtypes("number").columns
        out[num_cols] = out[num_cols].fillna(out[num_cols].median())
        return out

    if method == "missforest":
        # TODO: вместо заглушки подключите вашу реализацию из ВКР
        # (sklearn-extra MissingForest или собственный класс).
        out = panel.copy()
        num_cols = out.select_dtypes("number").columns
        out[num_cols] = out[num_cols].fillna(out[num_cols].median())
        logger.warning("missForest пока заменён медианой — подключите ВКР-реализацию")
        return out

    if method == "mice":
        # TODO: подключите sklearn.experimental.enable_iterative_imputer
        # и IterativeImputer — это ближайший аналог MICE в sklearn.
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        num_cols = panel.select_dtypes("number").columns
        out = panel.copy()
        out[num_cols] = IterativeImputer(random_state=cfg.random_state, **params
                                         ).fit_transform(panel[num_cols])
        return out

    raise ValueError(f"Неизвестный метод импутации: {method}")


# ---------------------------------------------------------------------------
# Стадия 4. Признаки
# ---------------------------------------------------------------------------

def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Категориальные признаки -> коды; лаговые и агрегированные признаки."""
    out = panel.copy()

    for col in ("region", "crop"):
        if col in out.columns:
            out[col + "_code"] = out[col].astype("category").cat.codes

    # лаг урожайности на год и культуру — сильный признак для короткой панели
    out = out.sort_values(["region", "crop", "year"])
    out["yield_lag1"] = out.groupby(["region", "crop"])[out.columns[0]].shift(1) \
        if False else out.groupby(["region", "crop"])["yield"].shift(1)

    return out


# ---------------------------------------------------------------------------
# Стадия 5. Модель и обучение (out-of-time)
# ---------------------------------------------------------------------------

def make_model(cfg: Config):
    if cfg.model == "linear":
        return LinearRegression()
    if cfg.model == "hgb":
        return HistGradientBoostingRegressor(random_state=cfg.random_state)
    raise ValueError(f"Неизвестная модель: {cfg.model}")


def fit_and_predict(panel: pd.DataFrame, cfg: Config) -> dict:
    key_cols = ("region", "crop", "year", cfg.target_col)
    excluded = set(key_cols) | {"flags"}  # QC-флаги не признак

    feature_cols = [c for c in panel.columns
                    if c not in excluded
                    and pd.api.types.is_numeric_dtype(panel[c])]

    dropped = [c for c in panel.columns if c not in feature_cols and c not in key_cols]
    if dropped:
        logger.info("Исключены из признаков (не числовые): %s", dropped)

    train = panel[panel["year"].isin(cfg.train_years)].dropna(subset=[cfg.target_col])
    test = panel[panel["year"] == cfg.test_year].dropna(subset=[cfg.target_col])

    model = make_model(cfg)
    model.fit(train[feature_cols], train[cfg.target_col])

    pred = model.predict(test[feature_cols])
    rmse = float(np.sqrt(mean_squared_error(test[cfg.target_col], pred)))
    logger.info("Out-of-time RMSE (%d г.): %.3f", cfg.test_year, rmse)
    # ================= Первая диагностика: сравнение с наивным баслайном ===============================
    # баслайны считаем на строках, где лаг определён
    has_lag = test["yield_lag1"].notna()
    n_no_lag = int((~has_lag).sum())
    if n_no_lag:
        logger.info("Без lag1 в тесте: %d строк (пара регион-культура впервые за панель)",
                    n_no_lag)

    naive = test.loc[has_lag, "yield_lag1"].values
    y_true_lag = test.loc[has_lag, cfg.target_col].values
    rmse_naive = float(np.sqrt(mean_squared_error(y_true_lag, naive)))

    # баслайн 2 — среднее по культуре на train (работает на всех строках)
    crop_mean = train.groupby("crop")[cfg.target_col].mean()
    naive2 = test["crop"].map(crop_mean).values
    rmse_crop = float(np.sqrt(mean_squared_error(test[cfg.target_col], naive2)))

    logger.info("Баслайн lag1: RMSE %.3f (на %d строках) | "
                "Баслайн среднее по культуре: RMSE %.3f (на всех %d)",
                rmse_naive, has_lag.sum(), rmse_crop, len(test))

    rmse_model_lag = float(np.sqrt(
        mean_squared_error(y_true_lag, pred[has_lag.values])))
    logger.info("RMSE модели на тех же %d строках: %.3f",
                has_lag.sum(), rmse_model_lag)
    # ===============================================================================================
    return {
        "model": model,
        "feature_cols": feature_cols,
        "rmse": rmse,
        "predictions": test[["region", "crop", "year"]].assign(
            predicted=pred, actual=test[cfg.target_col].values),
    }


# ---------------------------------------------------------------------------
# Стадия 6. Прогноз на следующий год и отчёт
# ---------------------------------------------------------------------------

def forecast_next_year(panel: pd.DataFrame, result: dict, cfg: Config,
                       next_year: int) -> pd.DataFrame:
    latest = panel[panel["year"] == cfg.test_year].copy()
    latest["year"] = next_year
    # лаг теперь равен фактической урожайности последнего года
    latest["yield_lag1"] = latest[cfg.target_col]

    model, cols = result["model"], result["feature_cols"]
    forecast = latest[["region", "crop", "year"]].assign(
        predicted=model.predict(latest[cols]))
    return forecast.sort_values(["crop", "region"])


def save_reports(cfg: Config, result: dict, forecast: pd.DataFrame) -> None:
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    result["predictions"].to_csv(cfg.reports_dir / "backtest_oot.csv", index=False)
    forecast.to_csv(cfg.reports_dir / "forecast_next_year.csv", index=False)
    with open(cfg.reports_dir / "metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"RMSE (out-of-time {cfg.test_year}): {result['rmse']:.4f}\n")
    logger.info("Отчёты сохранены в %s", cfg.reports_dir)


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------

STAGES = ("ingest", "clean", "impute", "features", "train", "forecast")


def main() -> None:
    parser = argparse.ArgumentParser(description="Пайплайн прогноза урожайности")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--stage", default="forecast", choices=STAGES,
                        help="последняя стадия: train — обучение и бэктест, "
                             "forecast — обучение + прогноз")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = Config.from_yaml(Path(args.config))

    panel = clean_panel(load_raw(cfg), cfg)          # ingest + clean
    panel = apply_imputation(panel, cfg)             # impute
    panel = build_features(panel)                    # features
    result = fit_and_predict(panel, cfg)             # train (out-of-time)

    if args.stage == "forecast":
        forecast = forecast_next_year(panel, result, cfg, cfg.test_year + 1)
        save_reports(cfg, result, forecast)


if __name__ == "__main__":
    main()
