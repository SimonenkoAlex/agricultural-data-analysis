"""Сборка панели для пайплайна из agri_long.csv (выход load_rus_stat.py).

В agri_long.csv два показателя (indicator: 'val' — валовой сбор, тыс. ц;
'urozh' — урожайность, ц/га). В панель идёт урожайность (indicator='urozh'),
значение переименовывается в yield. Климат уже сшит по (регион, год) внутри
load_rus_stat.py — здесь только фильтрация, нормализация и дедупликация.

Запуск:  python -m src.ingestion.build_panel
"""

from pathlib import Path
import logging

import pandas as pd

logger = logging.getLogger("ingestion")

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
AGRI_LONG = DATA_DIR / "agri_long.csv"
PANEL_OUT = DATA_DIR / "processed" / "panel.csv"

KEY = ["region", "crop", "year"]
CLIMATE_COLS = ["climate_tmax", "climate_tmin", "climate_tmean",
                "climate_wind", "climate_precip"]


def norm_region(s: str) -> str:
    """Канонизация имени региона — повторяет norm() из load_rus_stat.py.
    Страховка: если в будущих бюллетенях появятся новые написания."""
    import re
    s = str(s).strip().lower().replace("ё", "е")
    s = re.sub(r"\s*-\s*", " - ", s)
    s = re.sub(r"\s*\(.*?\)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def build_panel(year_min: int = 2022, year_max: int = 2025) -> pd.DataFrame:
    if not AGRI_LONG.exists():
        raise FileNotFoundError(
            f"{AGRI_LONG} не найден — сначала запустите load_rus_stat.py")

    df = pd.read_csv(AGRI_LONG, encoding="utf-8-sig")

    # только урожайность; валовой сбор остаётся в agri_long.csv
    if "indicator" not in df.columns:
        raise KeyError("В agri_long.csv нет колонки indicator — "
                       "пересоберите данные свежим load_rus_stat.py")
    df = df[df["indicator"] == "urozh"].copy()
    df["yield"] = pd.to_numeric(df["value"], errors="coerce")

    df["region"] = df["region"].map(norm_region)
    df["crop"] = df["crop"].astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    df = df.dropna(subset=["year", "yield"])
    df = df[df["year"].between(year_min, year_max)]

    # дубликаты регион-культура-год: первый, с диагностикой
    dup = df.duplicated(subset=KEY, keep=False)
    if dup.any():
        logger.warning("Дубликаты %s (оставляю первый): %s",
                       KEY, df.loc[dup, KEY].drop_duplicates().to_dict("records"))
        df = df.drop_duplicates(subset=KEY, keep="first")

    # климат: проверка полноты присоединения
    missing_clim = df[CLIMATE_COLS].isna().all(axis=1)
    if missing_clim.any():
        logger.warning("Строк без климата: %d — проверьте ALIASES "
                       "или догрузите климат", missing_clim.sum())

    keep = KEY + ["yield"] + CLIMATE_COLS
    if "flags" in df.columns:
        keep.append("flags")
    df = df[keep]

    PANEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PANEL_OUT, index=False, encoding="utf-8-sig")
    logger.info("Панель сохранена: %s (%d строк, %d регионов, %d культур)",
                PANEL_OUT, len(df), df["region"].nunique(), df["crop"].nunique())
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    build_panel()
