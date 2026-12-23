# -*- coding: utf-8 -*-
"""
load_agri.py — загрузка и согласование данных Росстата с форматом
эксперимента experiment_imputation.py.

Использование:
    python load_agri.py data/AgriculturalT.xlsx agri_long.csv
    python load_agri.py --selftest data\\AgriculturalT.xlsx              # проверка распознавания колонок
или из кода:
    from load_agri import load_rosstat
    data, report = load_rosstat("AgriculturalT.xlsx")

Прогнать полный эксперимент на этих данных:
    python experiment_imputation.py --data agri_long.csv
"""

import re
import argparse
import unicodedata
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Согласование со скелетом experiment_imputation.py
# ---------------------------------------------------------------------------
KEY_COLS = ["region", "year", "crop"]
TARGET = "yield"
FEATURES = ["tmax", "tmin", "tmean", "wind", "precip"]
MAR_DRIVER = "precip"
SKELETON_COLS = KEY_COLS + [TARGET] + FEATURES

YEARS = [2025, 2024, 2023, 2022]

# Кириллические буквы сводим к единой канонической форме, чтобы парсер не
# зависел от того, какой алфавит (кириллица/латиница) использован в заголовках.
CANON = {
    "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "у": "y",
    "к": "k", "м": "m", "н": "n", "т": "t", "в": "v", "д": "d", "и": "i",
    "б": "b", "г": "g", "ж": "zh", "з": "z", "й": "j", "л": "l", "ф": "f",
    "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "", "ы": "y",
    "ь": "", "э": "e", "ю": "yu", "я": "ya",
}
# Токены признаков в канонической форме
TOKEN_MAP = [
    ("max", "tmax"), ("makc", "tmax"),
    ("min", "tmin"),
    ("mean", "tmean"), ("cped", "tmean"), ("cp", "tmean"),
    ("vetep", "wind"), ("vetp", "wind"), ("wind", "wind"),
    ("ocadk", "precip"), ("ocad", "precip"), ("precip", "precip"), ("rain", "precip"),
]
# Порядок признаков в стандартном файле Росстата (для позиционного fallback)
FEATURE_ORDER = ["tmax", "tmin", "tmean", "wind", "precip"]

# год в скобках: (2018), (2018.0), (2018 г.) / (2018 g.)
YEAR_RE = re.compile(r"\(\s*(\d{4})(?:\.0)?(?:\s*[гg]\.?)?\s*\)")

RANGES = {
    "tmax": (-50, 60), "tmin": (-70, 60), "tmean": (-60, 60),
    "wind": (0, 60), "precip": (0, 500),
}


def _normalize(col_str):
    """NFKC, удаление невидимых символов, нижний регистр, канонизация алфавита."""
    s = unicodedata.normalize("NFKC", str(col_str))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    s = s.replace("℃", "").lower().replace("°c", "")
    s = "".join(CANON.get(ch, ch) for ch in s)
    return re.sub(r"\s+", " ", s).strip()


def _parse_weather_columns(columns):
    """Распознавание погодных колонок по году в скобках + токену названия.
    Fallback: если год найден, а параметр не опознан — назначается по позиции
    внутри группы года (стандартный порядок Росстата)."""
    # --- шаг 1: собираем колонки с годом и пытаемся распознать по токену ---
    parsed, unknown_by_year = {}, {}
    for col in columns:
        norm = _normalize(col)
        m = YEAR_RE.search(norm)
        if not m:
            continue
        feat = None
        for token, f in TOKEN_MAP:
            if token in norm:
                feat = f
                break
        year = int(m.group(1))
        if feat:
            parsed[col] = (feat, year)
        else:
            unknown_by_year.setdefault(year, []).append(col)

    # --- шаг 2: нераспознанные — по позиции внутри группы года ---
    for year, cols in unknown_by_year.items():
        already = {f for (f, y) in parsed.values() if y == year}
        free = [f for f in FEATURE_ORDER if f not in already]
        if len(free) == len(cols):          # однозначно: по порядку
            for col, feat in zip(cols, free):
                parsed[col] = (feat, year)
    return parsed


def debug_headers(path, sheet=0):
    """Диагностика: показывает, как парсер видит каждый заголовок файла
    (включая коды символов — букв-двойников и невидимых символов не остаётся)."""
    raw = pd.read_excel(path, sheet_name=sheet)
    parsed = _parse_weather_columns(raw.columns)
    print(f"Колонок в файле: {len(raw.columns)}, распознано погодных: {len(parsed)}")
    for col in raw.columns:
        norm = _normalize(col)
        cps = " ".join(f"U+{ord(ch):04X}" for ch in str(col) if ord(ch) > 127)
        status = ""
        if col in parsed:
            status = f"OK -> {parsed[col][0]} {parsed[col][1]}"
        elif YEAR_RE.search(norm):
            status = "ГОД ЕСТЬ, ТОКЕН НЕ НАЙДЕН"
        print(f"  {str(col)!r:30} norm={norm!r:25} {status}"
              + (f"   коды: {cps}" if cps else ""))


def load_rosstat(path, sheet=0, clean_outliers=True, verbose=True):
    """Читает широкую таблицу Росстата и разворачивает в длинный формат скелета:
    region | year | crop | yield | tmax | tmin | tmean | wind | precip."""
    report = {}
    raw = pd.read_excel(path, sheet_name=sheet)

    # --- 1. Урожайность: melt колонок-годов --------------------------------
    yield_cols = [c for c in raw.columns if str(c).strip() in map(str, YEARS)]
    if not yield_cols:
        raise ValueError("Не найдены колонки урожайности по годам (2021..2018).")

    raw = raw.copy()
    raw["__row"] = np.arange(len(raw))
    long_y = raw.melt(
        id_vars=["__row", "subject", "label"],
        value_vars=yield_cols, var_name="year", value_name=TARGET,
    )
    long_y["year"] = long_y["year"].astype(str).str.strip().astype(int)
    long_y = long_y.rename(columns={"subject": "region", "label": "crop"})

    # --- 2. Погода: разбор колонок и сшивка по индексу источника и году ----
    wcols = _parse_weather_columns(raw.columns)
    if not wcols:
        preview = [repr(c) for c in raw.columns[:30]]
        raise ValueError(
            "Не найдены погодные колонки. Запустите диагностику:\n"
            "    python load_agri.py --selftest " + path +
            "\nЗаголовки, как их видит pandas:\n" + "\n".join(preview)
        )

    frames = {}
    for col, (feat, year) in wcols.items():
        frames.setdefault(year, {})[feat] = raw[col]
    weather_long = []
    for year, feats in sorted(frames.items(), reverse=True):
        w = pd.DataFrame(feats)
        w.insert(0, "__row", raw["__row"])
        w.insert(1, "year", year)
        weather_long.append(w)
    weather_long = pd.concat(weather_long, ignore_index=True)

    data = long_y.merge(weather_long, on=["__row", "year"], how="left")
    data = data.drop(columns="__row").reset_index(drop=True)

    # --- 3. Контроль качества ---------------------------------------------
    dup_mask = data.duplicated(subset=KEY_COLS, keep="first")
    n_dup = int(dup_mask.sum())
    if n_dup:
        data = data[~dup_mask].reset_index(drop=True)
    report["duplicates_removed"] = n_dup

    neg_precip = int((data["precip"] < 0).sum())
    if neg_precip:
        data.loc[data["precip"] < 0, "precip"] = np.nan
    report["negative_precip_fixed"] = neg_precip

    n_outliers = 0
    if clean_outliers:
        for feat, (lo, hi) in RANGES.items():
            bad = ~data[feat].between(lo, hi)
            n_outliers += int(bad.sum())
            data.loc[bad, feat] = np.nan
    report["outliers_to_nan"] = n_outliers

    for col in FEATURES + [TARGET]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    report["missing_per_column"] = {c: int(data[c].isna().sum()) for c in SKELETON_COLS}
    report["n_rows"] = len(data)
    report["crops"] = sorted(data["crop"].unique().tolist())
    report["years"] = sorted(data["year"].unique().tolist())

    if verbose:
        print("=== Отчёт о загрузке ===")
        print(f"строк: {report['n_rows']}, культур: {len(report['crops'])}, "
              f"годы: {report['years']}")
        print(f"дубликатов удалено: {n_dup}, отрицательных осадков: {neg_precip}, "
              f"выбросов -> NaN: {n_outliers}")
        print("пропуски до порчи:", report["missing_per_column"])

    return data, report


def check_skeleton_compat(data, verbose=True):
    """Проверка совместимости датафрейма со скелетом experiment_imputation.py."""
    problems = []
    for col in SKELETON_COLS:
        if col not in data.columns:
            problems.append(f"нет колонки '{col}'")
    if verbose:
        if problems:
            print("НЕСОВМЕСТИМО СО СКЕЛЕТОМ:", "; ".join(problems))
        else:
            print(f"Совместимость со скелетом: OK (MAR-драйвер '{MAR_DRIVER}' доступен)")
    return len(problems) == 0


def main():
    ap = argparse.ArgumentParser(description="Росстат -> длинный формат скелета")
    ap.add_argument("input", nargs="?", default=None,
                    help="путь к xlsx Росстата, напр. AgriculturalT.xlsx")
    ap.add_argument("output", nargs="?", default="agri_long.csv")
    ap.add_argument("--sheet", type=int, default=0)
    ap.add_argument("--selftest", action="store_true",
                    help="показать, как парсер видит заголовки файла, и выйти")
    args = ap.parse_args()

    if args.input is None:
        ap.error("укажите путь к файлу, напр.: python load_agri.py AgriculturalT.xlsx")
    if args.selftest:
        debug_headers(args.input, sheet=args.sheet)
        return

    data, _ = load_rosstat(args.input, sheet=args.sheet)
    check_skeleton_compat(data)
    data.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Сохранено: {args.output}")


if __name__ == "__main__":
    main()
