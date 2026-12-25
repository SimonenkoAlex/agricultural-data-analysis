"""Сбор данных из бюллетеней Росстата «Валовые сборы и урожайность
сельскохозяйственных культур» (часть 1) за 2022–2025 гг. Файлы скачиваются
вручную и лежат в data/input: Val1_2022.xlsx, ..., Val1_2025.xlsx.

Каждый бюллетень содержит два показателя на разных листах:
  - валовой сбор (листы 104*), тыс. центнеров;
  - урожайность  (листы 123*/120_1*), ц с 1 га убранной площади.
Оба показателя разбираются; целевой для прогнозирования — урожайность.

Климат берётся из climate_regions.csv (Open-Meteo ERA5, скрипт
load_climate.py / overload_climate.py) и сшивается по (регион, год).
Имена регионов нормализуются (регистр, ё/е, тире, скобочные пояснения),
расхождения закрываются словарём ALIASES.

Выход:
  data/SborVal<Культура>T.xlsx  — валовой сбор, широкий вид (регион × годы);
  data/Urozh<Культура>T.xlsx    — урожайность, широкий вид;
  data/AgriculturalT.xlsx       — сводная широкая таблица (оба показателя);
  data/agri_long.csv            — длинная таблица:
      region | crop | indicator ('val'|'urozh') | year | value | climate_* | flags
  Свежий бюллетень имеет приоритет (keep='first') — Росстат уточняет
  данные задним числом, свежая редакция правильнее.
"""

import re
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd

# ----------------------------- конфигурация -----------------------------

INPUT_FILES = {
    2025: Path('data/input/Val1_2025.xlsx'),
    2024: Path('data/input/Val1_2024.xlsx'),
    2023: Path('data/input/Val1_2023.xlsx'),
    # 2022: Path('data/input/Val1_2022.xlsx'),
    # 2021: Path('data/input/Val1_2021.xlsx'),
}

# порядок обработки бюллетеней: свежий первым -> его значения приоритетны
YEARS = [2025, 2024, 2023]

CROPS = {                # метка -> ключевые слова заголовка листа
    'горох':    ['горох'],
    'фасоль':   ['фасоль'],
    'чечевица': ['чечевица'],
    'вики':     ['вика', 'виковые'],
    'люпин':    ['люпин'],
    'нут':      ['нут '],       # пробел, чтобы не ловить «нутритивный»
    'сорго':    ['сорго'],
}

SERVICE_RE = re.compile(
    r'ФЕДЕРАЛЬНЫЙ ОКРУГ|РОССИЙСКАЯ ФЕДЕРАЦИЯ|г\.?\s*Москва|г\.?\s*Севастополь',
    re.IGNORECASE)

YEAR_RE = re.compile(r'^(20\d{2})(\.0+)?$')

OUT_DIR = Path('data')

# ----------------------------- климат -----------------------------

CLIMATE_FILE = Path('data/climate_regions.csv')
CLIMATE_VARS = ['tmax', 'tmin', 'tmean', 'wind', 'precip']

ALIASES = {
    'Кемеровская область - Кузбасс': 'Кемеровская область',
    'Чувашская Республика - Чувашия': 'Чувашская Республика',
    'Ханты-Мансийский автономный округ - Югра': 'Ханты-Мансийский АО',
    'Республика Крым и Севастополь': 'Республика Крым',
}


def norm(s):
    """Каноническое имя региона: регистр, ё, тире, скобки-пояснения."""
    s = str(s).strip().lower().replace('ё', 'е')
    s = re.sub(r'\s*-\s*', ' - ', s)
    s = re.sub(r'\s*\(.*?\)', '', s)      # «(Адыгея)», «(кроме ХМАО и ЯНАО)»
    return re.sub(r'\s+', ' ', s).strip()


def apply_aliases(series):
    """Применяет ALIASES к серии канонических имён."""
    mapping = {norm(k): norm(v) for k, v in ALIASES.items()}
    return series.map(lambda s: mapping.get(s, s))


def load_climate():
    """Читает climate_regions.csv; возвращает (широкий вид, длинный вид).

    Широкий: на регион — колонки climate_<параметр> (<год>), флаги по годам.
    Длинный: _key | year | climate_* | flags — для сшивки с agri_long.
    """
    if not CLIMATE_FILE.exists():
        print(f'!! нет файла {CLIMATE_FILE} — запустите загрузку климата')
        return None, None
    clim = pd.read_csv(CLIMATE_FILE, encoding='utf-8-sig')

    # канонизация имён колонок: climate_tmax или tmax -> climate_tmax
    ren = {}
    for v in CLIMATE_VARS:
        for cand in (f'climate_{v}', v):
            if cand in clim.columns:
                ren[cand] = f'climate_{v}'
                break
        else:
            raise KeyError(f'В {CLIMATE_FILE} не найдено ни climate_{v}, '
                           f'ни {v} — проверьте заголовок файла')
    clim = clim.rename(columns=ren)

    canon = [f'climate_{v}' for v in CLIMATE_VARS]

    clim['_key'] = apply_aliases(clim['region'].map(norm))

    dup = clim.duplicated(subset=['_key', 'year'], keep=False)
    if dup.any():
        print('!! дубликаты регион-год в климате (оставляю первое):')
        print(clim.loc[dup, ['region', 'year']].drop_duplicates())
        clim = clim.drop_duplicates(subset=['_key', 'year'], keep='first')

    clim_long = clim[['_key', 'year'] + canon + ['flags']]

    years = sorted(clim['year'].unique(), reverse=True)
    wide = clim.pivot(index='_key', columns='year', values=canon)
    wide.columns = [f'{v} ({y})' for v, y in wide.columns]   # climate_tmax (2025)
    wide = wide.reset_index()
    print(f'Климат: {clim["region"].nunique()} регионов, годы {years}')
    return wide, clim_long


def attach_climate_long(long_df, clim_long):
    """Сшивает длинную таблицу с климатом по (регион, год)."""
    if clim_long is None:
        return long_df
    key = apply_aliases(long_df['region'].map(norm))
    return (long_df.assign(_key=key)
            .merge(clim_long, on=['_key', 'year'], how='left')
            .drop(columns='_key'))


# ----------------------------- загрузка книг -----------------------------

def load_book(path):
    """Открывает бюллетень: .xlsx напрямую, .zip — с извлечением tab123.xls."""
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as zf:
            data = zf.read('tab123.xls')
        return pd.ExcelFile(BytesIO(data), engine='xlrd')
    return pd.ExcelFile(path, engine='openpyxl')


def find_sheet(book, keywords, mode='val'):
    """Ищет лист культуры. mode='val' — валовой сбор, mode='yield' — урожайность.

    Листы различаются по заголовку: у валового сбора в шапке есть слово
    «валов», у урожайности — «урожайн». Бюллетень содержит оба вида листов,
    поэтому поиск по одному лишь названию культуры находит не тот лист.
    """
    want = 'урожайн' if mode == 'yield' else 'валов'
    for name in book.sheet_names:
        head = pd.read_excel(book, sheet_name=name, header=None, nrows=8)
        text = ' '.join(head.astype(str).fillna('').values.ravel()).lower()
        if any(k in text for k in keywords) and want in text:
            return name
    return None

# ----------------------------- разбор листов -----------------------------


def find_year_row(raw):
    """Строка заголовка с годами: максимум полных совпадений «2025»/«2024.0»."""
    best_row, best_hits = None, 0
    for i in range(min(15, len(raw))):
        hits = sum(bool(YEAR_RE.fullmatch(str(v).strip()))
                   for v in raw.iloc[i] if pd.notna(v))
        if hits > best_hits:
            best_row, best_hits = i, hits
    return (best_row, best_hits) if best_hits >= 2 else (None, best_hits)


def data_start_row(raw, after_row):
    """Данные начинаются после строки-оглавления колонок (буква A, 1, 2...)."""
    for i in range(after_row, min(after_row + 5, len(raw))):
        if str(raw.iat[i, 0]).strip() == 'A':
            return i + 1
    return after_row + 1


def to_num(v):
    """Числа Росстата к float; заглушки «…», «...», «—», «x» -> NaN.
    Десятичный разделитель может быть запятой."""
    if pd.isna(v):
        return None
    s = str(v).strip().replace(' ', '').replace(',', '.')
    num = pd.to_numeric(s, errors='coerce')
    return float(num) if pd.notna(num) else None


def parse_sheet(book, sheet):
    """Разбирает лист валового сбора в длинную таблицу
    subject | year | value. Находит строку с годами, определяет для каждого
    года колонку «Хозяйства всех категорий», пропускает колонки процентов."""
    raw = pd.read_excel(book, sheet_name=sheet, header=None)

    best_row, best_hits = find_year_row(raw)
    if best_row is None:
        print(f'   ! нет строки с годами ({best_hits} совпадений)')
        return pd.DataFrame(columns=['subject', 'year', 'value'])

    year_map = {}
    for j, v in enumerate(raw.iloc[best_row]):
        m = YEAR_RE.fullmatch(str(v).strip()) if pd.notna(v) else None
        if m:
            year_map.setdefault(int(m.group(1)), j)

    # подписи категорий под годами (merged cells -> ffill)
    cat_row = raw.iloc[best_row + 1].ffill()

    # для каждого года выбираем колонку «Хозяйства всех категорий»
    picks, current = {}, None
    for j in range(raw.shape[1]):
        head = str(raw.iat[best_row, j]).strip() if pd.notna(raw.iat[best_row, j]) else ''
        if YEAR_RE.fullmatch(head):
            current = int(head)
        if 'в %' in head:                 # колонки «2025 в % к 2024» и прочие %
            continue
        cat = str(cat_row.iat[j]).lower() if pd.notna(cat_row.iat[j]) else ''
        if current is not None and 'всех категор' in cat:
            picks[current] = j            # последний столбец блока этого года

    if not picks:                         # старые листы: годы сразу = данные
        picks = dict(year_map)
    print(f'   колонки по годам: {picks}')

    data_start = data_start_row(raw, best_row + 1)

    rows = []
    skipped = 0
    for i in range(data_start, len(raw)):
        subj = raw.iat[i, 0]
        if pd.isna(subj) or SERVICE_RE.search(str(subj)):
            continue
        for year, col in picks.items():
            val = raw.iat[i, col] if col < raw.shape[1] else None
            num = to_num(val)
            if num is None:
                skipped += 1  # «…» = регион без данных по культуре
                continue
            rows.append({'subject': str(subj).strip(),
                         'year': year, 'value': num})
    if skipped:
        print(f'   пропущено заглушек «…»: {skipped}')
    return pd.DataFrame(rows)


def parse_yield_sheet(book, sheet):
    """Разбирает лист урожайности (123*/120_1*). Разметка отличается от
    валового сбора: метка «Хозяйства всех категорий» стоит НАД блоком
    колонок лет, под ней подписи «2025», «2024», «... в % к ...»."""
    raw = pd.read_excel(book, sheet_name=sheet, header=None)

    hvk_row = None
    for i in range(min(10, len(raw))):
        if any('всех категор' in str(v).lower()
               for v in raw.iloc[i] if pd.notna(v)):
            hvk_row = i
            break
    if hvk_row is None:
        print('   ! строка «Хозяйства всех категорий» не найдена')
        return pd.DataFrame(columns=['subject', 'year', 'value'])

    # годы — в следующей строке
    picks = {}
    for j, v in enumerate(raw.iloc[hvk_row + 1]):
        if pd.notna(v):
            m = YEAR_RE.fullmatch(str(v).strip())
            if m:
                picks.setdefault(int(m.group(1)), j)
    print(f'   колонки по годам: {picks}')

    data_start = data_start_row(raw, hvk_row + 1)

    rows = []
    skipped = 0
    for i in range(data_start, len(raw)):
        subj = raw.iat[i, 0]
        if pd.isna(subj) or SERVICE_RE.search(str(subj)):
            continue
        for year, col in picks.items():
            val = raw.iat[i, col] if col < raw.shape[1] else None
            num = to_num(val)
            if num is None:
                skipped += 1        # «…» = регион без данных по культуре
                continue
            rows.append({'subject': str(subj).strip(),
                         'year': year, 'value': num})
    if skipped:
        print(f'   пропущено заглушек «…»: {skipped}')
    return pd.DataFrame(rows)

# ----------------------------- сборка -----------------------------


def wide_from_long(long_df, value_col='value'):
    """Широкий вид: регионы по строкам, годы по колонкам."""
    w = long_df.pivot_table(index='subject', columns='year',
                            values=value_col, aggfunc='first')
    w.columns = [f'{c}' for c in w.columns]
    return w.reset_index()


def main():
    clim_wide, clim_long = load_climate()

    long_all = []          # длинные записи всех бюллетеней, в порядке YEARS
    wide_book = {}         # широкий свод для AgriculturalT.xlsx

    for year_bulletin in YEARS:
        path = INPUT_FILES.get(year_bulletin)
        if path is None or not path.exists():
            print(f'-- бюллетень {year_bulletin} отсутствует, пропускаю')
            continue

        print(f'\n=== {path.name} ===')
        book = load_book(path)

        for crop_label, kws in CROPS.items():
            for indicator, mode, prefix in (
                    ('val', 'val', 'SborVal'),
                    ('urozh', 'yield', 'Urozh')):
                sheet = find_sheet(book, kws, mode=mode)
                if sheet is None:
                    print(f'   ! {crop_label}: лист {indicator} не найден')
                    continue
                if mode == 'yield':
                    long_df = parse_yield_sheet(book, sheet)
                else:
                    long_df = parse_sheet(book, sheet)
                if long_df.empty:
                    print(f'   ! {crop_label}: {indicator} — пусто')
                    continue
                long_df['crop'] = crop_label
                long_df['indicator'] = indicator
                long_all.append(long_df)

                # широкий вид по культуре: свежий бюллетень приоритетнее
                w = wide_from_long(long_df)
                fname = OUT_DIR / f'{prefix}{crop_label.capitalize()}T.xlsx'
                if fname.exists():
                    prev = pd.read_excel(fname, engine='openpyxl')
                    w = (pd.concat([w, prev])
                         .drop_duplicates(subset='subject', keep='first'))
                w.to_excel(fname, index=False)
                print(f'   {crop_label} [{indicator}]: {len(long_df)} строк '
                      f'-> {fname.name} (лист «{sheet}»)')

                if indicator == 'urozh':      # в сводную — только урожайность
                    wide_book[crop_label] = w

    if not long_all:
        print('\n!! не разобрано ни одной таблицы — проверьте INPUT_FILES')
        return

    agri = pd.concat(long_all, ignore_index=True)

    # ключ нормализации ДО дедупликации: «Архангельская область (кроме НАО)»
    # и «Архангельская область» — это один регион
    agri['_key'] = apply_aliases(agri['subject'].map(norm))

    before = len(agri)
    agri = agri.drop_duplicates(subset=['_key', 'crop', 'indicator', 'year'],
                                keep='first')  # первый = свежий бюллетень
    agri = agri.drop(columns='subject').rename(columns={'_key': 'region'})
    agri['region'] = agri['region'].str.capitalize()  # «архангельская область» -> читаемое имя

    agri = attach_climate_long(agri, clim_long)

    out = OUT_DIR / 'agri_long.csv'
    agri.to_csv(out, index=False, encoding='utf-8-sig')

    # сводная широкая таблица по урожайности
    if wide_book:
        with pd.ExcelWriter(OUT_DIR / 'AgriculturalT.xlsx') as xw:
            for crop_label, w in wide_book.items():
                w.to_excel(xw, sheet_name=crop_label[:28], index=False)

    # итоговая сводка
    print(f'\nСохранено: {out} — {len(agri)} строк')
    print(agri.groupby(['indicator', 'crop'])
          .agg(rows=('year', 'size'), regions=('region', 'nunique'),
               years=('year', lambda s: f'{s.min()}–{s.max()}'))
          .to_string())

    no_clim = agri['climate_tmean'].isna() if 'climate_tmean' in agri else None
    if no_clim is not None and no_clim.any():
        print(f'\n!! строк без климата: {no_clim.sum()} — '
              'проверьте ALIASES или догрузите климат (overload_climate.py)')


if __name__ == '__main__':
    main()
