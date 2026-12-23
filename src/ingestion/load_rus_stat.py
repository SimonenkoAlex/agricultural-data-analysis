"""Сбор данных по урожайности культур из бюллетеней Росстата
«Валовые сборы и урожайность сельскохозяйственных культур» (часть 1)
за 2022-2025 гг. Файлы скачиваются вручную и лежат в data/input:
Val1_2022.xlsx, Val1_2023.xlsx, ..., Val1_2025.xlsx.

Климат берётся из climate_regions.csv (Open-Meteo ERA5, скрипт
climate_loader.py) и сшивается по (регион, год) — позиционного
сшивания и «Острова Визе» больше нет. Имена регионов нормализуются
(регистр, ё/е, тире, скобочные пояснения), расхождения закрываются
словарём ALIASES.

Выход: data/SborVal<Культура>T.xlsx по каждой культуре,
       сводный data/AgriculturalT.xlsx
       и data/agri_long.csv — длинная таблица для кластеризации.
       agricultural-data-analysis
"""

import re
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd

# ----------------------------- конфигурация -----------------------------

INPUT_FILES = {
    2025: Path('../../data/input/Val1_2025.xlsx'),
    2024: Path('../../data/input/Val1_2024.xlsx'),
    2023: Path('../../data/input/Val1_2023.xlsx'),
    # 2022: Path('data/input/Val1_2022.xlsx'),
    # 2021: Path('data/input/Val1_2021.xlsx'),   # если остался старый zip — укажите Val1_2021.zip
}

YEARS = [2025, 2024, 2023, 2022]   # порядок колонок в выходных таблицах

CROPS = {                # имя файла -> (метка, ключевые слова заголовка листа)
    'Peas':      ('горох',    ['горох']),
    'Beans':     ('фасоль',   ['фасоль']),
    'Lentils':   ('чечевица', ['чечевица']),
    'Vetch':     ('вики',     ['вика', 'виковые']),
    'Lupine':    ('люпин',    ['люпин']),
    'Chickpeas': ('нут',      ['нут ']),       # пробел, чтобы не ловить «нутритивный»
    'Sorgo':     ('сорго',    ['сорго']),
}

SERVICE_RE = re.compile(
    r'ФЕДЕРАЛЬНЫЙ ОКРУГ|РОССИЙСКАЯ ФЕДЕРАЦИЯ|г\.?\s*Москва|г\.?\s*Севастополь',
    re.IGNORECASE)

OUT_DIR = Path('../../data')

# ----------------------------- климат -----------------------------

CLIMATE_FILE = Path('../../data/climate_regions.csv')   # вывод скрипта загрузки Open-Meteo

CLIMATE_VARS = ['tmax', 'tmin', 'tmean', 'wind', 'precip']   # короткие имена

# соответствие названий Росстата и климатического файла;
# дополняйте по выводу «!! Регионы без климата»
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
    s = re.sub(r'\s*\(.*?\)', '', s)      # «(Адыгея)», «(кроме ХМАО и ЯНАО)» — убрать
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
            raise KeyError(f'В {CLIMATE_FILE} не найдено ни '
                           f'climate_{v}, ни {v} — проверьте заголовок файла')
    clim = clim.rename(columns=ren)

    canon = [f'climate_{v}' for v in CLIMATE_VARS]   # имена после канонизации

    clim['_key'] = apply_aliases(clim['region'].map(norm))

    dup = clim.duplicated(subset=['_key', 'year'], keep=False)
    if dup.any():
        print('!! дубликаты регион-год в климате (оставляю первое):')
        print(clim.loc[dup, ['region', 'year']].drop_duplicates())
        clim = clim.drop_duplicates(subset=['_key', 'year'], keep='first')

    clim_long = clim[['_key', 'year'] + canon + ['flags']]

    # широкий вид по всем годам, которые реально есть в файле
    years = sorted(clim['year'].unique(), reverse=True)
    wide = clim.pivot(index='_key', columns='year', values=canon)
    wide.columns = [f'{v} ({y})' for v, y in wide.columns]   # climate_tmax (2025)
    wide = wide.reset_index()
    print(f'Климат: {clim["region"].nunique()} регионов, годы {years}')
    return wide, clim_long


def attach_climate(crop_df, clim_wide):
    """Сшивает широкую таблицу культуры с климатом по имени региона."""
    if clim_wide is None:
        return crop_df
    key = apply_aliases(crop_df['subject'].map(norm))
    keymap = (pd.DataFrame({'_key': key, 'subject': crop_df['subject']})
              .drop_duplicates(subset='_key'))
    matched = keymap.merge(clim_wide, on='_key', how='left').drop(columns='_key')

    tmean_cols = [c for c in matched.columns if c.startswith('climate_tmean')]
    if not tmean_cols:                    # защита от пустого списка колонок
        raise RuntimeError('В широком климате нет колонок climate_tmean* — '
                           'проверьте load_climate')
    no_clim = matched[tmean_cols].isna().all(axis=1)
    if no_clim.any():
        print('!! Регионы без климата (добавьте в ALIASES или досдайте):')
        for name in matched.loc[no_clim, 'subject']:
            print('  ', name)

    return pd.concat([crop_df.reset_index(drop=True),
                      matched.drop(columns='subject')], axis=1)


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


def find_sheet(book, keywords):
    """Ищет лист культуры. Приоритет — листам валового сбора
    (в них в заголовке есть слово «валов»), как в исходном пайплайне."""
    fallback = None
    for name in book.sheet_names:
        head = pd.read_excel(book, sheet_name=name, header=None, nrows=8)
        text = ' '.join(head.astype(str).fillna('').values.ravel()).lower()
        if any(k in text for k in keywords):
            if 'валов' in text:
                return name
            if fallback is None:
                fallback = name
    return fallback

# ----------------------------- разбор листа -----------------------------

YEAR_RE = re.compile(r'^(20\d{2})(\.0+)?$')


def parse_sheet(book, sheet):
    """Разбирает лист в длинную таблицу subject | year | yield (валовой сбор).
    Находит строку с годами, определяет для каждого года колонку
    «Хозяйства всех категорий», пропускает колонки процентов."""
    raw = pd.read_excel(book, sheet_name=sheet, header=None)

    # строка с годами: максимум полных совпадений «2025»/«2024.0»
    best_row, best_hits = None, 0
    for i in range(min(15, len(raw))):
        hits = sum(bool(YEAR_RE.fullmatch(str(v).strip()))
                   for v in raw.iloc[i] if pd.notna(v))
        if hits > best_hits:
            best_row, best_hits = i, hits
    if best_row is None or best_hits < 2:
        print(f'   ! нет строки с годами ({best_hits} совпадений)')
        return pd.DataFrame(columns=['subject', 'year', 'yield'])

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
        if 'в %' in head:                     # колонки «2025 в % к 2024» и прочие %
            continue
        cat = str(cat_row.iat[j]).lower() if pd.notna(cat_row.iat[j]) else ''
        if current is not None and 'всех категор' in cat:
            picks[current] = j                # последний столбец блока этого года

    if not picks:                             # старые листы: годы сразу = данные
        picks = dict(year_map)
    print(f'   колонки по годам: {picks}')

    # данные начинаются после строки-оглавления колонок (буква A, 1, 2, ...)
    data_start = best_row + 1
    for i in range(best_row + 1, min(best_row + 5, len(raw))):
        if str(raw.iat[i, 0]).strip() == 'A':
            data_start = i + 1
            break

    records = []
    for i in range(data_start, len(raw)):
        subject = raw.iat[i, 0]
        if pd.isna(subject) or not str(subject).strip():
            continue
        for year, col in picks.items():
            val = raw.iat[i, col]
            if pd.notna(val):
                try:
                    records.append({'subject': str(subject).strip(),
                                    'year': year,
                                    'yield': float(str(val).strip().replace(',', '.'))})
                except ValueError:
                    pass                      # сноски и текст в ячейках
    print(f'   записей: {len(records)}')
    return pd.DataFrame(records, columns=['subject', 'year', 'yield'])

# ----------------------------- очистка -----------------------------

def remove_outliers(df, k=1.5):
    """IQR-фильтр по каждой годовой колонке отдельно.
    Пропуски не считаются выбросами, короткие/вырожденные колонки пропускаются."""
    cols = [str(y) for y in YEARS if str(y) in df.columns]
    if not cols:
        return df
    keep = pd.Series(True, index=df.index)
    for col in cols:
        v = pd.to_numeric(df[col], errors='coerce').dropna()
        if len(v) < 4:                 # мало данных — фильтрацию не применяем
            continue
        q1 = v.quantile(0.25, interpolation='midpoint')
        q3 = v.quantile(0.75, interpolation='midpoint')
        iqr = q3 - q1
        if iqr > 0:
            x = pd.to_numeric(df[col], errors='coerce')
            keep &= ~(((x < q1 - k * iqr) | (x > q3 + k * iqr)) & x.notna())
    return df[keep].reset_index(drop=True)


def build_crop(books, keywords, label):
    """Собирает культуру по всем файлам: каждый год — из своего бюллетеня.
    Возвращает и широкую таблицу (для Excel), и длинную (для кластеризации)."""
    records = []
    found = {}
    for year, book in books.items():
        sheet = find_sheet(book, keywords)
        found[year] = sheet
        if sheet is not None:
            part = parse_sheet(book, sheet)
            if not part.empty:
                records.append(part)
    print(f'[{label}] листы по годам: {found}')

    if not records:
        print(f'!! {label}: культура не найдена ни в одном файле')
        return None, None

    long = pd.concat(records, ignore_index=True)
    wide = long.pivot_table(index='subject', columns='year',
                            values='yield', aggfunc='first')
    wide.columns = [int(c) for c in wide.columns]
    wide = wide.reindex(columns=sorted(wide.columns, reverse=True))
    wide.columns = [str(c) for c in wide.columns]
    wide = wide.reset_index()

    # служебные строки (федерация, округа, Москва, Севастополь, «б…»)
    mask = wide['subject'].str.contains(SERVICE_RE, na=False) | \
           wide['subject'].str.contains(r'б\s*$', na=False)
    wide = wide[~mask].reset_index(drop=True)

    wide = remove_outliers(wide)          # сначала фильтр по реальным данным
    wide = wide.fillna(0)                 # пропуски — в нули после фильтра
    wide['label'] = label

    # длинный формат для кластеризации: не заполняем нулями — NaN честнее
    long_out = long[~long['subject'].str.contains(SERVICE_RE, na=False) &
                    ~long['subject'].str.contains(r'б\s*$', na=False)]
    long_out = long_out.rename(columns={'subject': 'region'})
    long_out.insert(1, 'crop', label)
    return wide, long_out

# ----------------------------- сборка -----------------------------

def inspect(books):
    """Диагностика: список листов каждого файла."""
    for year, book in books.items():
        print(year, f'({len(book.sheet_names)} листов):', book.sheet_names, '\n')


def build():
    OUT_DIR.mkdir(exist_ok=True)

    missing = [str(p) for p in INPUT_FILES.values() if not Path(p).exists()]
    if missing:
        print('Внимание: не найдены файлы:', ', '.join(missing))

    books = {}
    for year, path in INPUT_FILES.items():
        if Path(path).exists():
            books[year] = load_book(path)
    if not books:
        print('Нет ни одного файла бюллетеня — положите Val1_20XX рядом')
        return

    clim_wide, clim_long = load_climate()

    frames, long_frames = [], []
    for name, (label, keywords) in CROPS.items():
        wide, long_out = build_crop(books, keywords, label)
        if wide is None:
            continue
        wide = attach_climate(wide, clim_wide)
        wide.to_excel(OUT_DIR / f'SborVal{name}T.xlsx', index=True)
        frames.append(wide)
        if long_out is not None:
            long_frames.append(attach_climate_long(long_out, clim_long))
        print(f'OK: {name}: {len(wide)} субъектов, '
              f'колонки: {list(wide.columns)[:6]}...\n')

    if frames:
        pd.concat(frames, ignore_index=True).to_excel(
            OUT_DIR / 'AgriculturalT.xlsx', index=True)
        print('Собран AgriculturalT.xlsx')

    if long_frames:
        all_long = pd.concat(long_frames, ignore_index=True)
        all_long.to_csv(OUT_DIR / 'agri_long.csv', index=False,
                        encoding='utf-8-sig')
        n_ok = (all_long['flags'] == 'ок').sum() if 'flags' in all_long else 0
        print(f'Собран agri_long.csv: {len(all_long)} строк, '
              f'с флагом «ок»: {n_ok}')


def peek(path, sheet):
    print(pd.read_excel(path, sheet_name=sheet,
                        header=None, nrows=12).to_string(max_colwidth=20))


if __name__ == '__main__':
    # при первом запуске полезно сначала осмотреть листы:
    # inspect({y: load_book(p) for y, p in INPUT_FILES.items() if Path(p).exists()})
    build()
