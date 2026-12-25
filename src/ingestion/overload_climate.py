"""Дозагрузка климатических данных: повторы с паузой, возобновление с места остановки."""

import os
import time
import pandas as pd
import requests

API = 'https://archive-api.open-meteo.com/v1/archive'
OUT_FILE = 'data/climate_regions.csv'
START_YEAR, END_YEAR = 2018, 2025

DAILY_VARS = ('temperature_2m_max,temperature_2m_min,temperature_2m_mean,'
              'precipitation_sum,wind_speed_10m_max,wind_speed_10m_mean')

from climate_loader import STATIONS   # или вставьте словарь сюда


def fetch_region(region, station, lat, lon, retries=4):
    """Загружает регион с повторами: таймаут — пауза 10/20/40 с, 429 — 60 с."""
    url = (f'{API}?latitude={lat}&longitude={lon}'
           f'&start_date={START_YEAR}-05-01&end_date={END_YEAR}-09-30'
           f'&daily={DAILY_VARS}&wind_speed_unit=ms&timezone=auto')
    last_exc = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 429:
                print('   лимит запросов, пауза 60 с...')
                time.sleep(60)
                continue
            r.raise_for_status()
            d = r.json()
            if 'daily' not in d:  # отклик без daily -> без ветра
                url = url.replace(',wind_speed_10m_mean', '')
                d = requests.get(url, timeout=120).json()
            return aggregate(d, region, station)
        except requests.exceptions.Timeout as exc:
            last_exc = exc
            wait = 10 * 2 ** attempt
            print(f'   попытка {attempt + 1}/{retries} не удалась, жду {wait} с...')
            time.sleep(wait)
        except requests.exceptions.HTTPError as exc:
            last_exc = exc
            wait = 30 * (attempt + 1)
            print(f'   HTTP {r.status_code}, жду {wait} с...')
            time.sleep(wait)
    raise last_exc


def aggregate(d, region, station):
    """Считает средние за вегетацию по годам (та же логика, что в основном скрипте)."""
    if 'daily' not in d:                       # API отверг переменную — пробуем без средней скорости ветра
        url = url.replace(',wind_speed_10m_mean', '')
        d = requests.get(url, timeout=120).json()
        wind_mean = None
    else:
        wind_mean = d['daily'].get('wind_speed_10m_mean')

    df = pd.DataFrame({
        'date': pd.to_datetime(d['daily']['time']),
        'tmax': d['daily']['temperature_2m_max'],
        'tmin': d['daily']['temperature_2m_min'],
        'tmean': d['daily']['temperature_2m_mean'],
        'wind_max': d['daily']['wind_speed_10m_max'],
        'wind_mean': wind_mean,
        'precip': d['daily']['precipitation_sum'],
    }).dropna(subset=['tmean'])

    df['year'] = df['date'].dt.year
    season = df[df['date'].dt.month.isin([5, 6, 7, 8, 9])]

    rows = []
    for year, g in season.groupby('year'):
        flags = []
        n = len(g)
        if n < 120:
            flags.append('мало дней')
        if g['tmean'].mean() < 8 or g['tmean'].mean() > 25:
            flags.append('tmean вне диапазона')
        if g['precip'].sum() <= 1:
            flags.append('нет осадков')
        rows.append({
            'region': region, 'station': station, 'year': year,
            'climate_tmax': round(g['tmax'].mean(), 2),
            'climate_tmin': round(g['tmin'].mean(), 2),
            'climate_tmean': round(g['tmean'].mean(), 2),
            'climate_wind': round((g['wind_mean'] if g['wind_mean'].notna().any()
                                   else g['wind_max']).mean(), 2),
            'climate_precip': round(g['precip'].sum() / max(n, 1), 2),
            'climate_precip_sum': round(g['precip'].sum(), 2),
            'n_days': n,
            'flags': 'ок' if not flags else '; '.join(flags),
        })
    return rows


def main():
    # что уже есть в файле
    if os.path.exists(OUT_FILE):
        have = pd.read_csv(OUT_FILE, encoding='utf-8-sig')
        done = set(zip(have['region'], have['year']))
        print(f'В файле уже есть {len(have)} строк по '
              f'{have["region"].nunique()} регионам — догружаю недостающее')
    else:
        have, done = pd.DataFrame(), set()

    rows_new = []
    for i, (region, (station, lat, lon)) in enumerate(STATIONS.items(), 1):
        missing = [y for y in range(START_YEAR, END_YEAR + 1)
                   if (region, y) not in done]
        if not missing:
            continue
        try:
            rows = fetch_region(region, station, lat, lon)
            rows = [r for r in rows if r['year'] in missing]  # не дублируем
            rows_new.extend(rows)
            print(f'[{i}] {region}: +{len(rows)} лет')
        except Exception as exc:
            print(f'!! {region}: {exc}')
        time.sleep(1.5)                     # щедрее пауза — меньше 429

    result = pd.concat([have] +
                       [pd.DataFrame(rows_new)] if rows_new else [have],
                       ignore_index=True)
    result.to_csv(OUT_FILE, index=False, encoding='utf-8-sig')
    print(f'\nИтого в файле: {len(result)} строк')

    # проверка полноты
    counts = result.groupby('region')['year'].nunique()
    incomplete = counts[counts < END_YEAR - START_YEAR + 1]
    if not incomplete.empty:
        print('Регионы не со всеми годами:')
        print(incomplete)


if __name__ == '__main__':
    main()
