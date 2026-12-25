"""Загрузка климатических данных по субъектам РФ за последние 5 лет.

Источник: Open-Meteo Archive API (реанализ ERA5) — бесплатно, без ключа,
история с 1940 года. Данные запрашиваются по координатам агрозоны региона,
агрегируются за вегетационный период (май-сентябрь) и сохраняются в CSV
в формате, совместимом с пайплайном merge_climate.py.
"""

import time
import pandas as pd
import requests

API = 'https://archive-api.open-meteo.com/v1/archive'
START_YEAR, END_YEAR = 2018, 2025          # последние 8 полных лет
OUT_FILE = 'data/climate_regions.csv'

from climate_loader import STATIONS

DAILY_VARS = ('temperature_2m_max,temperature_2m_min,temperature_2m_mean,'
              'precipitation_sum,wind_speed_10m_max,wind_speed_10m_mean')


def fetch_region(region, station, lat, lon, start_year, end_year):
    """Загружает ежедневные данные региона за все годы и агрегирует
    по вегетационному сезону (май-сентябрь) каждого года."""
    url = (f'{API}?latitude={lat}&longitude={lon}'
           f'&start_date={start_year}-05-01&end_date={end_year}-09-30'
           f'&daily={DAILY_VARS}&wind_speed_unit=ms&timezone=auto')
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    d = r.json()

    if 'daily' not in d:                       # API отверг переменную — пробуем без средней скорости ветра
        url = url.replace(',wind_speed_10m_mean', '')
        d = requests.get(url, timeout=60).json()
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
            'region': region,
            'station': station,
            'year': year,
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
    all_rows = []
    for i, (region, (station, lat, lon)) in enumerate(STATIONS.items(), 1):
        try:
            rows = fetch_region(region, station, lat, lon, START_YEAR, END_YEAR)
            all_rows.extend(rows)
            print(f'[{i}/{len(STATIONS)}] {region}: {len(rows)} лет')
        except Exception as exc:
            print(f'!! {region}: {exc}')
        time.sleep(0.6)                    # вежливая пауза для бесплатного API

    out = pd.DataFrame(all_rows)
    out.to_csv(OUT_FILE, index=False, encoding='utf-8-sig')
    print(f'\nСохранено: {OUT_FILE}, строк: {len(out)}')
    print(out[out['flags'] != 'ок'][['region', 'year', 'flags']])


if __name__ == '__main__':
    main()
