import pandas as pd

agri = pd.read_csv('data/agri_long.csv', encoding='utf-8-sig')
u = agri[agri['indicator'] == 'urozh']

print(u.groupby(['crop', 'year']).size().unstack(fill_value=0))
print(u[u['climate_tmean'].isna()][['region', 'crop', 'year', 'value']])
