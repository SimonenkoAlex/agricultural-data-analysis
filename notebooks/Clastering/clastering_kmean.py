"""Кластеризация данных по урожайности и климату из agri_long.csv.
Иерархический метод (average linkage) и KMeans, разведочный анализ,
метод локтя для выбора числа кластеров. Строки без флага «ок» отфильтрованы."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix

from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn import preprocessing
from sklearn.cluster import KMeans

# ----------------------------- параметры -----------------------------
FILE = 'data/agri_long.csv'
QUANT_COLS = ['yield', 'climate_tmean', 'climate_wind', 'climate_precip']
META_COLS = ['region', 'crop', 'year']


# ----------------------------- загрузка и подготовка -----------------------------

def load_data(path=FILE):
    """Загружает CSV (с BOM, который пишет Excel) и показывает обзор."""
    data = pd.read_csv(path, encoding='utf-8-sig')

    # только строки без замечаний качества
    n_before = len(data)
    data = data[data['flags'] == 'ок'].reset_index(drop=True)
    print(f'Фильтр по флагам: {n_before} -> {len(data)} строк')

    print(data.sample(5))
    print(data.info())
    print(data[QUANT_COLS].describe())
    return data


def apply_filter(data, filt=None):
    """Оставляет только строки с заданными значениями:
    filt = {'crop': 'горох'} или {'crop': 'горох', 'year': 2021}."""
    if not filt:
        return data
    mask = pd.Series(True, index=data.index)
    for key, value in filt.items():
        mask &= data[key] == value
    return data[mask].reset_index(drop=True)


def drop_empty(data):
    """Убирает строки без урожайности (0 = «нет данных» после сборки),
    иначе они слипнутся в фиктивный кластер нулевых строк."""
    data = data[data['yield'] > 0].reset_index(drop=True)
    print('Строк для кластеризации:', len(data))
    return data


def explore(data, cols=QUANT_COLS):
    """Матрица рассеяния с гистограммами и парные корреляции."""
    scatter_matrix(data[cols], alpha=0.05, figsize=(10, 10))
    plt.show()
    print(data[cols].corr())


# ----------------------------- кластеризация -----------------------------

def normalize(data, cols=QUANT_COLS):
    """Масштабирует признаки в [0, 1]."""
    return preprocessing.MinMaxScaler().fit_transform(data[cols].values)


def elbow(data_linkage, last_n=10, show_plot=True):
    """Метод локтя для иерархической кластеризации.
    Возвращает рекомендованное число кластеров."""
    last = data_linkage[-last_n:, 2]
    last_rev = last[::-1]
    idxs = np.arange(1, len(last) + 1)

    acceleration = np.diff(last, 2)
    acceleration_rev = acceleration[::-1]

    if show_plot:
        plt.figure()
        plt.plot(idxs, last_rev, label='расстояния слияния')
        plt.plot(idxs[:-2] + 1, acceleration_rev, label='ускорение')
        plt.legend()
        plt.show()

    k = acceleration_rev.argmax() + 2
    print('Рекомендованное количество кластеров:', k)
    return k


def hierarchical(data_norm, n_clusters):
    """Иерархическая кластеризация (average linkage, евклидово расстояние)."""
    data_dist = pdist(data_norm, 'euclidean')
    data_linkage = linkage(data_dist, method='average')
    clusters = fcluster(data_linkage, n_clusters, criterion='maxclust')
    return clusters


def kmeans(data_norm, n_clusters):
    """KMeans с фиксацией случайности — результат воспроизводим."""
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42).fit(data_norm)
    return km.labels_ + 1, km


def plot_2d(data_norm, labels, x=0, y=3, centroids=None, title=''):
    """Диаграмма рассеяния в осях двух признаков; centroids — центры KMeans."""
    plt.figure(figsize=(10, 8))
    plt.scatter(data_norm[:, x], data_norm[:, y], c=labels, cmap='flag')
    if centroids is not None:
        plt.scatter(centroids[:, x], centroids[:, y],
                    marker='*', s=300, c='r', label='центроид')
        plt.legend()
    plt.xlabel(QUANT_COLS[x])
    plt.ylabel(QUANT_COLS[y])
    plt.title(title)
    plt.show()


def profile(data, label_col, cols=QUANT_COLS):
    """Средние по кластерам и размер каждого кластера."""
    res = data.groupby(label_col)[cols].mean()
    res['Количество'] = data.groupby(label_col).size().values
    print(res)
    return res


def show_cluster(data, label_col, cluster_id, cols=QUANT_COLS):
    """Содержимое одного кластера с метаданными."""
    subset = data[data[label_col] == cluster_id]
    print(subset[META_COLS + cols])
    return subset


# ----------------------------- главный блок -----------------------------

def main():
    data = load_data()
    data = apply_filter(data, {'crop': 'нут'})          # например: {'crop': 'горох'}
    data = drop_empty(data)
    explore(data)

    data_norm = normalize(data)

    # иерархическая кластеризация
    data_linkage = linkage(pdist(data_norm, 'euclidean'), method='average')
    n_clust = elbow(data_linkage)

    # !!!!!!!!! укажите число кластеров вручную, если локоть сомнителен !!!!!!!!!
    # n_clust = 3

    data['I'] = hierarchical(data_norm, n_clust)
    profile(data, 'I')
    show_cluster(data, 'I', cluster_id=1)
    plot_2d(data_norm, data['I'], x=0, y=3, title='иерархическая кластеризация')
    data.to_excel('result_cluster1.xlsx', index=False)

    # KMeans
    labels_km, km = kmeans(data_norm, n_clust)
    data['KMeans'] = labels_km
    profile(data, 'KMeans')
    show_cluster(data, 'KMeans', cluster_id=3)
    plot_2d(data_norm, data['KMeans'], x=0, y=3,
            centroids=km.cluster_centers_, title='KMeans')
    data.to_excel('result_cluster2.xlsx', index=False)


if __name__ == '__main__':
    main()
