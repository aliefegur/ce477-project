import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN

from scipy.cluster.hierarchy import linkage, dendrogram

import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("datasets/listings-preprocessed-updated.csv", low_memory=False)

# Feature set for clustering
PCA_FEATURES = ["PC1", "PC2", "PC3"]

X = df[PCA_FEATURES].copy()

# K-Means Clustering
K = 3
kmeans = KMeans(n_clusters=K, random_state=42)
df['kmeans_cluster'] = kmeans.fit_predict(X)

dbscan = DBSCAN(eps=0.5, min_samples=10)
df["dbscan_cluster"] = dbscan.fit_predict(X)

OUTPUT_PATH = os.path.join('datasets', 'listings-with-clusters.csv')
df.to_csv(OUTPUT_PATH, index=False)
