import os
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("images", exist_ok=True)

df = pd.read_csv("datasets/listings-preprocessed-updated.csv", low_memory=False)
PCA_FEATURES = ["PC1", "PC2", "PC3"]
X = df[PCA_FEATURES].copy()

K = 3
kmeans = KMeans(n_clusters=K, random_state=42)
df['kmeans_cluster'] = kmeans.fit_predict(X)
kmeans_sizes = df['kmeans_cluster'].value_counts().to_dict()
kmeans_centroids = kmeans.cluster_centers_

plt.figure(figsize=(10, 7))
sns.scatterplot(data=df, x='PC1', y='PC2', hue='kmeans_cluster', palette='viridis')
plt.scatter(kmeans_centroids[:, 0], kmeans_centroids[:, 1], s=300, c='red', marker='X')
plt.title("K-Means Clustering (PC1 vs PC2)")
plt.savefig("images/kmeans_clusters.png")
plt.close()

X_sample = X.sample(50, random_state=42)
linkage_single = linkage(X_sample, method='single')
linkage_complete = linkage(X_sample, method='complete')

plt.figure(figsize=(12, 6))
dendrogram(linkage_single)
plt.title("Hierarchical Clustering Dendrogram (Single Linkage)")
plt.savefig("images/dendrogram_single.png")
plt.close()

plt.figure(figsize=(12, 6))
dendrogram(linkage_complete)
plt.title("Hierarchical Clustering Dendrogram (Complete Linkage)")
plt.savefig("images/dendrogram_complete.png")
plt.close()

dbscan = DBSCAN(eps=0.5, min_samples=10)
df["dbscan_cluster"] = dbscan.fit_predict(X)
dbscan_sizes = df['dbscan_cluster'].value_counts().to_dict()

plt.figure(figsize=(10, 7))
sns.scatterplot(data=df, x='PC1', y='PC2', hue='dbscan_cluster', palette='tab10')
plt.title("DBSCAN Clustering (PC1 vs PC2)")
plt.savefig("images/dbscan_clusters.png")
plt.close()

with open("findings.txt", "w", encoding="utf-8") as f:
    f.write("PARTITIONING (K-MEANS)\n")
    f.write(f"Cluster Sizes: {kmeans_sizes}\n")
    f.write(f"Cluster Centroids (PC1, PC2, PC3):\n{kmeans_centroids}\n\n")
    
    f.write("HIERARCHICAL CLUSTERING\n")
    f.write("Single and Complete linkage applied to a sample of 50 instances for visualization.\n\n")
    
    f.write("DENSITY-BASED CLUSTERING (DBSCAN)\n")
    f.write(f"Cluster Sizes (Note: -1 is noise): {dbscan_sizes}\n\n")
    
    f.write("DISCUSSIONS\n")
    f.write("1. K-Means produced 3 distinct partitions. The centroids represent the average profile of listings in each group based on primary variances like price and capacity.\n")
    f.write("2. Single linkage in hierarchical clustering tends to produce 'chaining' effects, while complete linkage creates more compact, spherical clusters.\n")
    f.write("3. DBSCAN identified dense regions and flagged outliers as noise (-1). The large count in cluster 0 suggests a high concentration of similar standard listings, while noise points represent unique or extreme property profiles.\n")

df.to_csv('datasets/listings-with-clusters.csv', index=False)