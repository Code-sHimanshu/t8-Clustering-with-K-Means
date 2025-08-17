import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
from sklearn.cluster import KMeans

def plot_clusters(X, model, feature_names, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    labels = model.labels_
    centers = model.cluster_centers_

    plt.figure(figsize=(8,6))
    sns.scatterplot(x=X[:,0], y=X[:,1], hue=labels, palette="Set2", s=60)
    plt.scatter(centers[:,0], centers[:,1], c="red", s=200, marker="X", label="Centroids")
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.title("K-Means Clustering")
    plt.legend()
    plt.savefig(f"{save_dir}/kmeans_clusters.png")
    plt.close()

def elbow_method(X, k_range=range(1,11), save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    inertias = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        inertias.append(kmeans.inertia_)

    plt.figure(figsize=(8,6))
    plt.plot(list(k_range), inertias, marker="o")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method for Optimal k")
    plt.savefig(f"{save_dir}/elbow_method.png")
    plt.close()
    return inertias
