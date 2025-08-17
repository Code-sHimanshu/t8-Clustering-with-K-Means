from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import os

def reduce_to_2d(X, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    pca = PCA(n_components=2)
    X_reduced = pca.fit_transform(X)

    plt.figure(figsize=(6,5))
    plt.scatter(X_reduced[:,0], X_reduced[:,1], alpha=0.7)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA (2D Projection)")
    plt.savefig(f"{save_dir}/pca_projection.png")
    plt.close()

    return X_reduced
