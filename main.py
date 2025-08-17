from src.preprocess import load_and_preprocess_data
from src.train import train_kmeans
from src.evaluate import evaluate_model
from src.visualize import plot_clusters, elbow_method
from src.utils import reduce_to_2d

if __name__ == "__main__":
    # Load Data
    X, feature_names = load_and_preprocess_data()

    # Optional PCA for visualization
    X_reduced = reduce_to_2d(X)

    # Find optimal k (Elbow Method)
    elbow_method(X, k_range=range(1,11))

    # Train KMeans with chosen k
    k = 5
    model = train_kmeans(X, n_clusters=k)

    # Evaluate
    evaluate_model(model, X)

    # Visualize clusters
    plot_clusters(X, model, feature_names)
