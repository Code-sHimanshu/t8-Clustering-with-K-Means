from sklearn.metrics import silhouette_score

def evaluate_model(model, X):
    inertia = model.inertia_
    silhouette = silhouette_score(X, model.labels_)
    print(f"Inertia: {inertia:.2f}")
    print(f"Silhouette Score: {silhouette:.4f}")
    return inertia, silhouette
