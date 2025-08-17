import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data():
    try:
        df = pd.read_csv("data/mall_customers.csv")
    except:
        # Create dummy dataset if CSV missing
        import numpy as np
        df = pd.DataFrame({
            "Annual Income (k$)": np.random.randint(15, 135, 200),
            "Spending Score (1-100)": np.random.randint(1, 100, 200)
        })

    print("Dataset columns:", df.columns.tolist())

    # Select features (common for Mall Customers dataset)
    if "Annual Income (k$)" in df.columns and "Spending Score (1-100)" in df.columns:
        X = df[["Annual Income (k$)", "Spending Score (1-100)"]]
    else:
        X = df.select_dtypes(include=['number'])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, X.columns
