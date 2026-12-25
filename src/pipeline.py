import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score


def run_pipeline():

    print("Loading Customer Dataset...")

    # Load dataset
    data = pd.read_csv("data/Mall_Customers.csv")

    # Select features
    X = data[["Annual Income (k$)", "Spending Score (1-100)"]]

    # Scale data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow Method
    wcss = []

    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    # Save Elbow Graph
    plt.plot(range(1, 11), wcss, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("WCSS")
    plt.savefig("outputs/plots/elbow_method.png")
    plt.close()

    # Create K-Means Model
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=5, random_state=42, n_init=10))
    ])

    model.fit(X)

    # Predict customer clusters
    data["Cluster"] = model.predict(X)

    # Calculate Silhouette Score
    score = silhouette_score(
        model.named_steps["scaler"].transform(X),
        data["Cluster"]
    )

    print("\nSilhouette Score:", round(score, 4))

    # Save customer segments
    data.to_csv(
        "outputs/reports/customer_segments.csv",
        index=False
    )

    # Save trained model
    joblib.dump(model, "outputs/models/customer_model.joblib")

    # Customer Segmentation Graph
    plt.scatter(
        X["Annual Income (k$)"],
        X["Spending Score (1-100)"],
        c=data["Cluster"]
    )

    plt.title("Customer Segmentation")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score")
    plt.savefig("outputs/plots/customer_segments.png")
    plt.close()

    # Customer Group Analysis
    print("\nCustomer Group Analysis:")

    analysis = data.groupby("Cluster")[
        ["Annual Income (k$)", "Spending Score (1-100)"]
    ].mean().round(2)

    print(analysis)

    print("\nCustomer Segmentation Completed!")

    print("\nNumber of Customers in Each Cluster:")
    print(data["Cluster"].value_counts().sort_index())


if __name__ == "__main__":
    run_pipeline()