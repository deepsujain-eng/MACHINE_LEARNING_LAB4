import numpy as np
import time
from sklearn.cluster import KMeans

def custom_kmeans(X, k=3, max_iters=100):
    np.random.seed(42)
    centroids = X[np.random.choice(X.shape[0], k, replace=False)]
    
    for _ in range(max_iters):
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        
        if np.all(centroids == new_centroids):
            break
        centroids = new_centroids
        
    return labels, centroids

def ai_kmeans(X, k=3):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    return labels, model.cluster_centers_

def compare_kmeans_performance(X, k=3):
    start_custom = time.time()
    custom_labels, _ = custom_kmeans(X, k)
    time_custom = time.time() - start_custom
    
    start_ai = time.time()
    ai_labels, _ = ai_kmeans(X, k)
    time_ai = time.time() - start_ai
    
    print("Custom K-Means Execution Time:", time_custom, "seconds")
    print("AI (Sklearn) Execution Time:", time_ai, "seconds")

def main():
    print("--- Running A3 K-Means Performance Comparison ---")
    dataset = np.random.rand(500, 4)
    compare_kmeans_performance(dataset, k=3)

if __name__ == '__main__':
    main()