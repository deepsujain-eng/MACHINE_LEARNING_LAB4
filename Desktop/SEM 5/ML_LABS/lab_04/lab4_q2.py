import unittest
import pandas as pd
import numpy as np

def impute_missing_data(df):
    return df.fillna(df.median(numeric_only=True))

def scale_features(df, cols):
    df_scaled = df.copy()
    for col in cols:
        df_scaled[col] = (df_scaled[col] - df_scaled[col].mean()) / df_scaled[col].std()
    return df_scaled

def calculate_cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def custom_kmeans(X, k=2):
    np.random.seed(42)
    centroids = X[np.random.choice(X.shape[0], k, replace=False)]
    for _ in range(50):
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
    return labels, centroids

class TestLabFunctions(unittest.TestCase):

    def setUp(self):
        self.test_df = pd.DataFrame({'Age': [20, np.nan, 40, 30]})
        self.X_data = np.array([[1, 2], [1, 4], [10, 2], [10, 4]])

    def test_impute_missing_data(self):
        cleaned_df = impute_missing_data(self.test_df)
        self.assertEqual(cleaned_df['Age'].isnull().sum(), 0)

    def test_scale_features(self):
        scaled_df = scale_features(self.test_df.fillna(0), ['Age'])
        self.assertAlmostEqual(scaled_df['Age'].mean(), 0.0, places=4)

    def test_cosine_similarity(self):
        v1 = np.array([1, 0])
        v2 = np.array([1, 0])
        self.assertAlmostEqual(calculate_cosine_similarity(v1, v2), 1.0)

    def test_custom_kmeans(self):
        labels, centroids = custom_kmeans(self.X_data, k=2)
        self.assertEqual(len(labels), len(self.X_data))
        self.assertEqual(len(centroids), 2)

def main():
    print("--- Running A2 Unit Tests ---")
    unittest.main(argv=[''], exit=False)

if __name__ == '__main__':
    main()