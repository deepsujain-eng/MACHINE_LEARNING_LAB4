import pandas as pd
import numpy as np

def impute_missing_data(df, strategy='median'):
    df_clean = df.copy()
    if strategy == 'median':
        return df_clean.fillna(df_clean.median(numeric_only=True))
    else:
        return df_clean.fillna(df_clean.mean(numeric_only=True))

def encode_categorical(df, one_hot_cols=None, ordinal_mapping=None):
    df_encoded = df.copy()
    if ordinal_mapping:
        for col, mapping in ordinal_mapping.items():
            df_encoded[col] = df_encoded[col].map(mapping)
    if one_hot_cols:
        df_encoded = pd.get_dummies(df_encoded, columns=one_hot_cols, drop_first=True)
    return df_encoded

def scale_features(df, cols, method='zscore'):
    df_scaled = df.copy()
    for col in cols:
        if method == 'zscore':
            df_scaled[col] = (df_scaled[col] - df_scaled[col].mean()) / df_scaled[col].std()
        elif method == 'minmax':
            min_val = df_scaled[col].min()
            max_val = df_scaled[col].max()
            df_scaled[col] = (df_scaled[col] - min_val) / (max_val - min_val)
    return df_scaled

def calculate_cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_v1 = np.linalg.norm(vec1)
    norm_v2 = np.linalg.norm(vec2)
    return dot_product / (norm_v1 * norm_v2)

def main():
    print("--- Running A1 Preprocessing & Similarity ---")
    df = pd.DataFrame({'Age': [20, np.nan, 40, 30], 'Score': [100, 200, np.nan, 400]})
    df_clean = impute_missing_data(df)
    print("Imputed Data:\n", df_clean)
    
    df_scaled = scale_features(df_clean, ['Age', 'Score'])
    print("\nScaled Data:\n", df_scaled)
    
    sim = calculate_cosine_similarity(np.array([1, 2]), np.array([1, 2]))
    print("\nCosine Similarity:", sim)

if __name__ == '__main__':
    main()