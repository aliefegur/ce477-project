import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Determine the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Construct absolute paths relative to the script directory
DATASET_PATH = os.path.join(SCRIPT_DIR, '..', 'datasets', 'listings.csv')
OUTPUT_PATH = os.path.join(SCRIPT_DIR, '..', 'datasets', 'listings-preprocessed-updated.csv')

try:
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    print("Dataset loaded successfully.")
    print(f"Initial shape: {df.shape}")
except FileNotFoundError:
    print(f"Error: '{DATASET_PATH}' not found. Please adjust the file path.")
    df = pd.DataFrame()

SELECTED_ATTRIBS = [
    'price', 'latitude', 'longitude', 'accommodates', 'bathrooms', 'bedrooms', 'beds',
    'minimum_nights', 'availability_365', 'number_of_reviews', 'review_scores_rating', 'host_response_rate'
]

def _to_numeric(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(
                df[c].astype(str).str.replace(r'[,%$]', '', regex=True),
                errors='coerce'
            )
    return df

df = _to_numeric(df, SELECTED_ATTRIBS)

if 'host_response_rate' in df.columns:
    if df['host_response_rate'].dropna().max() <= 1.01:
        df['host_response_rate'] = df['host_response_rate'] * 100

print("\nData cleaned (symbols removed, types fixed).")

def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Fill 'bathrooms' based on 'bedrooms' median
    if 'bedrooms' in df.columns and 'bathrooms' in df.columns:
        median_bathrooms = df.groupby('bedrooms')['bathrooms'].transform('median')
        df['bathrooms'] = df['bathrooms'].fillna(median_bathrooms)

    # Fill 'bedrooms' based on 'accommodates' median
    if 'accommodates' in df.columns and 'bedrooms' in df.columns:
        median_bedrooms = df.groupby('accommodates')['bedrooms'].transform('median')
        df['bedrooms'] = df['bedrooms'].fillna(median_bedrooms)

    # Fill 'beds' based on 'accommodates' median
    if 'accommodates' in df.columns and 'beds' in df.columns:
        median_beds = df.groupby('accommodates')['beds'].transform('median')
        df['beds'] = df['beds'].fillna(median_beds)

    # For other columns, fill with the simple overall median
    for col in ['price', 'review_scores_rating', 'host_response_rate']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Fill remaining defaults
    fill_defaults = {}
    if 'bathrooms' in df.columns: fill_defaults['bathrooms'] = df['bathrooms'].median()
    if 'bedrooms' in df.columns: fill_defaults['bedrooms'] = df['bedrooms'].median()
    if 'beds' in df.columns: fill_defaults['beds'] = df['beds'].median()

    df = df.fillna(fill_defaults)
    return df

df = impute_missing_values(df)
print("Missing values imputed.")

def discretize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    bins_map = {
        'price': {
            'bins': [0, 50, 100, 200, 500, 1000, 5000, np.inf],
            'labels': ['0-50', '51-100', '101-200', '201-500', '501-1000', '1001-5000', '5000+']
        },
        'accommodates': {
            'bins': [0, 1, 2, 3, 4, 6, 8, np.inf],
            'labels': ['1', '2', '3', '4', '5-6', '7-8', '9+']
        },
        'bedrooms': {
            'bins': [0, 1, 2, 3, 4, 5, 10, np.inf],
            'labels': ['0', '1', '2', '3', '4', '5-10', '10+']
        },
        'beds': {
            'bins': [0, 1, 2, 3, 4, 5, 10, np.inf],
            'labels': ['0', '1', '2', '3', '4', '5-10', '10+']
        },
        'bathrooms': {
            'bins': [0, 1, 2, 3, 4, 5, 10, np.inf],
            'labels': ['0-1', '2', '3', '4', '5', '6-10', '10+']
        },
        'minimum_nights': {
            'bins': [0, 1, 3, 7, 14, 30, 90, 365, np.inf],
            'labels': ['0-1', '2-3', '4-7', '8-14', '15-30', '31-90', '91-365', '365+']
        },
        'availability_365': {
            'bins': [0, 30, 180, 365],
            'labels': ['0-30', '31-180', '181-365']
        },
        'number_of_reviews': {
            'bins': [0, 1, 5, 10, 50, 200, 1000, np.inf],
            'labels': ['0', '1-5', '6-10', '11-50', '51-200', '201-1000', '1000+']
        },
        'review_scores_rating': {
            'bins': [0, 2, 3, 4, 4.5, 5],
            'labels': ['<2', '2-3', '3-4', '4-4.5', '4.5-5']
        },
        'host_response_rate': {
            'bins': [0, 50, 80, 95, 100],
            'labels': ['0-50', '51-80', '81-95', '96-100']
        }
    }

    for col, spec in bins_map.items():
        if col in df.columns:
            try:
                df[f'{col}_bin'] = pd.cut(df[col], bins=spec['bins'], labels=spec['labels'], include_lowest=True)
            except Exception:
                try:
                    df[f'{col}_bin'] = pd.qcut(df[col].rank(method='first'), q=len(spec['labels']),
                                               labels=spec['labels'])
                except Exception:
                    pass
    return df

df = discretize(df)
print("Discretization complete.")

numeric_cols = [c for c in SELECTED_ATTRIBS if c in df.columns]

# Standardization (Z-score)
for col in numeric_cols:
    mean_val = df[col].mean()
    std_val = df[col].std()
    if std_val != 0:
        df[f"{col}_std"] = (df[col] - mean_val) / std_val

# Normalization (Min-Max)
for col in numeric_cols:
    min_val = df[col].min()
    max_val = df[col].max()
    if (max_val - min_val) != 0:
        df[f"{col}_norm"] = (df[col] - min_val) / (max_val - min_val)

print("Standardization and Normalization complete.")

if 'price_bin' in df.columns:
    df = pd.get_dummies(df, columns=['price_bin'], prefix='price', prefix_sep='_', drop_first=False)
    print("One-Hot Encoding applied (price_bin).")

numeric_cols_pca = [
    'host_response_rate', 'accommodates', 'bathrooms', 'bedrooms',
    'beds', 'price', 'minimum_nights', 'availability_365',
    'number_of_reviews', 'review_scores_rating'
]

available_cols = [col for col in numeric_cols_pca if col in df.columns]

if available_cols:
    df_pca_input = df[available_cols].copy()

    for col in available_cols:
        df_pca_input[col] = df_pca_input[col].fillna(df_pca_input[col].median())

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_pca_input)

    pca_2d = PCA(n_components=2)
    principal_components_2d = pca_2d.fit_transform(scaled_data)
    df['PC1'] = principal_components_2d[:, 0]
    df['PC2'] = principal_components_2d[:, 1]

    pca_3d = PCA(n_components=3)
    principal_components_3d = pca_3d.fit_transform(scaled_data)
    df['PC3'] = principal_components_3d[:, 2]

    print("PCA (2D and 3D) components calculated and added to dataframe.")

output_file = OUTPUT_PATH
try:
    df.to_csv(output_file, index=False)
    print(f"\nSUCCESS: Processed data saved to '{output_file}'")
    print(f"Final shape: {df.shape}")
except Exception as e:
    print(f"Error saving file: {e}")