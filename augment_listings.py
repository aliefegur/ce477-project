import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import List, Dict

# Paths
BASE = os.path.dirname(__file__)
PROCESSED_CSV = os.path.join(BASE, "datasets", "listings_processed.csv")
AUGMENTED_CSV = os.path.join(BASE, "datasets", "listings_augmented.csv")

# Selected numeric attributes for augmentation
NUMERIC_COLS = [
    'price', 'latitude', 'longitude', 'accommodates', 'bathrooms', 
    'bedrooms', 'beds', 'minimum_nights', 'availability_365',
    'number_of_reviews', 'review_scores_rating', 'host_response_rate'
]

def create_feature_combinations(df: pd.DataFrame) -> pd.DataFrame:
    """Create new meaningful features from combinations of existing ones."""
    df = df.copy()
    
    # Price per person
    if all(col in df.columns for col in ['price', 'accommodates']):
        df['price_per_person'] = df['price'] / df.accommodates.clip(lower=1)
    
    # Price per bedroom
    if all(col in df.columns for col in ['price', 'bedrooms']):
        df['price_per_bedroom'] = df['price'] / df.bedrooms.clip(lower=1)
    
    # Occupancy ratio (beds per bedroom)
    if all(col in df.columns for col in ['beds', 'bedrooms']):
        df['occupancy_ratio'] = df['beds'] / df.bedrooms.clip(lower=1)
    
    # Review frequency (reviews per month of availability)
    if all(col in df.columns for col in ['number_of_reviews', 'availability_365']):
        df['review_frequency'] = (df['number_of_reviews'] * 12) / df.availability_365.clip(lower=30)
    
    return df

def generate_synthetic_listings(df: pd.DataFrame, n_synthetic: int = 1000) -> pd.DataFrame:
    """Generate synthetic listings by combining similar properties."""
    synthetic_listings = []
    
    # Get numeric columns that exist in the dataset
    valid_cols = [col for col in NUMERIC_COLS if col in df.columns]
    
    # Standardize numeric features for similarity calculation
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(
        scaler.fit_transform(df[valid_cols]),
        columns=valid_cols
    )
    
    for _ in range(n_synthetic):
        # Randomly select a base listing
        base_idx = np.random.randint(0, len(df))
        base_listing = df.iloc[base_idx]
        
        # Find similar listings (using scaled Euclidean distance)
        distances = np.linalg.norm(
            df_scaled - df_scaled.iloc[base_idx],
            axis=1
        )
        similar_indices = distances.argsort()[1:4]  # Get 3 most similar
        similar_listings = df.iloc[similar_indices]
        
        # Create synthetic listing by combining features
        synthetic = base_listing.copy()
        
        # Combine numeric features with small random variations
        for col in valid_cols:
            if col in ['latitude', 'longitude']:  # Keep location close to original
                variation = np.random.normal(0, 0.001)  # Small geographic variation
                synthetic[col] = base_listing[col] + variation
            else:
                # Take weighted average of similar listings with noise
                weights = np.random.dirichlet(np.ones(3))  # Random weights
                combined_value = np.average(
                    similar_listings[col],
                    weights=weights
                )
                # Add small noise (±5%)
                noise = np.random.uniform(-0.05, 0.05) * combined_value
                synthetic[col] = combined_value + noise
        
        synthetic_listings.append(synthetic)
    
    return pd.DataFrame(synthetic_listings)

def add_noise_to_continuous(df: pd.DataFrame, noise_factor: float = 0.05) -> pd.DataFrame:
    """Add random noise to continuous variables within reasonable bounds."""
    df_noisy = df.copy()
    
    for col in NUMERIC_COLS:
        if col not in df.columns:
            continue
            
        # Skip categorical-like numeric columns
        if col in ['minimum_nights', 'number_of_reviews']:
            continue
            
        # Add proportional noise
        noise = np.random.normal(0, noise_factor, size=len(df)) * df[col]
        df_noisy[col] = df[col] + noise
        
        # Ensure values remain within reasonable bounds
        if col in ['price', 'bathrooms', 'bedrooms', 'beds', 'accommodates']:
            df_noisy[col] = df_noisy[col].clip(lower=0)
        elif col == 'review_scores_rating':
            df_noisy[col] = df_noisy[col].clip(lower=0, upper=5)
        elif col == 'host_response_rate':
            df_noisy[col] = df_noisy[col].clip(lower=0, upper=100)
        elif col == 'availability_365':
            df_noisy[col] = df_noisy[col].clip(lower=0, upper=365)
            
    return df_noisy

def main():
    if not os.path.exists(PROCESSED_CSV):
        print(f"Processed dataset not found at {PROCESSED_CSV}")
        print("Please run preprocess_listings.py first")
        sys.exit(1)
    
    print(f"Loading processed dataset from {PROCESSED_CSV}")
    df = pd.read_csv(PROCESSED_CSV)
    print(f"Initial shape: {df.shape}")
    
    # 1. Create new feature combinations
    print("\nCreating new feature combinations...")
    df = create_feature_combinations(df)
    
    # 2. Generate synthetic listings
    print("Generating synthetic listings...")
    n_synthetic = int(len(df) * 0.1)  # Add 10% more listings
    synthetic_df = generate_synthetic_listings(df, n_synthetic)
    
    # 3. Add noise to continuous variables in both original and synthetic data
    print("Adding controlled noise to continuous variables...")
    df_noisy = add_noise_to_continuous(df)
    synthetic_noisy = add_noise_to_continuous(synthetic_df)
    
    # Combine original and augmented data
    final_df = pd.concat([
        df_noisy,
        synthetic_noisy
    ], ignore_index=True)
    
    # Save augmented dataset
    final_df.to_csv(AUGMENTED_CSV, index=False)
    print(f"\nSaved augmented dataset to {AUGMENTED_CSV}")
    print(f"Final shape: {final_df.shape}")
    
    # Print summary of new features
    new_features = [col for col in final_df.columns if col not in df.columns]
    if new_features:
        print("\nNew features created:")
        for feat in new_features:
            print(f"- {feat}")
            
    print(f"\nAugmentation added {len(final_df) - len(df)} new records")

if __name__ == "__main__":
    main()