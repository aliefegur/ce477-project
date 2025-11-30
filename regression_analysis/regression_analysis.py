import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.impute import SimpleImputer

# 1. Setup Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, '..', 'datasets', 'listings-preprocessed-updated.csv')
OUTPUT_DIR = SCRIPT_DIR

print(f"Loading dataset from: {DATASET_PATH}...")
try:
    df = pd.read_csv(DATASET_PATH, low_memory=False)
except FileNotFoundError:
    print(f"Error: Dataset not found at {DATASET_PATH}")
    exit(1)

# 2. Data Preparation
print("Preparing data for regression...")

# Target Attribute Selection: 'price'
# The user requested to select a numeric attribute. Price is the most valuable target for prediction in this context.
target_col = 'price'

# Ensure target is numeric
if df[target_col].dtype == 'object':
    df[target_col] = df[target_col].replace({r'\$': '', ',': ''}, regex=True).astype(float)

# Drop rows with missing target
df = df.dropna(subset=[target_col])

# Feature Selection
# We select numeric features that are likely to influence price.
# We avoid using 'price_bin' or other derived target-related columns if they exist.
feature_cols = [
    'latitude', 'longitude', 'accommodates', 'bathrooms',
    'bedrooms', 'beds', 'minimum_nights', 'availability_365',
    'number_of_reviews', 'review_scores_rating'
]

# Filter features that actually exist in the dataframe
selected_features = [col for col in feature_cols if col in df.columns]
print(f"Selected Features: {selected_features}")

X = df[selected_features]
y = df[target_col]

# Outlier Removal: Filter out extreme prices (e.g., top 1%)
# Airbnb data often has unrealistic prices (e.g., 10,000+) which ruin regression plots.
price_threshold = df[target_col].quantile(0.99)
print(f"Removing outliers: Keeping prices below ${price_threshold:.2f}")
initial_len = len(df)
df = df[df[target_col] < price_threshold]
print(f"Removed {initial_len - len(df)} rows (outliers).")

X = df[selected_features]
y = df[target_col]

# Impute missing values in features
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=selected_features)

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)
print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# 3. Model Training & Optimization
print("\nTraining and optimizing models...")

models_params = {
    "Linear Regression": {
        "model": LinearRegression(),
        "params": {}
    },
    "Decision Tree": {
        "model": DecisionTreeRegressor(random_state=42),
        "params": {'max_depth': [3, 4, 5], 'min_samples_split': [10, 20]} # Limited depth for interpretability
    },
    "Random Forest": {
        "model": RandomForestRegressor(random_state=42),
        "params": {'n_estimators': [50, 100], 'max_depth': [10, None]}
    }
}

results = {}
best_estimators = {}

for name, mp in models_params.items():
    print(f"Running {name}...")
    clf = GridSearchCV(mp['model'], mp['params'], cv=3, scoring='neg_mean_squared_error', return_train_score=False)
    clf.fit(X_train, y_train)
    
    best_model = clf.best_estimator_
    best_estimators[name] = best_model
    
    # Predictions
    y_pred = best_model.predict(X_test)
    
    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = mean_absolute_percentage_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {'RMSE': rmse, 'MAPE': mape, 'R2': r2}
    print(f"  {name} - RMSE: {rmse:.2f}, MAPE: {mape:.2%}, R2: {r2:.4f}")
    
    # Visualization: Actual vs Predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, color='royalblue', s=15, label='Predictions')
    
    # Perfect fit line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Fit (y=x)')
    
    plt.xlabel(f"Actual {target_col.capitalize()}")
    plt.ylabel(f"Predicted {target_col.capitalize()}")
    plt.title(f"{name}: Actual vs Predicted {target_col.capitalize()}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'{name.replace(" ", "_").lower()}_actual_vs_predicted.png'))
    plt.close()

# 4. Feature Importance (Random Forest)
print("\nGenerating Feature Importance Plot...")
rf_model = best_estimators['Random Forest']
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.title("Feature Importances (Random Forest)")
plt.bar(range(X.shape[1]), importances[indices], align="center", color='teal')
plt.xticks(range(X.shape[1]), [selected_features[i] for i in indices], rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance_rf.png'))
plt.close()

# 5. Decision Tree Visualization (Interpretable)
print("\nGenerating Decision Tree Visualization...")
dt_model = best_estimators['Decision Tree']

plt.figure(figsize=(35, 15), dpi=150) # Increased size for better readability
plot_tree(dt_model, feature_names=selected_features, filled=True, rounded=True, fontsize=8, precision=2)
plt.title("Decision Tree Regressor Rules (Visualized)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'decision_tree_viz.png'))
plt.close()

# Export Rules to Text
tree_rules = export_text(dt_model, feature_names=selected_features)
print("\nDecision Tree Rules:")
print(tree_rules)

# 6. Model Comparison Chart
print("\nGenerating Model Comparison Chart...")
rmse_values = [res['RMSE'] for res in results.values()]
model_names = list(results.keys())

plt.figure(figsize=(10, 6))
bars = plt.bar(model_names, rmse_values, color=['#3498db', '#2ecc71', '#e74c3c'])
plt.ylabel('RMSE (Lower is Better)')
plt.title('Regression Model Comparison (RMSE)')
plt.grid(axis='y', alpha=0.3)

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}',
             ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'model_comparison.png'))
plt.close()

print("\nRegression analysis completed successfully.")
