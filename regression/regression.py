import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.impute import SimpleImputer

# 1. Setup Path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, '..', 'datasets', 'listings-preprocessed-updated.csv')

print(f"Loading dataset from {DATASET_PATH}...")
df = pd.read_csv(DATASET_PATH)

# 2. Preprocessing for Regression
# Clean price if it's object
if df['price'].dtype == 'object':
    df['price'] = df['price'].replace({r'\$': '', ',': ''}, regex=True).astype(float)

# Fill missing prices based on beds (simple logic)
if 'beds' in df.columns:
    df['price'] = df.groupby('beds')['price'].transform(lambda x: x.fillna(x.median()))

feature_cols = [
    'latitude', 'longitude', 'accommodates', 'bathrooms',
    'bedrooms', 'beds', 'minimum_nights', 'availability_365',
    'number_of_reviews', 'review_scores_rating'
]

selected_features = [col for col in feature_cols if col in df.columns]
print(f"Features selected: {selected_features}")

X = df[selected_features]
y = df['price']

# Simple imputation
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=selected_features)

# Combine and drop rows where target is still missing
data_clean = pd.concat([X_imputed, y], axis=1).dropna(subset=['price'])
X_final = data_clean[selected_features]
y_final = data_clean['price']

# Split
X_train, X_test, y_train, y_test = train_test_split(X_final, y_final, test_size=0.2, random_state=42)

# 3. Training
print("Training Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

print("Training Decision Tree Regressor...")
# Limiting depth to 3 for better readability in plot and text
dt_model = DecisionTreeRegressor(random_state=42, max_depth=3) 
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

# 4. Evaluation
def get_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred)
    return rmse, mape

rmse_lr, mape_lr = get_metrics(y_test, y_pred_lr)
rmse_dt, mape_dt = get_metrics(y_test, y_pred_dt)

print("\n" + "="*30)
print("REGRESSION RESULTS")
print("="*30)
print(f"Linear Regression -> RMSE: {rmse_lr:.2f}, MAPE: {mape_lr:.2%}")
print(f"Decision Tree     -> RMSE: {rmse_dt:.2f}, MAPE: {mape_dt:.2%}")
print("="*30)

# 5. Visualization & Interpretation

# Actual vs Predicted Plots
def plot_results(y_true, y_pred, title, filename, color):
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.4, color=color, s=10, label='Predictions')
    
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Fit')
    
    plt.xlabel("Actual Price ($)")
    plt.ylabel("Predicted Price ($)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(SCRIPT_DIR, filename))
    print(f"Plot saved as '{filename}'")
    plt.close()

plot_results(y_test, y_pred_lr, "Linear Regression: Actual vs. Predicted", 'linear_regression_actual_vs_predicted.png', 'blue')
plot_results(y_test, y_pred_dt, "Decision Tree: Actual vs. Predicted", 'decision_tree_actual_vs_predicted.png', 'green')

# Decision Tree Structure Visualization
print("Generating Decision Tree structure visualization...")
plt.figure(figsize=(24, 12), dpi=100) # Increased size and DPI
plot_tree(dt_model, feature_names=selected_features, filled=True, rounded=True, fontsize=12, precision=2)
plt.title("Decision Tree Regressor Visualization (Max Depth=3)")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, 'decision_tree_regressor_viz.png'))
plt.close()
print("Saved 'decision_tree_regressor_viz.png'")

# Export Tree Rules to Text
print("\nDecision Tree Rules:")
tree_rules = export_text(dt_model, feature_names=selected_features)
print(tree_rules)