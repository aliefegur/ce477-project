import os
import pandas as pd

# Determine the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, '..', 'datasets', 'listings-preprocessed-updated.csv')
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.impute import SimpleImputer

file_path = DATASET_PATH
print(f"Loading dataset from {file_path}...")

try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"Error: File not found at {file_path}. Please check the path.")
    exit()

if df['price'].dtype == 'object':
    df['price'] = df['price'].replace({r'\$': '', ',': ''}, regex=True).astype(float)

if 'beds' in df.columns:
    df['price'] = df.groupby('beds')['price'].transform(
        lambda x: x.fillna(x.median())
    )

feature_cols = [
    'latitude', 'longitude', 'accommodates', 'bathrooms',
    'bedrooms', 'beds', 'minimum_nights', 'availability_365',
    'number_of_reviews', 'review_scores_rating'
]

selected_features = [col for col in feature_cols if col in df.columns]
print(f"Features selected: {selected_features}")

X = df[selected_features]
y = df['price']

imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=selected_features)

data_clean = pd.concat([X_imputed, y], axis=1).dropna(subset=['price'])
X_final = data_clean[selected_features]
y_final = data_clean['price']

X_train, X_test, y_train, y_test = train_test_split(X_final, y_final, test_size=0.2, random_state=42)

print("Training Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

print("Training Decision Tree Regressor...")
dt_model = DecisionTreeRegressor(random_state=42, max_depth=10)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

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


plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_lr, alpha=0.4, color='blue', s=10, label='Predictions (LR)')

min_val = min(y_test.min(), y_pred_lr.min())
max_val = max(y_test.max(), y_pred_lr.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Fit')

plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title("Linear Regression: Actual vs. Predicted Prices")
plt.legend()
plt.grid(True)

output_plot_lr = 'linear_regression_actual_vs_predicted.png'
plt.savefig(output_plot_lr)
print(f"Linear Regression plot saved as '{output_plot_lr}'")
plt.close()


plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_dt, alpha=0.4, color='green', s=10, label='Predictions (DT)')

min_val = min(y_test.min(), y_pred_dt.min())
max_val = max(y_test.max(), y_pred_dt.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Fit')

plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title("Decision Tree Regression: Actual vs. Predicted Prices")
plt.legend()
plt.grid(True)

output_plot_dt = 'decision_tree_actual_vs_predicted.png'
plt.savefig(output_plot_dt)
print(f"Decision Tree plot saved as '{output_plot_dt}'")
plt.show()