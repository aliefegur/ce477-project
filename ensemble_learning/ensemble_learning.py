import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

# 1. Setup Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, '..', 'datasets', 'listings-with-clusters.csv')
OUTPUT_DIR = SCRIPT_DIR

print(f"Loading dataset from {DATASET_PATH}...")
df = pd.read_csv(DATASET_PATH)

# Gereksiz sütunları temizleme
cols_to_drop = [col for col in df.columns if 'price' in col and col != 'price']
cols_to_drop.extend(['id', 'name', 'host_id', 'host_name', 'date', 'license'])
df_class = df.drop(columns=cols_to_drop, errors='ignore')

# Kategorik verileri sayısal hale getirme
cat_cols = df_class.select_dtypes(include=['object', 'category']).columns.tolist()
if 'price' in cat_cols:
    cat_cols.remove('price')

le = LabelEncoder()
for col in cat_cols:
    df_class[col] = le.fit_transform(df_class[col].astype(str))

# X ve y ayırımı
X = df_class.drop(columns=['price'])
y = df_class['price']

# Hedef değişkeni discretize etme
bins = [0, 50, 100, 200, 500, 1000, 5000, np.inf]
labels = ['0-50', '51-100', '101-200', '201-500', '501-1000', '1001-5000', '5000+']
y = pd.cut(y, bins=bins, labels=labels, include_lowest=True)

# Hedef değişkeni encode etme
y = le.fit_transform(y)
target_names = le.classes_

# Eğitim ve Test seti ayırımı (%80 - %20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# 3. Ensemble Learning Models & Optimization (GridSearchCV)
print("\nOptimizing Ensemble Learning models with GridSearchCV...")

# Modeller ve aranacak parametreler
ensemble_models = {
    "AdaBoost": {
        "model": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1),  # Decision Stump as base
            random_state=42
        ),
        "params": {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.1, 0.5, 1.0]
        }
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            'n_estimators': [50, 100],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        }
    }
}

results = {}
best_estimators = {}

for name, mp in ensemble_models.items():
    print(f"Tuning {name}...")
    clf = GridSearchCV(mp['model'], mp['params'], cv=3, return_train_score=False)
    clf.fit(X_train, y_train)

    print(f"  Best Params: {clf.best_params_}")
    print(f"  Best CV Score: {clf.best_score_:.4f}")

    # En iyi modeli test setinde değerlendir
    best_model = clf.best_estimator_
    best_estimators[name] = best_model
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"  Test Accuracy: {acc:.4f}")

    # Confusion Matrix kaydet
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'confusion_matrix_{name.replace(" ", "_").lower()}.png'))
    plt.close()

print(f"\nBest number of estimators: {best_estimators['Random Forest'].n_estimators}")

# 4. Model Comparison
print("\nGenerating Ensemble Learning Model Comparison...")

# Accuracy Comparison Chart
plt.figure(figsize=(8, 5))
plt.bar(results.keys(), results.values(), color=['lightcoral', 'lightgreen'])
plt.ylim(0, 1.0)
plt.ylabel('Accuracy')
plt.title('Ensemble Learning Methods Comparison')
for i, v in enumerate(results.values()):
    plt.text(i, v + 0.01, f"{v:.4f}", ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_model_comparison.png'))
plt.close()

# 5. AdaBoost Specific Analysis
print("\nAnalyzing AdaBoost performance...")

ada_model = best_estimators["AdaBoost"]
ada_feature_importance = np.zeros(X.shape[1])

# Calculate feature importance for AdaBoost (weighted sum of base estimators' feature importances)
for estimator, weight in zip(ada_model.estimators_, ada_model.estimator_weights_):
    if hasattr(estimator, 'feature_importances_'):
        ada_feature_importance += weight * estimator.feature_importances_

ada_feature_importance = ada_feature_importance / ada_feature_importance.sum()

# Feature Importance Plot for AdaBoost
feature_names = X.columns
ada_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': ada_feature_importance
}).sort_values('importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x='importance', y='feature', data=ada_importance_df)
plt.title('Top 10 Feature Importance - AdaBoost')
plt.xlabel('Importance')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ada_boost_feature_importance.png'))
plt.close()

# 6. Random Forest Feature Importance
print("\nAnalyzing Random Forest feature importance...")

rf_model = best_estimators["Random Forest"]
rf_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x='importance', y='feature', data=rf_importance_df)
plt.title('Top 10 Feature Importance - Random Forest')
plt.xlabel('Importance')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'random_forest_feature_importance.png'))
plt.close()

# 7. Detailed Performance Summary
print("\n" + "="*60)
print("ENSEMBLE LEARNING PERFORMANCE SUMMARY")
print("="*60)

print("\nModel Performance:")
for model_name, accuracy in results.items():
    print(f"{model_name}: {accuracy:.4f}")

print(f"\nBest Model: {max(results, key=results.get)} with accuracy {max(results.values()):.4f}")

# AdaBoost specific info
print(f"\nAdaBoost Configuration:")
print(f"- Base estimator: Decision Tree (max_depth=1)")
print(f"- Best parameters: n_estimators={ada_model.n_estimators}, learning_rate={ada_model.learning_rate}")

# Random Forest specific info
print(f"\nRandom Forest Configuration:")
rf_params = best_estimators["Random Forest"].get_params()
print(f"- Best parameters: n_estimators={rf_params['n_estimators']}, max_depth={rf_params['max_depth']}")

print("\n" + "="*60)
print("DONE! Results saved to ensemble_learning directory.")
print("="*60)