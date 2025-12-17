
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, classification_report, roc_auc_score)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_curve, auc
from itertools import cycle

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, '..', 'datasets', 'listings-preprocessed-updated.csv')
OUTPUT_DIR = SCRIPT_DIR


print("\n[1] Loading data...")
df = pd.read_csv(DATASET_PATH)

df['price'] = pd.to_numeric(df['price'], errors='coerce')
df = df.dropna(subset=['price'])

try:
    df['price_range'], bins = pd.qcut(df['price'], q=3, labels=['Low', 'Medium', 'High'], retbins=True)
except ValueError:
    df['price_range'], bins = pd.cut(df['price'], bins=3, labels=['Low', 'Medium', 'High'], retbins=True)

print(f"   Price ranges: {bins}")

cols_to_drop = [col for col in df.columns if 'price' in col and col != 'price_range']
cols_to_drop.extend(['id', 'name', 'host_id', 'host_name', 'date', 'license']) 
df_class = df.drop(columns=cols_to_drop, errors='ignore')

# Convert categorical data to numerical
cat_cols = df_class.select_dtypes(include=['object', 'category']).columns.tolist()
if 'price_range' in cat_cols:
    cat_cols.remove('price_range')

le = LabelEncoder()
for col in cat_cols:
    df_class[col] = le.fit_transform(df_class[col].astype(str))

df_class = df_class.fillna(df_class.median(numeric_only=True))

# X and y separation
X = df_class.drop(columns=['price_range'])
y = df_class['price_range']

# Encode target variable
y = le.fit_transform(y)
target_names = le.classes_

print(f"   Dataset shape: {X.shape}")
print(f"   Features: {X.shape[1]}")
print(f"   Target classes: {target_names}")

# Train-Test Split (80%-20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"   Training set: {X_train.shape}, Test set: {X_test.shape}")

print("\n[2] Selecting base classification algorithm...")
base_classifier = DecisionTreeClassifier(max_depth=5, random_state=42)
print(f"   Selected base classifier: Decision Tree (max_depth=5)")

print("\n[3] Training AdaBoost...")
adaboost_model = AdaBoostClassifier(
    estimator=base_classifier,
    n_estimators=100,
    learning_rate=1.0,
    random_state=42
)
adaboost_model.fit(X_train, y_train)
print("   AdaBoost training completed")

print("\n[4] Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
print("   Random Forest training completed")

print("\n[5] Making predictions...")
y_pred_ada = adaboost_model.predict(X_test)
y_pred_rf = rf_model.predict(X_test)

y_pred_proba_ada = adaboost_model.predict_proba(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)

print("\n[6] Calculating performance metrics...")

def calculate_metrics(y_true, y_pred, y_pred_proba=None):
    """Calculate comprehensive metrics"""
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision (weighted)': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'Recall (weighted)': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'F1-Score (weighted)': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    if len(np.unique(y_true)) > 2 and y_pred_proba is not None:
        try:
            metrics['ROC-AUC (OvR)'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', zero_division=0)
        except:
            metrics['ROC-AUC (OvR)'] = np.nan
    
    return metrics

metrics_ada = calculate_metrics(y_test, y_pred_ada, y_pred_proba_ada)
metrics_rf = calculate_metrics(y_test, y_pred_rf, y_pred_proba_rf)

print("\n" + "=" * 80)
print("PERFORMANCE COMPARISON")
print("=" * 80)

print("\n>>> ADABOOST METRICS:")
for metric, value in metrics_ada.items():
    if not np.isnan(value):
        print(f"   {metric:.<30} {value:.4f}")

print("\n>>> RANDOM FOREST METRICS:")
for metric, value in metrics_rf.items():
    if not np.isnan(value):
        print(f"   {metric:.<30} {value:.4f}")

print("\n>>> COMPARISON TABLE:")
comparison_df = pd.DataFrame({
    'AdaBoost': metrics_ada,
    'Random Forest': metrics_rf
})
comparison_df['Difference (RF - Ada)'] = comparison_df['Random Forest'] - comparison_df['AdaBoost']
print(comparison_df.to_string())

print("\n[7] Generating visualizations...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm_ada = confusion_matrix(y_test, y_pred_ada)
sns.heatmap(cm_ada, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, 
            yticklabels=target_names, ax=axes[0], cbar_kws={'label': 'Count'})
axes[0].set_title('AdaBoost - Confusion Matrix', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', xticklabels=target_names, 
            yticklabels=target_names, ax=axes[1], cbar_kws={'label': 'Count'})
axes[1].set_title('Random Forest - Confusion Matrix', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_confusion_matrix.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   [SAVED] ensemble_confusion_matrix.png")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics_names = ['Accuracy', 'Precision (weighted)', 'Recall (weighted)', 'F1-Score (weighted)']
ada_values = [metrics_ada[m] for m in metrics_names]
rf_values = [metrics_rf[m] for m in metrics_names]

x = np.arange(len(metrics_names))
width = 0.35

for idx, (ax, title_prefix) in enumerate(zip(axes.flatten()[:len(metrics_names)], metrics_names)):
    ax.bar([0], [metrics_ada[metrics_names[idx]]], width, label='AdaBoost', color='skyblue', alpha=0.8)
    ax.bar([width], [metrics_rf[metrics_names[idx]]], width, label='Random Forest', color='lightgreen', alpha=0.8)
    ax.set_ylabel('Score')
    ax.set_title(metrics_names[idx], fontweight='bold')
    ax.set_xticks([0, width])
    ax.set_xticklabels(['AdaBoost', 'Random Forest'])
    ax.set_ylim([0, 1.0])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    for i, v in enumerate([metrics_ada[metrics_names[idx]], metrics_rf[metrics_names[idx]]]):
        ax.text(i*width, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_metrics_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   [SAVED] ensemble_metrics_comparison.png")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

if hasattr(adaboost_model, 'feature_importances_'):
    feature_importance_ada = adaboost_model.feature_importances_
    top_features_ada_idx = np.argsort(feature_importance_ada)[-10:]
    
    axes[0].barh(X.columns[top_features_ada_idx], feature_importance_ada[top_features_ada_idx], color='skyblue')
    axes[0].set_xlabel('Importance')
    axes[0].set_title('AdaBoost - Top 10 Feature Importances', fontweight='bold')
    axes[0].invert_yaxis()

feature_importance_rf = rf_model.feature_importances_
top_features_rf_idx = np.argsort(feature_importance_rf)[-10:]

axes[1].barh(X.columns[top_features_rf_idx], feature_importance_rf[top_features_rf_idx], color='lightgreen')
axes[1].set_xlabel('Importance')
axes[1].set_title('Random Forest - Top 10 Feature Importances', fontweight='bold')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_feature_importance.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   [SAVED] ensemble_feature_importance.png")

# 11. Model Accuracy Comparison
fig, ax = plt.subplots(figsize=(10, 6))

models = ['AdaBoost', 'Random Forest']
accuracies = [metrics_ada['Accuracy'], metrics_rf['Accuracy']]
colors = ['skyblue', 'lightgreen']

bars = ax.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=2)

for i, (bar, acc) in enumerate(zip(bars, accuracies)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{acc:.4f}\n({acc*100:.2f}%)',
            ha='center', va='bottom', fontweight='bold', fontsize=12)

ax.set_ylim([0, 1.0])
ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Ensemble Learning Models - Accuracy Comparison', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_accuracy_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   [SAVED] ensemble_accuracy_comparison.png")

print("\n[8] Performing cross-validation...")
cv_scores_ada = cross_val_score(adaboost_model, X_train, y_train, cv=5, scoring='accuracy')
cv_scores_rf = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='accuracy')

print(f"   AdaBoost CV Scores: {cv_scores_ada}")
print(f"   AdaBoost CV Mean: {cv_scores_ada.mean():.4f} (+/- {cv_scores_ada.std():.4f})")
print(f"   Random Forest CV Scores: {cv_scores_rf}")
print(f"   Random Forest CV Mean: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std():.4f})")

fig, ax = plt.subplots(figsize=(10, 6))

x_pos = np.arange(len(cv_scores_ada))
ax.plot(x_pos, cv_scores_ada, 'o-', label='AdaBoost', color='skyblue', linewidth=2, markersize=8)
ax.plot(x_pos, cv_scores_rf, 's-', label='Random Forest', color='lightgreen', linewidth=2, markersize=8)

ax.axhline(y=cv_scores_ada.mean(), color='blue', linestyle='--', alpha=0.5, label=f'AdaBoost Mean: {cv_scores_ada.mean():.4f}')
ax.axhline(y=cv_scores_rf.mean(), color='green', linestyle='--', alpha=0.5, label=f'RF Mean: {cv_scores_rf.mean():.4f}')

ax.set_xlabel('Fold', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax.set_title('5-Fold Cross-Validation Scores', fontsize=14, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels([f'Fold {i+1}' for i in range(len(cv_scores_ada))])
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
ax.set_ylim([0, 1.0])

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ensemble_cv_scores.png'), dpi=300, bbox_inches='tight')
plt.close()
print("   [SAVED] ensemble_cv_scores.png")

print("\n[9] Classification Reports:")
print("\n>>> ADABOOST - CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred_ada, target_names=target_names))

print("\n>>> RANDOM FOREST - CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred_rf, target_names=target_names))

print("\n" + "=" * 80)
print("[DONE] Analysis completed successfully!")
print(f"[DONE] All visualizations saved to: {OUTPUT_DIR}")
print("=" * 80)

# Save detailed report to file
report_file = os.path.join(OUTPUT_DIR, 'ensemble_learning_report.txt')
with open(report_file, 'w') as f:
    f.write("ENSEMBLE LEARNING ANALYSIS REPORT\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("PERFORMANCE METRICS\n")
    f.write("-" * 80 + "\n")
    f.write(comparison_df.to_string())
    f.write("\n\n")
    
    f.write("CROSS-VALIDATION RESULTS\n")
    f.write("-" * 80 + "\n")
    f.write(f"AdaBoost CV Mean: {cv_scores_ada.mean():.4f} (±{cv_scores_ada.std():.4f})\n")
    f.write(f"Random Forest CV Mean: {cv_scores_rf.mean():.4f} (±{cv_scores_rf.std():.4f})\n\n")
    
    f.write("CLASSIFICATION REPORT - ADABOOST\n")
    f.write("-" * 80 + "\n")
    f.write(classification_report(y_test, y_pred_ada, target_names=target_names))
    f.write("\n\n")
    
    f.write("CLASSIFICATION REPORT - RANDOM FOREST\n")
    f.write("-" * 80 + "\n")
    f.write(classification_report(y_test, y_pred_rf, target_names=target_names))

print(f"[DONE] Detailed report saved to: {report_file}")
