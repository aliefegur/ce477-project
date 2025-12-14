import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# 1. Setup Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, '..', 'datasets', 'listings-preprocessed-updated.csv')
OUTPUT_DIR = SCRIPT_DIR

print(f"Loading dataset from {DATASET_PATH}...")
df = pd.read_csv(DATASET_PATH)

# 2. Preprocessing
print("Preprocessing data...")

# Hedef değişkeni hazırlama (Fiyat -> Fiyat Aralığı)
df['price'] = pd.to_numeric(df['price'], errors='coerce')
df = df.dropna(subset=['price'])

# Fiyatı 3 sınıfa bölüyoruz: Low, Medium, High
try:
    df['price_range'], bins = pd.qcut(df['price'], q=3, labels=['Low', 'Medium', 'High'], retbins=True)
except ValueError:
    df['price_range'], bins = pd.cut(df['price'], bins=3, labels=['Low', 'Medium', 'High'], retbins=True)

print(f"Price ranges: {bins}")

# Gereksiz sütunları temizleme
cols_to_drop = [col for col in df.columns if 'price' in col and col != 'price_range']
cols_to_drop.extend(['id', 'name', 'host_id', 'host_name', 'date', 'license']) 
df_class = df.drop(columns=cols_to_drop, errors='ignore')

# Kategorik verileri sayısal hale getirme
cat_cols = df_class.select_dtypes(include=['object', 'category']).columns.tolist()
if 'price_range' in cat_cols:
    cat_cols.remove('price_range')

le = LabelEncoder()
for col in cat_cols:
    df_class[col] = le.fit_transform(df_class[col].astype(str))

df_class = df_class.fillna(df_class.median(numeric_only=True))

# X ve y ayırımı
X = df_class.drop(columns=['price_range'])
y = df_class['price_range']

# Hedef değişkeni encode etme
y = le.fit_transform(y)
target_names = le.classes_

# Eğitim ve Test seti ayırımı (%80 - %20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# 3. Model Training & Optimization (GridSearchCV)
print("\nOptimizing models with GridSearchCV...")

# Modeller ve aranacak parametreler
models_params = {
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {'max_depth': [3, 5, 7, 10], 'min_samples_split': [2, 5, 10]}
    },
    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']}
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {'n_estimators': [50, 100], 'max_depth': [10, None]}
    }
}

results = {}
best_estimators = {}

for name, mp in models_params.items():
    print(f"Tuning {name}...")
    clf = GridSearchCV(mp['model'], mp['params'], cv=3, return_train_score=False)
    clf.fit(X_train, y_train)
    
    print(f"  Best Params: {clf.best_params_}")
    print(f"  Best Score (CV): {clf.best_score_:.4f}")
    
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

n_estimators_count = best_estimators["Random Forest"].n_estimators

print(f"Best number of estimators: {n_estimators_count}")

# 4. Visualizations

# Decision Tree Görselleştirme (En iyi parametrelerle)
print("\nGenerating Decision Tree visualization...")
dt_model = best_estimators["Decision Tree"]
plt.figure(figsize=(24, 12), dpi=100) # Increased size and DPI
# Limiting depth to 3 for visualization readability, even if model is deeper
plot_tree(dt_model, feature_names=X.columns, class_names=target_names, filled=True, rounded=True, fontsize=12, max_depth=3)
plt.title(f"Decision Tree Visualization (Top 3 Levels)") 
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'decision_tree_viz.png'))
plt.close()

# Export Tree Rules to Text
print("\nDecision Tree Rules (Top Levels):")
tree_rules = export_text(dt_model, feature_names=list(X.columns), max_depth=3)
print(tree_rules)

# Karşılaştırma Grafiği
print("Generating Model Comparison chart...")
plt.figure(figsize=(8, 5))
plt.bar(results.keys(), results.values(), color=['skyblue', 'lightgreen', 'salmon'])
plt.ylim(0, 1.0)
plt.ylabel('Accuracy')
plt.title('Optimized Model Comparison')
for i, v in enumerate(results.values()):
    plt.text(i, v + 0.01, f"{v:.2f}", ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'model_comparison.png'))
plt.close()

print("\nOptimization completed. Results saved.")
