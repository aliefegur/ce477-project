import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# Parameters
MIN_SUPPORT = 0.05
MIN_CONFIDENCE = 0.6
MIN_LIFT = 1.2

OUTPUT_REPORT = "Association Mining/association-rules-findings.md"

print("="*80)
print("ASSOCIATION RULE MINING - APRIORI ALGORITHM")
print("="*80)
print(f"\nParameters: Support={MIN_SUPPORT}, Confidence={MIN_CONFIDENCE}, Lift={MIN_LIFT}\n")

# Load data
data_path = "datasets/listings-with-clusters.csv"
df_original = pd.read_csv(data_path)
print(f"[1/8] Loaded {len(df_original):,} listings\n")

# Select features
selected_features = [
    'room_type',
    'property_type',
    'instant_bookable',
    'host_is_superhost',
    'neighbourhood_group_cleansed',
    'accommodates_bin',
    'bedrooms_bin',
    'bathrooms_bin',
    'minimum_nights_bin',
    'review_scores_rating_bin',
]

price_columns = [col for col in df_original.columns 
                 if col.startswith('price_') and col not in ['price', 'price_std', 'price_norm']]

all_features = selected_features + price_columns
print(f"[2/8] Selected {len(all_features)} features ({len(selected_features)} categorical + {len(price_columns)} price bins)\n")

# Preprocess
df = df_original[all_features].copy()
df = df.fillna('Unknown')
print(f"[3/8] Preprocessed data: {df.shape}\n")

# Create transactions
transactions = []

for idx, row in df.iterrows():
    transaction = []
    
    for col in selected_features:
        transaction.append(f"{col}={row[col]}")
    
    for price_col in price_columns:
        if row[price_col] == 1 or row[price_col] == 1.0:
            price_range = price_col.replace('price_', '')
            transaction.append(f"price={price_range}")
            break
    
    transactions.append(transaction)

print(f"[4/8] Created {len(transactions):,} transactions")
print(f"      Average items per transaction: {np.mean([len(t) for t in transactions]):.1f}\n")

# Encode transactions
te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)
df_encoded = pd.DataFrame(te_array, columns=te.columns_)

print(f"[5/8] Encoded to binary matrix: {df_encoded.shape}")
print(f"      Total unique items: {len(te.columns_)}\n")

# Run Apriori
print(f"[6/8] Running Apriori algorithm (this may take 1-2 minutes)...")
frequent_itemsets = apriori(df_encoded, min_support=MIN_SUPPORT, use_colnames=True)
print(f"      Found {len(frequent_itemsets):,} frequent itemsets\n")

itemset_sizes = frequent_itemsets['itemsets'].apply(len)
print("      Itemset size distribution:")
for size in sorted(itemset_sizes.unique()):
    count = (itemset_sizes == size).sum()
    print(f"        Size {size}: {count:,} itemsets")
print()

# Generate rules
print(f"[7/8] Generating association rules...")
rules = association_rules(frequent_itemsets, metric='lift', min_threshold=MIN_LIFT)
rules = rules[rules['confidence'] >= MIN_CONFIDENCE].copy()

rules['conviction'] = (1 - rules['consequent support']) / (1 - rules['confidence'])
rules['conviction'] = rules['conviction'].replace([np.inf], 999)

print(f"      Generated {len(rules):,} rules\n")

# Sort rules
top_lift = rules.nlargest(20, 'lift')
top_confidence = rules.nlargest(20, 'confidence')
top_support = rules.nlargest(20, 'support')
top_conviction = rules.nlargest(20, 'conviction')

# Display results
print("="*80)
print("TOP 10 RULES BY LIFT (Most Surprising Associations)")
print("="*80)
print()

for i, (idx, rule) in enumerate(top_lift.head(10).iterrows(), 1):
    antecedent = ', '.join(list(rule['antecedents']))
    consequent = ', '.join(list(rule['consequents']))
    
    print(f"Rule {i}:")
    print(f"  IF: {antecedent}")
    print(f"  THEN: {consequent}")
    print(f"  Support: {rule['support']:.3f} | Confidence: {rule['confidence']:.3f} | Lift: {rule['lift']:.2f}")
    print()

# Save report
print(f"[8/8] Generating detailed report...")

def format_itemset(itemset):
    return ', '.join(sorted(list(itemset)))

report = f"""# Association Rule Mining - Findings Report

**Date**: 2025-12-14  
**Dataset**: {len(df_original):,} Airbnb listings  
**Algorithm**: Apriori

---

## Summary

- **Frequent itemsets found**: {len(frequent_itemsets):,}
- **Association rules generated**: {len(rules):,}
- **Parameters**: Support >= {MIN_SUPPORT}, Confidence >= {MIN_CONFIDENCE}, Lift >= {MIN_LIFT}

### Itemset Distribution

"""

for size in sorted(itemset_sizes.unique()):
    count = (itemset_sizes == size).sum()
    pct = (count / len(frequent_itemsets)) * 100
    report += f"- Size {size}: {count:,} itemsets ({pct:.1f}%)\n"

report += f"""

### Rule Statistics

| Metric | Min | Max | Mean | Median |
|--------|-----|-----|------|--------|
| Support | {rules['support'].min():.4f} | {rules['support'].max():.4f} | {rules['support'].mean():.4f} | {rules['support'].median():.4f} |
| Confidence | {rules['confidence'].min():.4f} | {rules['confidence'].max():.4f} | {rules['confidence'].mean():.4f} | {rules['confidence'].median():.4f} |
| Lift | {rules['lift'].min():.2f} | {rules['lift'].max():.2f} | {rules['lift'].mean():.2f} | {rules['lift'].median():.2f} |

---

## Top 20 Rules by Lift


"""

for i, (idx, rule) in enumerate(top_lift.head(20).iterrows(), 1):
    ant = format_itemset(rule['antecedents'])
    cons = format_itemset(rule['consequents'])
    report += f"| {i} | {ant} | {cons} | {rule['support']:.3f} | {rule['confidence']:.3f} | {rule['lift']:.2f} |\n"

report += f"""

---

## Top 20 Rules by Confidence


"""

for i, (idx, rule) in enumerate(top_confidence.head(20).iterrows(), 1):
    ant = format_itemset(rule['antecedents'])
    cons = format_itemset(rule['consequents'])
    report += f"| {i} | {ant} | {cons} | {rule['support']:.3f} | {rule['confidence']:.3f} | {rule['lift']:.2f} |\n"

report += f"""

---

## Top 20 Rules by Support


"""

for i, (idx, rule) in enumerate(top_support.head(20).iterrows(), 1):
    ant = format_itemset(rule['antecedents'])
    cons = format_itemset(rule['consequents'])
    report += f"| {i} | {ant} | {cons} | {rule['support']:.3f} | {rule['confidence']:.3f} | {rule['lift']:.2f} |\n"

report += f"""

---

## Top 20 Rules by Conviction

"""

for i, (idx, rule) in enumerate(top_conviction.head(20).iterrows(), 1):
    ant = format_itemset(rule['antecedents'])
    cons = format_itemset(rule['consequents'])
    conv = f"{rule['conviction']:.2f}" if rule['conviction'] < 999 else "inf"
    report += f"| {i} | {ant} | {cons} | {rule['support']:.3f} | {rule['confidence']:.3f} | {conv} |\n"

report += """

---

## Metrics

**Support**: Frequency of pattern in dataset

**Confidence**: P(consequent | antecedent)

**Lift**: Strength of association compared to random
- Lift > 1: Positive correlation
- Lift = 1: Independent
- Lift < 1: Negative correlation

**Conviction**: Dependency measure
"""

with open(OUTPUT_REPORT, 'w') as f:
    f.write(report)

csv_path = "Association Mining/association-rules-results.csv"
rules.to_csv(csv_path, index=False)


import os
if not os.path.exists('images'):
    os.makedirs('images')

plt.figure(figsize=(10, 6))
scatter = plt.scatter(rules['support'], rules['confidence'], 
                     c=rules['lift'], cmap='viridis', alpha=0.6)
plt.colorbar(scatter, label='Lift')
plt.title('Association Rules: Support vs Confidence (Colored by Lift)')
plt.xlabel('Support')
plt.ylabel('Confidence')
plt.grid(True, linestyle='--', alpha=0.5)

plot_path = "images/association_rules_distribution.png"
plt.savefig(plot_path)
print(f"Saved PNG visualization: {plot_path}")


print("="*80)
print("DONE!")
print("="*80)