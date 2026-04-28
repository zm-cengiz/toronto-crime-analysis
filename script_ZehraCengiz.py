"""
Zehra Cengiz 501185527
CPS844 Assignment 2 - MCI Toronto Crime Analysis
Association Analysis + Clustering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from apyori import apriori

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
# Load file
df = pd.read_csv('Major_Crime_Indicators_Open_Data_-3805566126367379926 (1).csv')

print("Dataset shape before cleaning:", df.shape)
print(df.columns.tolist())

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────

# Drop columns that are redundant or irrelevant
drop_cols = [
    'OBJECTID', 'EVENT_UNIQUE_ID',
    'REPORT_DATE', 'REPORT_YEAR', 'REPORT_MONTH',
    'REPORT_DAY', 'REPORT_DOY', 'REPORT_DOW', 'REPORT_HOUR',
    'OCC_DATE', 'OCC_DAY', 'OCC_DOY',
    'UCR_CODE', 'UCR_EXT',
    'HOOD_140', 'NEIGHBOURHOOD_140',   
    'x', 'y'      ]                     
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

# Drop rows with nulls in key columns
key_cols = ['CSI_CATEGORY', 'PREMISES_TYPE', 'LOCATION_TYPE',
            'OCC_HOUR', 'OCC_DOW', 'OCC_MONTH', 'OCC_YEAR',
            'DIVISION', 'LAT_WGS84', 'LONG_WGS84']
df.dropna(subset=key_cols, inplace=True)

# Remove known placeholder/unknown values
df = df[~df['PREMISES_TYPE'].isin(['Other', 'nan'])]
df = df[df['OCC_YEAR'] >= 2014]

print("\nDataset shape after cleaning:", df.shape)
print("\nTarget class distribution:")
print(df['CSI_CATEGORY'].value_counts())

# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────

# Discretize hour into 4 time-of-day bins
def discretize_hour(h):
    if 6 <= h < 12:
        return "Morning"
    elif 12 <= h < 18:
        return "Afternoon"
    elif 18 <= h < 24:
        return "Evening"
    else:
        return "Night"

df['HOUR_BIN'] = df['OCC_HOUR'].apply(discretize_hour)

# Encode day of week as integer for clustering (Mon=0 ... Sun=6)
dow_map = {
    'Monday': 0, 'Tuesday': 1, 'Wednesday': 2,
    'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6
}
df['DOW_NUM'] = df['OCC_DOW'].map(dow_map)

# Encode month as integer if stored as string
month_map = {
    'January': 1, 'February': 2, 'March': 3, 'April': 4,
    'May': 5, 'June': 6, 'July': 7, 'August': 8,
    'September': 9, 'October': 10, 'November': 11, 'December': 12
}
if df['OCC_MONTH'].dtype == object:
    df['MONTH_NUM'] = df['OCC_MONTH'].map(month_map)
else:
    df['MONTH_NUM'] = df['OCC_MONTH']

# Weekend flag (useful for discussion)
df['IS_WEEKEND'] = df['DOW_NUM'].apply(lambda x: 'Weekend' if x >= 5 else 'Weekday')

print("\nSample after feature engineering:")
print(df[['CSI_CATEGORY', 'PREMISES_TYPE', 'HOUR_BIN', 'OCC_DOW',
          'DIVISION', 'IS_WEEKEND']].head())

# ─────────────────────────────────────────────
# 4. ASSOCIATION ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("ASSOCIATION ANALYSIS")
print("="*50)

# Sample to keep Apriori runtime manageable
# Stratified sample: 50k rows preserving crime type proportions
sample_df = df.groupby('CSI_CATEGORY', group_keys=False).apply(
    lambda x: x.sample(min(len(x), int(50000 * len(x) / len(df))), random_state=42)
).reset_index(drop=True)

# Build transactions: each row → list of attribute strings
assoc_cols = ['CSI_CATEGORY', 'PREMISES_TYPE', 'HOUR_BIN', 'OCC_DOW',
              'DIVISION', 'IS_WEEKEND']

transactions = []
for _, row in sample_df[assoc_cols].iterrows():
    transaction = [str(val) for val in row.tolist() if pd.notna(val)]
    transactions.append(transaction)

print(f"Number of transactions: {len(transactions)}")
print("Sample transaction:", transactions[0])

# Run Apriori
print("\nRunning Apriori...")
itemsets = apriori(
    transactions,
    min_support=0.01,       # item combo appears in ≥1% of transactions
    min_confidence=0.3,     # rule is correct ≥30% of the time
    min_lift=1.2,           # rule is at least 20% better than random
    min_length=2,
    max_length=4
)

# Collect and display rules
rules = []
for itemset in itemsets:
    support = itemset.support
    for stat in itemset.ordered_statistics:
        antecedent = list(stat.items_base)
        consequent = list(stat.items_add)
        confidence = stat.confidence
        lift = stat.lift
        if antecedent:  # skip empty antecedent rules
            rules.append({
                'antecedent': antecedent,
                'consequent': consequent,
                'support': round(support, 4),
                'confidence': round(confidence, 4),
                'lift': round(lift, 4)
            })

rules_df = pd.DataFrame(rules)
print(f"\nTotal rules found: {len(rules_df)}")

# Filter to rules where consequent is a crime type
crime_types = set(df['CSI_CATEGORY'].unique())
crime_rules = rules_df[
    rules_df['consequent'].apply(lambda x: any(c in crime_types for c in x))
].sort_values('lift', ascending=False)

print(f"Rules predicting crime type: {len(crime_rules)}")
print("\nTop 15 rules by lift:")
for _, row in crime_rules.head(15).iterrows():
    print(f"  {row['antecedent']} -> {row['consequent']}"
          f"  | support={row['support']}, conf={row['confidence']}, lift={row['lift']}")

# ─────────────────────────────────────────────
# 5. CLUSTERING — SPATIAL (DBSCAN)
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("SPATIAL CLUSTERING (DBSCAN)")
print("="*50)

# Filter to Toronto bounding box first — removes bad coordinates
toronto_bbox = (
    (df['LAT_WGS84'] > 43.5) & (df['LAT_WGS84'] < 43.9) &
    (df['LONG_WGS84'] > -79.7) & (df['LONG_WGS84'] < -79.1)
)
spatial_sample = df[toronto_bbox][['LAT_WGS84', 'LONG_WGS84', 'CSI_CATEGORY']].dropna().sample(
    n=50000, random_state=42
)

coords = spatial_sample[['LAT_WGS84', 'LONG_WGS84']].values
coords_scaled = StandardScaler().fit_transform(coords)

# DBSCAN: eps controls neighborhood radius, min_samples controls cluster density
db = DBSCAN(eps=0.08, min_samples=30).fit(coords_scaled)
spatial_sample = spatial_sample.copy()
spatial_sample['spatial_cluster'] = db.labels_

n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
n_noise = (db.labels_ == -1).sum()
print(f"Clusters found: {n_clusters}")
print(f"Noise points (outliers): {n_noise} ({100*n_noise/len(spatial_sample):.1f}%)")

# Crime type breakdown per cluster (top 5 clusters)
print("\nCrime type distribution in top 5 clusters by size:")
top_clusters = (spatial_sample[spatial_sample['spatial_cluster'] != -1]
                ['spatial_cluster'].value_counts().head(5).index)
for cl in top_clusters:
    subset = spatial_sample[spatial_sample['spatial_cluster'] == cl]
    dominant = subset['CSI_CATEGORY'].value_counts().idxmax()
    pct = subset['CSI_CATEGORY'].value_counts(normalize=True).max() * 100
    print(f"  Cluster {cl}: n={len(subset)}, dominant crime={dominant} ({pct:.1f}%)")

# Plot spatial clusters
fig, ax = plt.subplots(figsize=(10, 8))
noise = spatial_sample[spatial_sample['spatial_cluster'] == -1]
ax.scatter(noise['LONG_WGS84'], noise['LAT_WGS84'],
           c='lightgray', s=1, alpha=0.3, label='Noise')

cluster_ids = sorted([c for c in spatial_sample['spatial_cluster'].unique() if c != -1])
colors = cm.tab20(np.linspace(0, 1, min(len(cluster_ids), 20)))
for i, cl in enumerate(cluster_ids[:20]):
    subset = spatial_sample[spatial_sample['spatial_cluster'] == cl]
    ax.scatter(subset['LONG_WGS84'], subset['LAT_WGS84'],
               s=2, alpha=0.5, color=colors[i], label=f'Cluster {cl}')

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("DBSCAN Spatial Clusters — Toronto MCI")
ax.legend(markerscale=4, fontsize=7, loc='lower left', ncol=2)
plt.tight_layout()
plt.savefig("spatial_clusters.png", dpi=150)
plt.show()
print("Saved: spatial_clusters.png")

# ─────────────────────────────────────────────
# 6. CLUSTERING — TEMPORAL (K-MEANS)
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("TEMPORAL CLUSTERING (K-MEANS)")
print("="*50)

# Strip whitespace from OCC_DOW before mapping
df['OCC_DOW'] = df['OCC_DOW'].str.strip()
df['DOW_NUM'] = df['OCC_DOW'].map(dow_map)

temporal_df = df[['OCC_HOUR', 'DOW_NUM', 'MONTH_NUM', 'CSI_CATEGORY']].dropna()
print(f"Temporal rows after dropna: {len(temporal_df)}")  # should be >400k
temporal_features = temporal_df[['OCC_HOUR', 'DOW_NUM', 'MONTH_NUM']].values
temporal_scaled = StandardScaler().fit_transform(temporal_features)

# Choose k using silhouette score (test k=2..6)
print("\nSilhouette scores for k=2 to 6:")
sil_scores = {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(temporal_scaled)
    score = silhouette_score(temporal_scaled, labels, sample_size=10000, random_state=42)
    sil_scores[k] = round(score, 4)
    print(f"  k={k}: silhouette={score:.4f}")

best_k = max(sil_scores, key=sil_scores.get)
print(f"\nBest k: {best_k} (silhouette={sil_scores[best_k]})")

# Fit final model with best k
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
temporal_df = temporal_df.copy()
temporal_df['temporal_cluster'] = km_final.fit_predict(temporal_scaled)

# Describe each cluster by its mean feature values
print("\nCluster profiles (mean values):")
cluster_summary = temporal_df.groupby('temporal_cluster')[
    ['OCC_HOUR', 'DOW_NUM', 'MONTH_NUM']].mean().round(1)
cluster_summary.columns = ['Avg Hour', 'Avg DOW (0=Mon)', 'Avg Month']
print(cluster_summary)

# Crime type distribution per cluster
print("\nDominant crime per temporal cluster:")
for cl in sorted(temporal_df['temporal_cluster'].unique()):
    subset = temporal_df[temporal_df['temporal_cluster'] == cl]
    dominant = subset['CSI_CATEGORY'].value_counts().idxmax()
    pct = subset['CSI_CATEGORY'].value_counts(normalize=True).max() * 100
    hour = subset['OCC_HOUR'].mean()
    dow = subset['DOW_NUM'].mean()
    print(f"  Cluster {cl}: n={len(subset)}, dominant={dominant} ({pct:.1f}%), "
          f"avg_hour={hour:.1f}, avg_dow={dow:.1f}")

# Plot: hour distribution per cluster
fig, axes = plt.subplots(1, best_k, figsize=(4 * best_k, 4), sharey=False)
if best_k == 1:
    axes = [axes]
colors_k = ['#378ADD', '#1D9E75', '#D85A30', '#D4537E', '#BA7517', '#E24B4A']
for cl, ax in enumerate(axes):
    subset = temporal_df[temporal_df['temporal_cluster'] == cl]
    subset['OCC_HOUR'].value_counts().sort_index().plot(
        kind='bar', ax=ax, color=colors_k[cl % len(colors_k)], edgecolor='none'
    )
    ax.set_title(f"Cluster {cl}\n(n={len(subset):,})", fontsize=10)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Count")
    ax.tick_params(axis='x', labelsize=7)

plt.suptitle("Temporal K-Means Clusters — Hour Distribution", fontsize=12)
plt.tight_layout()
plt.savefig("temporal_clusters.png", dpi=150)
plt.show()
print("Saved: temporal_clusters.png")

# ─────────────────────────────────────────────
# 7. SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print(f"Association rules found (crime-type consequent): {len(crime_rules)}")
print(f"Spatial clusters (DBSCAN): {n_clusters} clusters + {n_noise} noise points")
print(f"Temporal clusters (K-Means, k={best_k}): {best_k} clusters")
print("\nOutput files: spatial_clusters.png, temporal_clusters.png")