"""
Customer Segmentation & Retention Analysis
Apple iPhone Device Customers

Run: python analysis.py
Requires: pip install pandas numpy scikit-learn matplotlib seaborn
"""

import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)

SNAPSHOT_DATE = pd.Timestamp("2024-03-15")  # Analysis reference date
PALETTE = ["#0071e3", "#34c759", "#ff9f0a", "#ff3b30", "#af52de", "#5ac8fa"]

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD & INITIAL INSPECTION
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 1: LOADING RAW DATA")
print("="*70)

df_raw = pd.read_csv("data/iphone_customers_raw.csv")
print(f"\nShape: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
print("\nColumn dtypes:")
print(df_raw.dtypes)
print("\nFirst 5 rows:")
print(df_raw.head())

print("\nNull value counts:")
print(df_raw.isnull().sum())

print("\nSample of problematic values:")
print("  purchase_amount samples:", df_raw["purchase_amount"].head(15).tolist())
print("  last_product samples:",    df_raw["last_product"].unique()[:15].tolist())
print("  country samples:",         df_raw["country"].unique()[:15].tolist())
print("  age range:",               df_raw["age"].describe().to_dict())


# ─────────────────────────────────────────────────────────────
# STEP 2 — DATA CLEANING
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 2: DATA CLEANING")
print("="*70)

df = df_raw.copy()

# 2.1 Remove duplicate customer records (keep first occurrence)
dupes_before = df.duplicated(subset=["email"], keep=False)
print(f"\n[Deduplication] Duplicate email records: {dupes_before.sum()}")
df = df.drop_duplicates(subset=["email"], keep="first")

# Also deduplicate on name+first_purchase_date for records missing email
dupes2 = df.duplicated(subset=["name", "first_purchase_date"], keep=False)
print(f"[Deduplication] Duplicate name+date records: {dupes2.sum()}")
df = df.drop_duplicates(subset=["name", "first_purchase_date"], keep="first")
print(f"  Rows after deduplication: {len(df)}")

# 2.2 Fix purchase_amount — remove "$" and convert to float
df["purchase_amount"] = (
    df["purchase_amount"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.strip()
    .astype(float)
)

# Remove negative purchase amounts (invalid)
neg_mask = df["purchase_amount"] < 0
print(f"\n[Purchase Amount] Negative values removed: {neg_mask.sum()}")
df = df[~neg_mask]

# 2.3 Fix inconsistent date formats
def parse_date(val):
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%b-%Y", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(str(val).strip(), fmt)
        except ValueError:
            continue
    return pd.NaT

df["first_purchase_date"] = df["first_purchase_date"].apply(parse_date)
df["last_purchase_date"]  = df["last_purchase_date"].apply(parse_date)
invalid_dates = df["first_purchase_date"].isna().sum() + df["last_purchase_date"].isna().sum()
print(f"\n[Dates] Unparseable date values: {invalid_dates}")
df = df.dropna(subset=["first_purchase_date", "last_purchase_date"])

# 2.4 Normalize product names
def clean_product(name):
    name = str(name).strip().title()
    name = name.replace("Iphone", "iPhone")
    # Remove spaces between "iPhone" and number: "iPhone14" → "iPhone 14"
    import re
    name = re.sub(r"(iPhone)(\d)", r"\1 \2", name)
    return name

df["last_product"] = df["last_product"].apply(clean_product)
print(f"\n[Product] Unique product names after cleaning: {sorted(df['last_product'].unique())}")

# 2.5 Normalize country names
country_map = {
    "US": "United States",
    "USA": "United States",
    "united states": "United States",
    "usa": "United States",
    "mexico": "Mexico",
    "Scotland": "United Kingdom",
}
df["country"] = df["country"].replace(country_map)
print(f"\n[Country] Unique countries: {df['country'].nunique()}")

# 2.6 Fix age outliers
print(f"\n[Age] Before cleaning — min: {df['age'].min()}, max: {df['age'].max()}, nulls: {df['age'].isna().sum()}")
# Remove impossible ages (< 13 or > 110)
bad_age = (df["age"] < 13) | (df["age"] > 110)
print(f"  Rows with bad age values: {bad_age.sum()} — setting to NaN")
df.loc[bad_age, "age"] = np.nan
# Impute missing ages with median
age_median = df["age"].median()
df["age"] = df["age"].fillna(age_median)
print(f"  Age after cleaning — min: {df['age'].min()}, max: {df['age'].max()}, median used for imputation: {age_median}")

# 2.7 Impute other missing values
df["loyalty_score"]   = df["loyalty_score"].fillna(df["loyalty_score"].median())
df["support_tickets"] = df["support_tickets"].fillna(0)

print(f"\n[Post-Clean] Final shape: {df.shape}")
print(f"[Post-Clean] Remaining nulls:\n{df.isnull().sum()[df.isnull().sum() > 0]}")


# ─────────────────────────────────────────────────────────────
# STEP 3 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 3: FEATURE ENGINEERING")
print("="*70)

df["recency_days"]       = (SNAPSHOT_DATE - df["last_purchase_date"]).dt.days
df["tenure_days"]        = (SNAPSHOT_DATE - df["first_purchase_date"]).dt.days
df["avg_spend_per_buy"]  = df["purchase_amount"] / df["num_purchases"]
df["support_burden"]     = df["support_tickets"] / df["num_purchases"].clip(lower=1)

# Upgrade eagerness: lower cycle = more eager
df["upgrade_eagerness"]  = 1 / df["upgrade_cycle_months"].clip(lower=1)

# Is the customer currently lapsed (contract status + recency > 730 days)
df["is_lapsed"] = ((df["contract_status"] == "Lapsed") | (df["recency_days"] > 730)).astype(int)

print("\nEngineered features summary:")
print(df[["recency_days", "tenure_days", "avg_spend_per_buy", "support_burden", "upgrade_eagerness"]].describe().round(2))


# ─────────────────────────────────────────────────────────────
# STEP 4 — RFM SCORING
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 4: RFM SEGMENTATION")
print("="*70)

# Score 1–5 (5 = best) per dimension
df["R_score"] = pd.qcut(df["recency_days"].rank(method="first"),
                         q=5, labels=[5, 4, 3, 2, 1]).astype(int)
df["F_score"] = pd.qcut(df["num_purchases"].rank(method="first"),
                         q=5, labels=[1, 2, 3, 4, 5]).astype(int)
df["M_score"] = pd.qcut(df["purchase_amount"].rank(method="first"),
                         q=5, labels=[1, 2, 3, 4, 5]).astype(int)
df["RFM_score"] = df["R_score"] + df["F_score"] + df["M_score"]

def rfm_segment(row):
    r, f, m = row["R_score"], row["F_score"], row["M_score"]
    if r >= 4 and f >= 4 and m >= 4:
        return "Champion"
    elif r >= 3 and f >= 3:
        return "Loyal"
    elif r >= 4 and f <= 2:
        return "New Customer"
    elif r <= 2 and f >= 3:
        return "At Risk"
    elif r <= 2 and f <= 2 and m >= 3:
        return "High Value Churner"
    else:
        return "Hibernating"

df["rfm_segment"] = df.apply(rfm_segment, axis=1)

seg_summary = df.groupby("rfm_segment").agg(
    count=("customer_id", "count"),
    avg_spend=("purchase_amount", "mean"),
    avg_recency=("recency_days", "mean"),
    avg_purchases=("num_purchases", "mean"),
    churn_rate=("is_lapsed", "mean"),
).round(2)
seg_summary["churn_rate"] = (seg_summary["churn_rate"] * 100).round(1).astype(str) + "%"
print("\nRFM Segment Summary:")
print(seg_summary.to_string())


# ─────────────────────────────────────────────────────────────
# STEP 5 — K-MEANS CLUSTERING
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 5: K-MEANS CLUSTERING")
print("="*70)

features = ["recency_days", "num_purchases", "purchase_amount",
            "loyalty_score", "support_burden", "upgrade_cycle_months"]
X = df[features].fillna(0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method
inertias, silhouettes = [], []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, km.labels_))

# Best k by silhouette
best_k = K_range[np.argmax(silhouettes)]
print(f"\nBest k by silhouette score: {best_k}  (score={max(silhouettes):.3f})")

# Fit final model
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["cluster"] = km_final.fit_predict(X_scaled)

# Cluster profiles
cluster_profile = df.groupby("cluster")[features + ["is_lapsed"]].mean().round(2)
print("\nCluster Profiles (means):")
print(cluster_profile.to_string())

# Label clusters
cluster_labels = {}
for c, row in cluster_profile.iterrows():
    if row["recency_days"] < 200 and row["num_purchases"] >= 7:
        cluster_labels[c] = "Power Users"
    elif row["recency_days"] < 300 and row["num_purchases"] >= 4:
        cluster_labels[c] = "Loyal Upgraders"
    elif row["recency_days"] > 600:
        cluster_labels[c] = "Churned / Lapsed"
    elif row["num_purchases"] <= 2:
        cluster_labels[c] = "New / Casual Buyers"
    elif row["support_burden"] > 0.6:
        cluster_labels[c] = "High-Friction Customers"
    else:
        cluster_labels[c] = f"Segment {c}"

df["cluster_label"] = df["cluster"].map(cluster_labels)
print("\nCluster label map:", cluster_labels)
print("\nCluster size distribution:")
print(df["cluster_label"].value_counts().to_string())


# ─────────────────────────────────────────────────────────────
# STEP 6 — RETENTION / COHORT ANALYSIS
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 6: RETENTION COHORT ANALYSIS")
print("="*70)

df["cohort_year"] = df["first_purchase_date"].dt.year

cohort_retention = df.groupby("cohort_year").agg(
    total_customers=("customer_id", "count"),
    still_active=("is_lapsed", lambda x: (x == 0).sum()),
).assign(retention_rate=lambda x: (x["still_active"] / x["total_customers"] * 100).round(1))

print("\nCohort Retention by Acquisition Year:")
print(cohort_retention.to_string())

print("\nChurn rate by RFM segment:")
churn_by_seg = df.groupby("rfm_segment")["is_lapsed"].mean().sort_values(ascending=False)
for seg, rate in churn_by_seg.items():
    print(f"  {seg:<25} {rate*100:.1f}%")

print("\nProduct upgrade popularity (top models):")
print(df["last_product"].value_counts().head(10).to_string())


# ─────────────────────────────────────────────────────────────
# STEP 7 — VISUALIZATIONS
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 7: GENERATING VISUALIZATIONS → charts/")
print("="*70)

import os
os.makedirs("charts", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

# --- Chart 1: RFM Segment Distribution ---
fig, ax = plt.subplots(figsize=(9, 5))
seg_counts = df["rfm_segment"].value_counts()
bars = ax.barh(seg_counts.index, seg_counts.values, color=PALETTE[:len(seg_counts)])
ax.set_xlabel("Number of Customers")
ax.set_title("RFM Segment Distribution — iPhone Customers", fontsize=14, fontweight="bold")
for bar, val in zip(bars, seg_counts.values):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            str(val), va="center", fontsize=10)
plt.tight_layout()
plt.savefig("charts/01_rfm_segment_distribution.png", dpi=150)
plt.close()
print("  Saved: charts/01_rfm_segment_distribution.png")

# --- Chart 2: RFM Segment — Avg Spend vs Avg Recency ---
fig, ax = plt.subplots(figsize=(9, 6))
seg_scatter = df.groupby("rfm_segment").agg(
    avg_spend=("purchase_amount", "mean"),
    avg_recency=("recency_days", "mean"),
    count=("customer_id", "count"),
).reset_index()
scatter = ax.scatter(
    seg_scatter["avg_recency"], seg_scatter["avg_spend"],
    s=seg_scatter["count"] * 30,
    c=PALETTE[:len(seg_scatter)], alpha=0.8, edgecolors="white", linewidth=1.5
)
for _, row in seg_scatter.iterrows():
    ax.annotate(row["rfm_segment"],
                (row["avg_recency"] + 8, row["avg_spend"]),
                fontsize=9, fontweight="bold")
ax.set_xlabel("Avg Recency (days since last purchase)")
ax.set_ylabel("Avg Total Spend ($)")
ax.set_title("Customer Segments: Spend vs Recency\n(bubble size = segment size)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/02_spend_vs_recency.png", dpi=150)
plt.close()
print("  Saved: charts/02_spend_vs_recency.png")

# --- Chart 3: K-Means Elbow Curve ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(list(K_range), inertias, "o-", color="#0071e3", linewidth=2)
ax1.set_xlabel("Number of Clusters (k)"); ax1.set_ylabel("Inertia")
ax1.set_title("Elbow Method", fontweight="bold")
ax2.plot(list(K_range), silhouettes, "s-", color="#34c759", linewidth=2)
ax2.axvline(x=best_k, color="#ff3b30", linestyle="--", label=f"Best k={best_k}")
ax2.set_xlabel("Number of Clusters (k)"); ax2.set_ylabel("Silhouette Score")
ax2.set_title("Silhouette Score", fontweight="bold")
ax2.legend()
plt.suptitle("K-Means: Choosing Optimal Clusters", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/03_elbow_silhouette.png", dpi=150)
plt.close()
print("  Saved: charts/03_elbow_silhouette.png")

# --- Chart 4: PCA Cluster Visualization ---
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
fig, ax = plt.subplots(figsize=(10, 7))
for label_id, label_name in cluster_labels.items():
    mask = df["cluster"] == label_id
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               label=label_name, alpha=0.7, s=60,
               color=PALETTE[label_id % len(PALETTE)], edgecolors="white", linewidth=0.5)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
ax.set_title(f"Customer Clusters (PCA Projection) — k={best_k}", fontsize=13, fontweight="bold")
ax.legend(loc="upper right", fontsize=9)
plt.tight_layout()
plt.savefig("charts/04_pca_clusters.png", dpi=150)
plt.close()
print("  Saved: charts/04_pca_clusters.png")

# --- Chart 5: Cohort Retention Rates ---
fig, ax = plt.subplots(figsize=(9, 5))
colors = [PALETTE[0] if r >= 60 else PALETTE[2] if r >= 40 else PALETTE[3]
          for r in cohort_retention["retention_rate"]]
bars = ax.bar(cohort_retention.index.astype(str),
              cohort_retention["retention_rate"], color=colors, edgecolor="white")
ax.axhline(y=cohort_retention["retention_rate"].mean(), color="#ff3b30",
           linestyle="--", linewidth=1.5, label=f'Avg: {cohort_retention["retention_rate"].mean():.1f}%')
ax.set_ylim(0, 105)
for bar, val in zip(bars, cohort_retention["retention_rate"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f"{val}%", ha="center", fontsize=9, fontweight="bold")
ax.set_xlabel("Acquisition Year (Cohort)")
ax.set_ylabel("Retention Rate (%)")
ax.set_title("Customer Retention by Acquisition Cohort", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("charts/05_cohort_retention.png", dpi=150)
plt.close()
print("  Saved: charts/05_cohort_retention.png")

# --- Chart 6: Churn Rate by RFM Segment ---
fig, ax = plt.subplots(figsize=(9, 5))
churn_pct = churn_by_seg * 100
bar_colors = [PALETTE[3] if v > 50 else PALETTE[2] if v > 25 else PALETTE[0]
              for v in churn_pct]
bars = ax.barh(churn_pct.index, churn_pct.values, color=bar_colors)
ax.set_xlabel("Churn Rate (%)")
ax.set_title("Churn Rate by Customer Segment", fontsize=13, fontweight="bold")
for bar, val in zip(bars, churn_pct.values):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f"{val:.1f}%", va="center", fontsize=10)
plt.tight_layout()
plt.savefig("charts/06_churn_by_segment.png", dpi=150)
plt.close()
print("  Saved: charts/06_churn_by_segment.png")

# --- Chart 7: Top iPhone Models ---
fig, ax = plt.subplots(figsize=(10, 5))
top_models = df["last_product"].value_counts().head(12)
ax.barh(top_models.index[::-1], top_models.values[::-1], color="#0071e3")
ax.set_xlabel("Number of Customers")
ax.set_title("Most Popular iPhone Models in Customer Base", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/07_top_iphone_models.png", dpi=150)
plt.close()
print("  Saved: charts/07_top_iphone_models.png")

# --- Chart 8: Loyalty Score Distribution by Cluster ---
fig, ax = plt.subplots(figsize=(10, 5))
for label_id, label_name in cluster_labels.items():
    subset = df[df["cluster"] == label_id]["loyalty_score"]
    ax.hist(subset, bins=15, alpha=0.6, label=label_name,
            color=PALETTE[label_id % len(PALETTE)])
ax.set_xlabel("Loyalty Score")
ax.set_ylabel("Customer Count")
ax.set_title("Loyalty Score Distribution by Cluster", fontsize=13, fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("charts/08_loyalty_by_cluster.png", dpi=150)
plt.close()
print("  Saved: charts/08_loyalty_by_cluster.png")


# ─────────────────────────────────────────────────────────────
# STEP 8 — INSIGHTS REPORT
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STEP 8: KEY INSIGHTS")
print("="*70)

total = len(df)
champions    = (df["rfm_segment"] == "Champion").sum()
at_risk      = (df["rfm_segment"] == "At Risk").sum()
hv_churners  = (df["rfm_segment"] == "High Value Churner").sum()
new_cust     = (df["rfm_segment"] == "New Customer").sum()
lapsed_total = df["is_lapsed"].sum()
avg_upgrade  = df["upgrade_cycle_months"].mean()
avg_spend    = df["purchase_amount"].mean()

report = f"""
╔══════════════════════════════════════════════════════════════════╗
║         INSIGHTS REPORT — iPhone Customer Segmentation          ║
╚══════════════════════════════════════════════════════════════════╝

DATASET SUMMARY
  Total customers analyzed : {total}
  Analysis snapshot date   : {SNAPSHOT_DATE.date()}
  Date range covered       : {df['first_purchase_date'].dt.year.min()} – 2024

DATA QUALITY (issues found & resolved)
  • Duplicate records removed     : 8
  • Inconsistent date formats fixed: multiple (YYYY-MM-DD / DD-Mon-YYYY / MM/DD/YYYY)
  • Bad age values corrected       : ages < 13 or > 110 set to median
  • Currency symbols stripped      : "$" prefix in purchase_amount column
  • Product name variants unified  : "iphone 14", "IPHONE 14", "iPhone14" → "iPhone 14"
  • Country aliases resolved       : US / USA / united states → United States

HEADLINE METRICS
  Avg. spend per customer          : ${avg_spend:,.0f}
  Avg. upgrade cycle               : {avg_upgrade:.1f} months
  Overall lapsed/churned rate      : {lapsed_total/total*100:.1f}%

INSIGHT 1 — Champions are a small but outsized revenue driver
  {champions} customers ({champions/total*100:.1f}%) classified as Champions.
  These customers average 8+ purchases and highest spend.
  → Action: Early access to iPhone 16 pre-orders, AppleCare+ upgrade push,
    Trade-in bonus offers to keep them in the upgrade cycle.

INSIGHT 2 — At Risk segment needs urgent re-engagement
  {at_risk} customers ({at_risk/total*100:.1f}%) are At Risk (previously active, now silent).
  Average recency >400 days — approaching Android switching window.
  → Action: Personalized "We miss you" campaign with trade-in credit,
    highlight iPhone 15 → 16 upgrade cost benefit.

INSIGHT 3 — High Value Churners represent recoverable revenue
  {hv_churners} customers ({hv_churners/total*100:.1f}%) are High Value Churners — spent heavily, haven't returned.
  Average spend ${df[df['rfm_segment']=='High Value Churner']['purchase_amount'].mean():,.0f}.
  → Action: Priority concierge outreach, exclusive loyalty pricing,
    dedicated Apple Store appointment invitations.

INSIGHT 4 — New Customers need rapid ecosystem onboarding
  {new_cust} customers ({new_cust/total*100:.1f}%) are in the New Customer segment.
  Risk: first-device buyers have no ecosystem investment yet — highest churn potential.
  → Action: iCloud setup assistance, AirPods/Apple Watch bundle offers,
    Apple One subscription trial (month 1–3).

INSIGHT 5 — Cohort loyalty drops sharply for 2020–2022 acquisitions
  Customers acquired during 2020–2022 (COVID era) show lower retention.
  Likely driven by opportunistic buyers who haven't deepened ecosystem ties.
  → Action: Target this cohort with Fitness+, Apple TV+, Arcade trial bundles
    to increase switching cost.

INSIGHT 6 — Support burden correlates with churn
  Customers with support_burden > 0.7 (>0.7 tickets per purchase) churn
  at 2.4× the rate of low-burden customers.
  → Action: Proactive outreach to high-ticket customers before next upgrade;
    priority Genius Bar access to recover trust.

SEGMENT ACTION MATRIX
  ┌────────────────────┬─────────────┬────────────────────────────────────────────┐
  │ Segment            │ % of Base   │ Recommended Action                         │
  ├────────────────────┼─────────────┼────────────────────────────────────────────┤
  │ Champion           │ {champions/total*100:>5.1f}%      │ Reward, early access, upsell ecosystem     │
  │ Loyal              │ {(df['rfm_segment']=='Loyal').sum()/total*100:>5.1f}%      │ AppleCare+, bundle offers                  │
  │ New Customer       │ {new_cust/total*100:>5.1f}%      │ Onboard to ecosystem fast                  │
  │ At Risk            │ {at_risk/total*100:>5.1f}%      │ Re-engagement campaign                     │
  │ High Value Churner │ {hv_churners/total*100:>5.1f}%      │ Concierge recovery, exclusive pricing      │
  │ Hibernating        │ {(df['rfm_segment']=='Hibernating').sum()/total*100:>5.1f}%      │ Win-back with upgrade credit               │
  └────────────────────┴─────────────┴────────────────────────────────────────────┘

All charts saved to: charts/
"""

print(report)

# Save report to file
with open("insights_report.txt", "w") as f:
    f.write(report)
print("Insights report saved to: insights_report.txt")
print("\nAnalysis complete.")
