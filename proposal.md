# Customer Segmentation & Retention Analysis — Project Proposal
### Apple iPhone Device Customers

---

## 1. Business Problem

Apple's iPhone business generates significant recurring revenue through device upgrades, AppleCare+, accessories, and ecosystem lock-in (iCloud, App Store). However, not all customers behave the same way:

- Some upgrade every cycle; others stretch 3–4 years between purchases.
- Some customers defect to Android after one device.
- High-value customers churn silently — no complaint ticket, no survey response, just gone.

**The core question:** Can we identify which customers are at risk of churning, which are loyalists worth rewarding, and which dormant segments can be reactivated — before revenue is lost?

---

## 2. Objectives

| # | Objective | Success Metric |
|---|-----------|----------------|
| 1 | Segment customers into actionable groups | 4–6 stable clusters via K-Means / RFM |
| 2 | Identify churn risk customers | Precision ≥ 0.75 on churn label |
| 3 | Understand upgrade cycle behavior | Avg upgrade gap per segment |
| 4 | Recommend targeted retention strategies | Per-segment action plan |

---

## 3. Dataset Overview (Raw / Uncleaned)

**Source:** Simulated Apple iPhone purchase + CRM data
**File:** `data/iphone_customers_raw.csv`
**Rows:** ~200 customer records
**Known data quality issues to address:**

| Issue | Column(s) Affected |
|-------|--------------------|
| Missing values | `email`, `age`, `loyalty_score`, `support_tickets` |
| Inconsistent date formats | `first_purchase_date`, `last_purchase_date` |
| Duplicate records | `customer_id` collisions |
| Inconsistent product names | `last_product` (e.g. "iphone 14", "IPHONE 14", "iPhone14") |
| Inconsistent country names | `country` (e.g. "US", "USA", "United States") |
| Outliers / invalid values | `age` (< 10, > 100), `purchase_amount` (negative values) |
| Mixed numeric types | `purchase_amount` contains "$" symbols in some rows |

---

## 4. Methodology

```
Raw Data
   │
   ▼
[Step 1] Exploratory Data Analysis (EDA)
   │  - Shape, dtypes, null counts, value distributions
   │
   ▼
[Step 2] Data Cleaning & Preprocessing
   │  - Deduplication, null imputation, type standardization
   │  - Normalize categorical fields, fix date formats
   │  - Remove / cap outliers
   │
   ▼
[Step 3] Feature Engineering
   │  - Recency: days since last purchase
   │  - Frequency: total purchases
   │  - Monetary: total spend
   │  - Upgrade cycle length, support burden score
   │
   ▼
[Step 4] RFM Segmentation
   │  - Score customers 1–5 on R, F, M
   │  - Assign named segments (Champion, Loyal, At Risk, etc.)
   │
   ▼
[Step 5] K-Means Clustering
   │  - Elbow method to pick optimal k
   │  - PCA for 2D visualization
   │
   ▼
[Step 6] Retention / Cohort Analysis
   │  - Monthly cohort retention matrix
   │  - Churn rate by segment
   │
   ▼
[Step 7] Insights & Recommendations
```

---

## 5. Key Segments Expected

| Segment | Behavior | Retention Strategy |
|---------|----------|--------------------|
| **Champions** | Recent buyers, high spend, frequent upgrades | Early access to new iPhone drops, trade-in bonuses |
| **Loyal** | Regular upgraders, moderate spend | AppleCare+ bundles, loyalty discounts |
| **At Risk** | Previously active, now silent | Re-engagement campaigns, targeted promos |
| **Hibernating** | Long inactive, low spend | Win-back offer: upgrade credit |
| **New Customers** | First purchase recently | Onboarding: iCloud setup, accessory bundles |
| **High Value Churners** | Spent a lot, haven't returned | Priority outreach, concierge support |

---

## 6. Deliverables

- `data/iphone_customers_raw.csv` — Raw messy dataset
- `analysis.ipynb` — Full Jupyter notebook with code + inline charts
- `analysis.py` — Standalone Python script version
- `insights_report.md` — Plain-language findings for stakeholders

---

## 7. Tools & Libraries

```
Python 3.11+
pandas          — data wrangling
numpy           — numerical ops
matplotlib      — base plotting
seaborn         — statistical visualization
scikit-learn    — K-Means, PCA, preprocessing
```
