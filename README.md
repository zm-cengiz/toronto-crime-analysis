# Toronto Major Crime Indicators — Association & Clustering Analysis

This is a data mining analysis  of the Toronto Police Service Major Crime Indicators (MCI) dataset using association rules and clustering to find any patterns in reported crime.

Course project for CPS844 (Data Mining), Toronto Metropolitan University.

## Overview

The MCI dataset contains 464,546 records of crimes reported to Toronto Police Service. This project applies three techniques:

- **Association analysis (Apriori)** — to find out a relation between location, time, and division to crime type
- **Spatial clustering (DBSCAN)** — to identify geographic crime hotspots
- **Temporal clustering (K-Means)** — groups crimes by hour, day-of-week, and month

## Key Findings

**Association rules:**

| Antecedent | Consequent | Support | Confidence | Lift |
|---|---|---|---|---|
| D23, Outside | Auto Theft | 0.014 | 0.617 | 3.60 |
| Night, Commercial | Break and Enter | 0.035 | 0.565 | 3.12 |
| Educational | Assault, Afternoon | 0.012 | 0.451 | 2.81 |
| Outside, D32 | Auto Theft | 0.011 | 0.469 | 2.74 |
| Morning, House | Break and Enter | 0.014 | 0.452 | 2.50 |

**Spatial clustering:** DBSCAN identified 10 clusters. One cluster covers the Toronto core; smaller clusters in suburban divisions are dominated by Auto Theft.

**Temporal clustering:** K-Means (k=6) found six time-based crime patterns, including late-night weekends, mid-week afternoons, and evening clusters that shift with the seasons.

## Methods

### Preprocessing
- Dropped redundant identifier, report-date, and police-code columns
- Removed rows with nulls in key fields and `PREMISES_TYPE = "Other"`
- Filtered coordinates to Toronto bounding box (lat 43.5–43.9, long -79.7 to -79.1)
- Engineered `HOUR_BIN` (Morning/Afternoon/Evening/Night) and `IS_WEEKEND` features

### Association Analysis
Apriori (`apyori`) on a stratified 50,000-record sample. Item set: `CSI_CATEGORY`, `PREMISES_TYPE`, `HOUR_BIN`, `OCC_DOW`, `DIVISION`, `IS_WEEKEND`.

### Spatial Clustering
DBSCAN on standardized lat/long coordinates of a 50,000-record sample. DBSCAN was chosen over K-Means because crime hotspots vary in density and shape.

### Temporal Clustering
K-Means on standardized `OCC_HOUR`, `DOW_NUM`, and `MONTH_NUM`. Optimal k selected via silhouette score (k=2 to 6 tested).

## Repo Contents

```
.
├── script_ZehraCengiz.py       # Full analysis pipeline
├── report_ZehraCengiz.pdf      # Written report
├── spatial_clusters.png        # DBSCAN output
├── temporal_clusters.png       # K-Means hour distributions
└── README.md
```

> Note: The raw dataset is not included due to size. Download it from the [Toronto Police Public Safety Data Portal](https://data.torontopolice.on.ca/) and place `Major_Crime_Indicators_Open_Data.csv` in the project root before running.

## Running It

Requires Python 3.8+.

```bash
pip install pandas numpy matplotlib scikit-learn apyori
python script_ZehraCengiz.py
```

Outputs: `spatial_clusters.png`, `temporal_clusters.png`, and console-printed rules and cluster summaries.

## Tech Stack

Python, pandas, NumPy, scikit-learn (DBSCAN, K-Means, StandardScaler, silhouette_score), apyori, matplotlib.

## References

1. Boba, R. (2001). *Introductory Guide to Crime Analysis and Mapping*. Police Foundation.
2. Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd ed.). Pearson.
