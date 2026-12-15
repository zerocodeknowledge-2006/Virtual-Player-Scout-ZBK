# Zero Ball Knowledge — Virtual Player Scout (ZBK)
## Technical Project Report

---

## Chapter 1: Introduction

Modern football recruitment has shifted from purely subjective eye-test scouting toward quantitative, data-driven player evaluation. Clubs across Europe's top leagues collect high-granularity per-90 event statistics (expected goals, progressive passes, shot-creating actions, defensive pressures, and goalkeeper post-shot expected goals) alongside financial valuation and physical attribute records. However, raw statistical tables remain inaccessible to non-technical stakeholders, and simple leaderboard sorting ignores tactical fit, positional role differences, and budget constraints.

**Zero Ball Knowledge — Virtual Player Scout (ZBK)** is an end-to-end machine learning scouting and recruitment platform designed to bridge this gap. Given a manager's positional requirement, team playing style, tactical archetype, custom scouting notes, and maximum transfer budget, the system ranks optimal player signings using trained classification, regression, clustering, and cosine-similarity models, enriches shortlisted candidates with live Transfermarkt valuations (with automatic FIFA fallback), and visualizes each player's positional percentile profile against an ideal tactical template in an interactive Streamlit dashboard (`app.py`).

---

## Chapter 2: Problem Statement

Football clubs—especially budget-constrained mid-table and developmental teams—face three recurring recruitment bottlenecks:
1. **Fragmented Data Schemas**: Positional performance datasets separate outfielders (19 metrics) from goalkeepers (13 metrics, with occasional missing penalty-kick entries), while financial and physical attributes reside in external player databases using inconsistent naming conventions (`L. Messi` vs. `Lionel Messi`, accented characters, or mononyms).
2. **Tactical Mismatch**: High-performing players in one tactical system (e.g., a Low Block center-back) frequently underperform in another (e.g., a High Line system requiring recovery pace and progressive passing). Traditional scouting filters lack unified style-fit scoring.
3. **Budget & Valuation Opacity**: Transfer fees fluctuate rapidly relative to static game databases, and naive budget filtering without fallback resilience fails when external market-value endpoints rate-limit or time out.

---

## Chapter 3: Objectives & Literature Review

### 3.1 Project Objectives
- Build a reproducible preprocessing pipeline (`src/preprocessing.py`, `notebooks/02_data_cleaning.ipynb`) to unpack nested FBref attribute/percentile vectors, align 12-element goalkeeper rows, merge FIFA physical/financial attributes via multi-tier name normalization, impute missing values without cross-role distortion, and fit a leakage-free `StandardScaler` on a 70% stratified training split.
- Conduct comprehensive Exploratory Data Analysis (`notebooks/03_EDA.ipynb`) and engineer 6 composite **Tactical Fit Scores (0–100)** plus 7 **Manager Tactical Archetypes** (`src/feature_engineering.py`, `notebooks/04_feature_engineering.ipynb`).
- Train, tune, and compare **K-Means Clustering**, **Random Forest**, **Gradient Boosting**, and **KNN** across a strict **70% Train / 15% Validation / 15% Test** split (`src/train.py`), alongside a **Cosine-Similarity Tactical Matcher** (`src/matcher.py`).
- Verify model generalization and domain sanity (`src/verify_project.py`) and deploy the interactive **Virtual Player Scout (ZBK)** web application (`src/predict.py`, `app.py`) with live Transfermarkt lookup and automatic FIFA fallback.

### 3.2 Literature & Industry Context
- **Per-90 Standardization & Percentile Scouting (FBref / StatsBomb)**: Normalizing event counts per 90 minutes and converting them to within-position percentiles reduces minutes-played bias and enables cross-league comparison.
- **Cosine Similarity for Player Retrieval**: Vector-space cosine similarity on standardized performance vectors is widely used in recruitment analytics to identify budget-friendly "style twins" for expensive stars.
- **Tree Ensembles vs. Distance Methods on Tabular Football Data**: Gradient Boosted Decision Trees and Random Forests capture non-linear interactions between age, overall rating, wage, and on-pitch output far more effectively than unweighted Euclidean KNN for skewed market-value distributions.

---

## Chapter 4: Dataset Description

All raw files are stored in `data/raw/`:
- **Positional FBref CSVs (6 files, 1,979 raw rows → 1,847 unique player records after removing 132 exact duplicates)**:
  - `AtMid_Wingers.csv`: 317 raw / 290 retained
  - `CenterBacks.csv`: 382 raw / 362 retained
  - `Forwards.csv`: 278 raw / 251 retained
  - `FullBacks.csv`: 365 raw / 343 retained
  - `GoalKeepers.csv`: 138 raw / 133 retained
  - `Midfielders.csv`: 499 raw / 468 retained
- **`ATTRIBUTE NAMES.txt`**: Defines **19 `NON-GK`** attributes (`Non-Penalty Goals`, `Non-Penalty xG`, `Shots Total`, `Assists`, `xAG`, `npxG + xAG`, `Shot-Creating Actions`, `Passes Attempted`, `Pass Completion %`, `Progressive Passes`, `Progressive Carries`, `Successful Take-Ons`, `Touches (Att Pen)`, `Progressive Passes Rec`, `Tackles`, `Interceptions`, `Blocks`, `Clearances`, `Aerials won`) and **13 `GK`** attributes (`PSxG-GA`, `Goals Against`, `Save Percentage`, `PSxG/SoT`, `Save% (Penalty Kicks)`, `Clean Sheet Percentage`, `Touches`, `Launch %`, `Goal Kicks`, `Avg. Length of Goal Kicks`, `Crosses Stopped %`, `Def. Actions Outside Pen. Area`, `Avg. Distance of Def. Actions`).
- **`fifa_players.csv`**: 17,954 player records providing `value_euro`, `wage_euro`, `age`, `overall_rating`, `potential`, `acceleration`, `sprint_speed`, and `stamina` (excluded from git tracking via `.gitignore` due to size while cleaned/featured derivatives remain tracked).
- **`NAME_DB.csv`**: 2,889 player reference names and FBref profile links.

---

## Chapter 5: System Architecture

```mermaid
flowchart LR
    A["data/raw/ (6 Positional CSVs, ATTRIBUTE NAMES.txt, fifa_players.csv)"] --> B["src/preprocessing.py & 02_data_cleaning.ipynb"]
    B --> C["data/cleaned_data.csv (1,847 x 75) & models/scaler.pkl"]
    C --> D["03_EDA.ipynb -> reports/figures/"]
    C --> E["src/feature_engineering.py & 04_feature_engineering.ipynb"]
    E --> F["data/featured_players.csv (1,847 x 91)"]
    F --> G["src/train.py & src/matcher.py (70/15/15 Split)"]
    G --> H["models/trained_model.pkl & reports/evaluation_metrics.csv"]
    H --> I["src/verify_project.py -> reports/test_results.txt"]
    H --> J["src/predict.py (Ranking + Transfermarkt Live / FIFA Fallback)"]
    J --> K["app.py — Virtual Player Scout (ZBK) Streamlit Dashboard"]
```

---

## Chapter 6: Data Preprocessing

Implemented in `src/preprocessing.py` and documented in `notebooks/02_data_cleaning.ipynb`:
1. **Unpacking Nested Vectors (`ast.literal_eval`)**: Parses stringified `Attribute Vector` and `Percentiles` lists into named feature columns (`<Attr>` and `<Attr>_pct`).
2. **12-Element Goalkeeper Vector Alignment**: Inspection of `GoalKeepers.csv` revealed 8 goalkeepers (`Julen Agirrezabala`, `Rubén Blanco`, `Aitor Fernández`, `Álvaro Fernández`, `Andriy Lunin`, `Edouard Mendy`, `Stefan Ortega`, `Samuele Perisan`) with 12-element vectors because FBref omits `Save% (Penalty Kicks)` (index 4) when zero penalties are faced. Inserting `np.nan` at index 4 before unpacking prevents off-by-one shifts across columns 5–12 (`Clean Sheet Percentage` through `Avg. Distance of Def. Actions`).
3. **Deduplication & Multi-Tier FIFA Name Merging**: Removed 132 exact `(Name, Attribute Vector)` duplicates while retaining distinct players sharing names across or within roles. Unicode `NFKD` ASCII folding and punctuation normalization matched **1,306 / 1,847** players (`tier1_full`: 990, `tier2_short`: 223, `tier3_first_last`: 69, `tier4_fuzzy`: 24; 541 unmatched).
4. **Missing Value Imputation & IQR Outlier Retention**: Imputed genuine missing values (8 GK penalty-kick slots and unmatched/null FIFA attributes) via **within-`Position_Group` medians** and filled cross-role structural columns with `0.0` (`0` remaining `NaN`s). Audited `1.5 * IQR` bounds across all 72 numeric features (1,900 outlier observations flagged) while retaining all elite performers (e.g., Haaland, Mbappé, Alisson) in `data/cleaned_data.csv` (`1,847 x 75`).
5. **Leakage-Free Scaling**: Fitted `StandardScaler` exclusively on the 70% stratified training split (`1,292` rows) across 72 features and saved it to `models/scaler.pkl`.

**Saved Preprocessing Figures (`reports/figures/`)**:
- `position_group_distribution.png` — Player counts across the 6 `Position_Group` categories after deduplication.
- `fifa_match_coverage.png` — Resolution tier breakdown for the FIFA merge.
- `iqr_outlier_boxplots.png` — Positional outlier distributions showing retained elite performers.

---

## Chapter 7: Exploratory Data Analysis (EDA)

Implemented in `notebooks/03_EDA.ipynb` across applicable player subsets, with all charts saved in `reports/figures/`:
- **Histograms (`eda_histograms_key_metrics.png`)**: `value_euro` is strongly right-skewed (most squad players under €15M, elite stars extending past €60M–€110M); outfield `Non-Penalty Goals` is right-skewed while `Passes Attempted` is roughly bell-shaped; goalkeeper `PSxG-GA` centers near `0.0`.
- **Box Plots (`eda_boxplots_by_position.png`)**: `AtMid_Wingers` and `FullBacks` show the highest median `sprint_speed`; `Forwards` dominate `Non-Penalty xG`; `FullBacks` and `Midfielders` lead `Tackles` and `stamina`.
- **Scatter Plots (`eda_scatter_relationships.png`)**: Confirms strong positive linear alignment between `Non-Penalty xG` and `Non-Penalty Goals`, creative separation in `Progressive Passes` vs. `xAG`, peak market valuation in ages 23–28, and high-upside youth separation in `overall_rating` vs. `potential`.
- **Correlation Heatmaps (`eda_correlation_heatmap.png`, `eda_gk_correlation_heatmap.png`)**: Captures positive attacking clusters (`Non-Penalty Goals`, `Non-Penalty xG`, `Shots Total`, `Touches (Att Pen)`), positive valuation correlation with `Passes Attempted` and `Progressive Passes`, and a strong sweeper-keeper axis between `Def. Actions Outside Pen. Area` and `Avg. Distance of Def. Actions`.
- **Position Bar Charts (`eda_position_bar_charts.png`)**: Summarizes mean specialization across roles (`Forwards` in goals, `AtMid_Wingers` in shot-creating actions and market value, `Midfielders` in progressive passes, `FullBacks` in tackles, `CenterBacks` in clearances).

---

## Chapter 8: Methodology & Feature Engineering

Implemented in `src/feature_engineering.py` and `notebooks/04_feature_engineering.ipynb` to produce `data/featured_players.csv` (`1,847 x 91`):

### 8.1 Composite Tactical Fit Scores (0–100)
Using per-90 percentiles (`*_pct`) and FIFA physical attributes (`acceleration`, `sprint_speed`, `stamina`), with role-applicable averaging for styles spanning outfielders and goalkeepers:
1. **Gegenpress** (`min=9.00, mean=55.66, max=91.20`): `Tackles`, `Interceptions`, `Touches (Att Pen)`, `sprint_speed`, `stamina`.
2. **Possession Play** (`min=1.00, mean=47.77, max=99.00`): `Passes Attempted`, `Pass Completion %`, `Progressive Passes`, `Progressive Passes Rec`, `Def. Actions Outside Pen. Area`.
3. **Counter Attack** (`min=7.29, mean=52.46, max=96.14`): `Progressive Carries`, `Successful Take-Ons`, `Non-Penalty xG`, `xAG`, `Shot-Creating Actions`, `acceleration`, `sprint_speed`.
4. **Low Block** (`min=1.00, mean=50.31, max=97.50`): `Clearances`, `Blocks`, `Aerials won`, `Tackles`, `Save Percentage`, `Crosses Stopped %`.
5. **High Line** (`min=12.00, mean=55.39, max=93.67`): `Interceptions`, `Progressive Passes`, `Def. Actions Outside Pen. Area`, `Avg. Distance of Def. Actions`, `sprint_speed`.
6. **Mid Block** (`min=0.00, mean=45.95, max=94.00`): `Interceptions`, `Tackles`, `Pass Completion %`, `Progressive Carries`, `Blocks`.

### 8.2 Manager Tactical Archetypes
Engineered 7 weighted continuous archetype scores (`0–100`) and assigned `Tactical_Archetype` within position-compatible roles:
- `Box-to-Box Engine` (407 players)
- `Ball-Playing Defender` (362 players)
- `Overlapping/Inverted Fullback` (343 players)
- `Deep-Lying Playmaker` (246 players)
- `Inside Forward` (235 players)
- `Sweeper Keeper` (133 players)
- `Pressing/Target Forward` (121 players)

**Saved Feature Engineering Figures (`reports/figures/`)**:
- `fe_tactical_styles_heatmap.png` — Mean Tactical Fit Score by `Position_Group`.
- `fe_archetype_distribution.png` — Counts and fit score distributions across the 7 archetypes.

---

## Chapter 9: Model Implementation

Implemented in `src/train.py`, `src/matcher.py`, and `src/predict.py`:
- **Stratified 70/15/15 Split**: `1,292` Train / `277` Validation / `278` Test (`stratify=Tactical_Archetype`, `random_state=42`).
- **K-Means Clustering**: `StandardScaler -> PCA(4) -> KMeans` swept over `k = 4..8` on tactical style/archetype vectors (`k=4` selected on Validation Silhouette).
- **Supervised Models (Tuned with 5-Fold CV via `RandomizedSearchCV` / `GridSearchCV`)**:
  - **Classification (`Tactical_Archetype`)**: `Random Forest`, `Gradient Boosting`, and `KNN` (`weights="uniform"`) trained on base FBref + physical features (strictly excluding `Style_*`, `Archetype_*`, `value_euro`, and `wage_euro` to prevent target leakage).
  - **Regression (`value_euro`)**: `Random Forest`, `Gradient Boosting`, and `KNN` (`weights="uniform"`) trained on base features + `wage_euro`.
- **Cosine-Similarity `TacticalMatcher` (`src/matcher.py`)**: Fits `StandardScaler` on Train raw per-90 and `Style_*` features for cosine retrieval; bundled with all pipelines into `models/trained_model.pkl`.
- **Recommendation & Transfermarkt Pipeline (`src/predict.py` + `app.py`)**: Combines `Style_Fit_Score` (40%), `Archetype_Score` + classifier probability (35%), percentile cosine similarity against an ideal style benchmark (25%), and optional keyword note boosts; queries Transfermarkt search (`requests` + `BeautifulSoup`, 4-second timeout) with automatic fallback to `value_euro` before budget filtering and Plotly Radar visualization.

---

## Chapter 10: Results & Discussion

All figures below come directly from `reports/evaluation_metrics.csv` and `reports/test_results.txt` (generated by `src/verify_project.py`).

### 10.1 Classification & Tactical Retrieval (Train vs. Validation vs. Test)

| Task / Model | Train F1 | Val F1 | Test F1 | F1 Gap (Tr–Te) | Train P@5 | Test P@5 | Train ROC-AUC | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** *(Best Val)* | 0.9745 | 0.9313 | 0.8914 | +8.31% *(Flag)* | 1.0000 | 1.0000 | 0.9992 | 0.9907 |
| **Gradient Boosting** | 0.9636 | 0.9131 | 0.9025 | +6.11% *(Flag)* | 1.0000 | 1.0000 | 0.9988 | 0.9907 |
| **KNN (`weights="uniform"`)** | 0.9266 | 0.8812 | 0.9027 | +2.39% *(OK)* | 1.0000 | 1.0000 | 0.9935 | 0.9860 |
| **TacticalMatcher (Cosine)** | — | — | — | — | 0.7633 | 0.6763 | — | — |

### 10.2 Market Value Estimation (Train vs. Validation vs. Test)

| Model | Train MAE (€) | Test MAE (€) | Train RMSE (€) | Test RMSE (€) | Train $R^2$ | Val $R^2$ | Test $R^2$ | $R^2$ Gap (Tr–Te) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** *(Best Val)* | 630,172.99 | 953,665.92 | 1,159,431.60 | 2,371,970.75 | 0.9888 | 0.9756 | 0.9681 | +2.07% *(OK)* |
| **Random Forest** | 544,119.99 | 994,833.81 | 1,300,971.00 | 2,753,249.73 | 0.9860 | 0.9673 | 0.9571 | +2.89% *(OK)* |
| **KNN (`weights="uniform"`)** | 3,228,299.98 | 4,173,769.27 | 5,581,577.38 | 8,125,018.84 | 0.7416 | 0.5506 | 0.6262 | +11.54% *(Flag)* |

### 10.3 K-Means Clustering Generalization (`k = 4`)
- **Silhouette Score**: Train `0.2860` | Validation `0.2774` | Test `0.2719` (`+1.41%` gap, `[OK]`).
- **Davies-Bouldin Index**: Train `1.1079` | Validation `1.1425` | Test `1.1252`.

### 10.4 Discussion of Generalization & >5% Gap Flags
- `Gradient Boosting` achieves the strongest Test $R^2$ (`0.9681`, gap `+2.07%`) and lowest Test MAE (`€953.7k`) for market value, while `KNN` suffers on mixed-scale tabular valuation (`R2 = 0.6262`) due to isotropic distance dilution across 73 features.
- Although $R^2$ gaps for tree regressors remain under 3%, relative MAE/RMSE gaps (`33.9%–52.8%`) exceed 5% because a small number of high-value Test outliers disproportionately affect absolute Euro errors.
- On classification, `KNN` exhibits the smallest F1 generalization gap (`+2.39%`), whereas `Random Forest` (`+8.31%`) and `Gradient Boosting` (`+6.11%`) maintain strong Test ROC-AUC (`0.9907`) and `1.0000` Precision@5.

### 10.5 Domain Sanity Tests (`src/verify_project.py` → `reports/test_results.txt`)
All 3 tests executed programmatically through `src/predict.py` passed (`Status: PASS`, falling back cleanly to `FIFA Fallback` in the offline sandbox):
1. **Test 1 — `CenterBacks` + `High Line` + `Ball-Playing Defender` + Budget `€40M`**: 10 shortlisted, 10 within budget. Top 5: `Kim Min-jae` (`86.31`, `€0.40M`), `Castello Lukeba` (`85.65`, `€6.00M`), `Sinaly Diomande` (`85.55`, `€6.00M`), `Malang Sarr` (`85.53`, `€8.50M`), `Benoît Badiashile` (`84.85`, `€6.00M`).
2. **Test 2 — `Forwards` + `Counter Attack` + `Inside Forward` + Budget `€25M`**: 10 shortlisted, 8 within budget. Top 5: `Christopher Nkunku` (`88.51`, `€11.50M`), `Lionel Messi` (`87.33`, `€8.00M`), `Cameron Archer` (`86.28`, `€8.00M`), `Wesley Saïd` (`86.23`, `€5.50M`), `Mathys Tel` (`86.01`, `€8.00M`).
3. **Test 3 — `Midfielders` + `Possession Play` + `Deep-Lying Playmaker` + Budget `€5M`**: 10 shortlisted, 1 within budget: `Enzo Fernández` (`83.17`, `€1.50M`).

---

## Chapter 11: Limitations & Future Scope

### 11.1 Limitations
- **Temporal & Name-Matching Drift in FIFA Fallback**: `fifa_players.csv` reflects an older FIFA edition, and 541/1,847 FBref players (including multi-surname names such as `Lionel Andrés Messi Cuccittini` vs. `Lionel Messi`, and newer breakout players such as `Enzo Fernández`) received `Position_Group` median fallback values (`overall_rating=75.0`, `value_euro=€8.0M`).
- **Live Scraping Rate Limits**: Transfermarkt's search endpoint may throttle automated requests (`HTTP 403/429`) or time out beyond 4 seconds, triggering fallback to static FIFA valuations.
- **Notebook Execution Scope**: `notebooks/05_model_training.ipynb` and `notebooks/06_model_evaluation.ipynb` were authored with full evaluation tables and plotting code, while model training and verification metrics were executed directly via `src/train.py` and `src/verify_project.py`.

### 11.2 Future Scope
- Integrate an updated Transfermarkt/API valuation cache or fuzzy token-set matching (`token_set_ratio`) to eliminate multi-surname mismatches like `Lionel Messi`.
- Add log-transformed target regression (`TransformedTargetRegressor` with `log1p`) to reduce relative MAE/RMSE gaps on skewed market values.
- Incorporate multi-season injury history, contract expiration dates, and league strength coefficients (e.g., UEFA coefficient weighting) into tactical fit and valuation estimates.

---

## Chapter 12: Conclusion & References

### 12.1 Conclusion
**Virtual Player Scout (ZBK)** delivers a complete, leakage-free machine learning pipeline from raw positional vectors to budget-aware tactical recruitment. By combining role-aligned data cleaning, composite tactical style scoring, archetype classification (`Test ROC-AUC = 0.9907`), market value estimation (`Test R2 = 0.9681`), cosine-similarity player matching, and resilient live valuation lookup in an interactive Streamlit dashboard, the system empowers managers and scouts to identify optimal, affordable signings in seconds.

### 12.2 References
1. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.
2. FBref / StatsBomb Football Scouting & Per-90 Percentile Methodology.
3. FIFA Player Attributes Dataset (`data/raw/fifa_players.csv`).
4. Streamlit, Plotly, Pandas, NumPy, and BeautifulSoup4 Official Documentation.
