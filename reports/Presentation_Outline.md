# Zero Ball Knowledge — Virtual Player Scout (ZBK)
## Viva Presentation Outline (10 Slides)

---

### Slide 1: Title & Project Overview
- **Slide Content**:
  - **Title**: Virtual Player Scout (ZBK) — *Zero Ball Knowledge*
  - **Subtitle**: Data-Driven Tactical Recruitment, Market Valuation & Similarity Engine
  - **Tech Stack**: Python 3.13 | Scikit-Learn 1.10 | Pandas 3.1 | Streamlit 1.68 | Plotly 7.2 | BeautifulSoup4
- **Visual Placement**:
  - `[PASTE STREAMLIT SCREENSHOT #1: Full Virtual Player Scout (ZBK) Dashboard Header & Sidebar Controls]`
- **Speaker Notes**:
  - Introduce the goal: helping football managers and scouts without deep analytics expertise find players who match a specific tactical system, manager archetype, and transfer budget in seconds.

---

### Slide 2: Problem Statement & Objectives
- **Slide Content**:
  - **Challenges**: Fragmented positional CSV schemas (19 outfield vs. 13 GK stats), mismatched player names across FBref & FIFA, tactical mismatch in naive leaderboards, and live budget filtering resilience.
  - **Objectives**: Leakage-free preprocessing, 6 Tactical Fit Scores (0–100), 7 Manager Archetypes, tuned ML models (RF, GB, KNN, K-Means), cosine similarity matcher, and Streamlit UI with Transfermarkt live + FIFA fallback.
- **Visual Placement**:
  - Clean 3-pillar problem-to-solution summary graphic (no extra chart required).
- **Speaker Notes**:
  - Emphasize that raw sorting by goals or rating ignores tactical fit; a Low Block defender fails in a High Line. Highlight our end-to-end architecture from raw CSVs to live web app.

---

### Slide 3: Dataset & Data Cleaning Pipeline (`02_data_cleaning.ipynb`)
- **Slide Content**:
  - **Raw Data**: 6 positional CSVs (1,979 raw → **1,847 unique players** after 132 exact deduplications) + `fifa_players.csv` (17,954 rows).
  - **Key Engineering Fix**: Aligned **8** 12-element Goalkeeper rows by inserting `NaN` at index 4 (`Save% (Penalty Kicks)`) so columns 5–12 never shift.
  - **Multi-Tier Name Merge**: 1,306 / 1,847 matched across 4 tiers (`tier1_full`: 990, `tier2_short`: 223, `tier3_first_last`: 69, `tier4_fuzzy`: 24).
  - **Leakage Prevention**: Within-`Position_Group` median imputation; `StandardScaler` fitted **only** on the 70% training split (`1,292` rows, `72` features).
- **Visual Placement**:
  - `[INSERT EDA FIGURE: reports/figures/position_group_distribution.png]`
  - `[INSERT EDA FIGURE: reports/figures/fifa_match_coverage.png]`
- **Speaker Notes**:
  - Highlight the 12-element GK vector discovery (`Stefan Ortega` etc.) as a real-world scraping bug caught during inspection. Explain why IQR outliers (Haaland, Mbappé, Alisson) were logged and retained rather than dropped.

---

### Slide 4: Exploratory Data Analysis — Distributions & Relationships (`03_EDA.ipynb`)
- **Slide Content**:
  - **Right-Skewed Market Values**: Majority under €15M; elite outliers extend to €60M–€110M (`iqr_outlier_boxplots.png`).
  - **Positional Specialization**: `Forwards` lead `Non-Penalty xG`, `AtMid_Wingers` lead `Shot-Creating Actions` & `sprint_speed`, `FullBacks` & `Midfielders` lead `Tackles` & `stamina`.
  - **Age Valuation Curve**: Peak value occurs at ages 23–28; `Non-Penalty xG` correlates strongly with `Non-Penalty Goals`.
- **Visual Placement**:
  - `[INSERT EDA FIGURE: reports/figures/eda_histograms_key_metrics.png]`
  - `[INSERT EDA FIGURE: reports/figures/eda_scatter_relationships.png]`
- **Speaker Notes**:
  - Point out how analyzing outfielders and goalkeepers on their applicable subsets prevents cross-role `0.0` fills from distorting correlations and histograms.

---

### Slide 5: Exploratory Data Analysis — Correlations & Role Profiles (`03_EDA.ipynb`)
- **Slide Content**:
  - **Outfield Attacking vs. Defensive Axes**: Strong correlation cluster among `Non-Penalty Goals`, `Non-Penalty xG`, `Shots Total`, and `Touches (Att Pen)`.
  - **Goalkeeper Sweeper Axis**: `Def. Actions Outside Pen. Area` correlates strongly with `Avg. Distance of Def. Actions`.
- **Visual Placement**:
  - `[INSERT EDA FIGURE: reports/figures/eda_correlation_heatmap.png]`
  - `[INSERT EDA FIGURE: reports/figures/eda_position_bar_charts.png]`
  - *(Optional backup slide: `reports/figures/eda_gk_correlation_heatmap.png` & `reports/figures/eda_boxplots_by_position.png`)*
- **Speaker Notes**:
  - Explain how these correlation patterns directly motivated the feature groupings used in our 6 Tactical Fit Scores and 7 Manager Archetypes.

---

### Slide 6: Feature Engineering — Tactical Fit & Archetypes (`04_feature_engineering.ipynb`)
- **Slide Content**:
  - **6 Tactical Fit Scores (0–100)**: `Gegenpress`, `Possession Play`, `Counter Attack`, `Low Block`, `High Line`, `Mid Block` (role-aware averages of per-90 percentiles + FIFA physical stats).
  - **7 Manager Archetypes (`1,847 x 91` -> `data/featured_players.csv`)**: `Box-to-Box Engine` (407), `Ball-Playing Defender` (362), `Overlapping/Inverted Fullback` (343), `Deep-Lying Playmaker` (246), `Inside Forward` (235), `Sweeper Keeper` (133), `Pressing/Target Forward` (121).
- **Visual Placement**:
  - `[INSERT FEATURE FIGURE: reports/figures/fe_tactical_styles_heatmap.png]`
  - `[INSERT FEATURE FIGURE: reports/figures/fe_archetype_distribution.png]`
- **Speaker Notes**:
  - Explain how styles spanning outfielders and GKs (`Possession Play`, `Low Block`, `High Line`) score both groups fairly on `[0, 100]` using role-applicable metrics.

---

### Slide 7: Modeling Pipeline & Clustering (`src/train.py`, `src/matcher.py`)
- **Slide Content**:
  - **Data Split**: Stratified **70% Train (1,292) / 15% Validation (277) / 15% Test (278)** on `Tactical_Archetype`.
  - **K-Means (`PCA(4) + KMeans`)**: Best `k=4` — Train/Test Silhouette `0.2860` / `0.2719` (`+1.41%` gap), Davies-Bouldin `1.1079` / `1.1252`.
  - **Supervised Tuning**: 5-fold CV (`RandomizedSearchCV` / `GridSearchCV`) on `Random Forest`, `Gradient Boosting`, and `KNN` (`weights="uniform"`), excluding engineered targets to prevent leakage.
  - **Cosine-Similarity `TacticalMatcher`**: Built on raw per-90 + `Style_*` vectors (`Test Precision@5 = 0.6763`).
- **Visual Placement**:
  - `[INSERT ARCHITECTURE DIAGRAM OR TABLE OF TUNED HYPERPARAMETERS FROM src/train.py]`
- **Speaker Notes**:
  - Emphasize zero target leakage: classifiers never see `Style_*` or `Archetype_*` columns, and `TacticalMatcher` uses raw per-90 stats so forwards don't match fullbacks on within-position percentiles.

---

### Slide 8: Model Evaluation — Train vs. Test Generalization
- **Slide Content**:
  - **Archetype Classification**:
    - `Random Forest` *(Best Val)*: Train/Test F1 `0.9745` / `0.8914`, ROC-AUC `0.9907`, P@5 `1.0000`.
    - `Gradient Boosting`: Train/Test F1 `0.9636` / `0.9025`, ROC-AUC `0.9907`, P@5 `1.0000`.
    - `KNN`: Train/Test F1 `0.9266` / `0.9027` (`+2.39%` gap), ROC-AUC `0.9860`.
  - **Market Value Regression (`value_euro`)**:
    - `Gradient Boosting` *(Best Val)*: Train/Test $R^2$ `0.9888` / `0.9681` (`+2.07%` gap), Test MAE `€953.7k`, Test RMSE `€2.37M`.
    - `Random Forest`: Test $R^2$ `0.9571` (`+2.89%` gap); `KNN`: Test $R^2$ `0.6262`.
- **Visual Placement**:
  - `[INSERT TABLE / SCREENSHOT OF reports/evaluation_metrics.csv & reports/test_results.txt]`
- **Speaker Notes**:
  - Discuss why `Gradient Boosting` excels on tabular market value ($R^2 = 0.9681$), why relative MAE/RMSE gaps exceed 5% due to high-value outliers, and why `KNN` shows the lowest classification F1 gap (`+2.39%`).

---

### Slide 9: Live Dashboard Demo & Domain Sanity Tests (`app.py`, `src/predict.py`)
- **Slide Content**:
  - **Recommendation Engine**: Blends `Style_Fit_Score` (40%), `Archetype` match + classifier probability (35%), percentile cosine similarity (25%), and manager custom notes.
  - **Resilient Valuation**: Transfermarkt search (`requests` + `BeautifulSoup`, 4s timeout) with automatic `value_euro` fallback.
  - **Verified Sanity Tests (`reports/test_results.txt`)**:
    - Test 1 (`CenterBacks` / `High Line` / `Ball-Playing Defender` / `<= €40M`): 10/10 fit (`Kim Min-jae`, `Castello Lukeba`).
    - Test 2 (`Forwards` / `Counter Attack` / `Inside Forward` / `<= €25M`): 8/10 fit (`Christopher Nkunku`, `Cameron Archer`).
    - Test 3 (`Midfielders` / `Possession Play` / `Deep-Lying Playmaker` / `<= €5M`): 1/10 fit (`Enzo Fernández`, `€1.50M`).
- **Visual Placement**:
  - `[PASTE STREAMLIT SCREENSHOT #2: Optimal Signings Comparison Table with Budget Filter & Transfermarkt Links]`
  - `[PASTE STREAMLIT SCREENSHOT #3: Plotly Radar Chart (Player vs. Ideal Style Profile) & Cosine Alternatives Table]`
- **Speaker Notes**:
  - Walk through a live query in `app.py` (or the 3 sanity tests), pointing out the interactive Radar Chart comparing a shortlisted player's per-90 percentiles directly against the ideal playing style template.

---

### Slide 10: Limitations, Future Scope & Conclusion
- **Slide Content**:
  - **Limitations**: Older FIFA fallback edition (`541` unmatched FBref players receive positional medians, e.g., `Lionel Messi` / `Enzo Fernández`), Transfermarkt rate-limiting in automated scraping.
  - **Future Scope**: Token-set fuzzy name matching, log-transformed target regression (`log1p`), UEFA league-strength coefficients & contract expiry weighting.
  - **Conclusion**: Production-ready, modular scouting pipeline (`Test ROC-AUC = 0.9907`, `Test R2 = 0.9681`) packaged with pinned dependencies and `< 50 MB` repo footprint.
- **Visual Placement**:
  - `[PASTE STREAMLIT SCREENSHOT #4: Over-Budget Shortlist Expander / Alternative Player Lookup]`
- **Speaker Notes**:
  - Conclude cleanly and invite viva questions on data leakage prevention, 12-element GK alignment, hyperparameter tuning, or the Transfermarkt fallback architecture.
