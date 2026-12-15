"""Data cleaning, FIFA attribute merging, imputation, outlier logging, and scaling
pipeline for Zero Ball Knowledge.
"""

from __future__ import annotations

import ast
import difflib
import logging
import pickle
import re
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "cleaned_data.csv"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.pkl"

POSITIONAL_FILES: dict[str, str] = {
    "AtMid_Wingers": "AtMid_Wingers.csv",
    "CenterBacks": "CenterBacks.csv",
    "Forwards": "Forwards.csv",
    "FullBacks": "FullBacks.csv",
    "GoalKeepers": "GoalKeepers.csv",
    "Midfielders": "Midfielders.csv",
}

FIFA_COLUMNS: list[str] = [
    "value_euro",
    "wage_euro",
    "age",
    "overall_rating",
    "potential",
    "acceleration",
    "sprint_speed",
    "stamina",
]

GK_MISSING_PK_INDEX = 4  # Index of 'Save% (Penalty Kicks)' in 13-element GK schema


def parse_attribute_names(attr_path: Path = RAW_DATA_DIR / "ATTRIBUTE NAMES.txt") -> tuple[list[str], list[str]]:
    """Parse NON-GK (19) and GK (13) attribute names from ATTRIBUTE NAMES.txt."""
    text = attr_path.read_text(encoding="utf-8")
    non_gk_match = re.search(r"^\s*NON-GK\s*(\[.*?\])\s*^\s*GK\b", text, flags=re.DOTALL | re.MULTILINE)
    gk_match = re.search(r"^\s*GK\s*(\[.*?\])\s*$", text, flags=re.DOTALL | re.MULTILINE)
    if not non_gk_match or not gk_match:
        raise ValueError(f"Could not parse NON-GK and GK lists from {attr_path}")

    non_gk_attrs: list[str] = ast.literal_eval(non_gk_match.group(1))
    gk_attrs: list[str] = ast.literal_eval(gk_match.group(1))
    return non_gk_attrs, gk_attrs


def _align_vector(vec: list[float], expected_len: int, is_gk: bool) -> list[float]:
    """Align unpacked vector length, inserting NaN at index 4 for 12-element GK rows."""
    if len(vec) == expected_len:
        return list(vec)
    if is_gk and expected_len == 13 and len(vec) == 12:
        aligned = list(vec)
        aligned.insert(GK_MISSING_PK_INDEX, np.nan)
        return aligned
    raise ValueError(
        f"Unexpected vector length {len(vec)} (expected {expected_len}, is_gk={is_gk})."
    )


def unpack_positional_csv(
    csv_path: Path,
    position_group: str,
    attr_names: list[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load one positional CSV, deduplicate exact copies, and unpack vectors/percentiles."""
    raw_df = pd.read_csv(csv_path)
    raw_count = len(raw_df)
    dedup_df = raw_df.drop_duplicates(subset=["Name", "Attribute Vector"]).reset_index(drop=True)
    exact_dups_removed = raw_count - len(dedup_df)

    is_gk = position_group == "GoalKeepers"
    expected_len = len(attr_names)
    gk_12_aligned = 0

    unpacked_values: list[list[float]] = []
    unpacked_pcts: list[list[float]] = []

    for vec_str, pct_str in zip(dedup_df["Attribute Vector"], dedup_df["Percentiles"]):
        vec = ast.literal_eval(vec_str)
        pct = ast.literal_eval(pct_str)
        if is_gk and len(vec) == 12:
            gk_12_aligned += 1
        unpacked_values.append(_align_vector(vec, expected_len=expected_len, is_gk=is_gk))
        unpacked_pcts.append(_align_vector(pct, expected_len=expected_len, is_gk=is_gk))

    pct_names = [f"{col}_pct" for col in attr_names]
    val_df = pd.DataFrame(unpacked_values, columns=attr_names)
    pct_df = pd.DataFrame(unpacked_pcts, columns=pct_names)

    out_df = pd.concat(
        [
            dedup_df[["Name"]].copy(),
            pd.Series(position_group, index=dedup_df.index, name="Position_Group"),
            val_df,
            pct_df,
        ],
        axis=1,
    )

    stats = {
        "raw_rows": raw_count,
        "exact_dups_removed": exact_dups_removed,
        "retained_rows": len(out_df),
        "gk_12_aligned": gk_12_aligned,
    }
    return out_df, stats


def unpack_all_positional_csvs(
    raw_dir: Path = RAW_DATA_DIR,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, dict[str, int]]]:
    """Load and unpack all 6 positional CSV files into a combined DataFrame."""
    non_gk_attrs, gk_attrs = parse_attribute_names(raw_dir / "ATTRIBUTE NAMES.txt")
    frames: list[pd.DataFrame] = []
    stats_by_pos: dict[str, dict[str, int]] = {}

    for pos_group, filename in POSITIONAL_FILES.items():
        attrs = gk_attrs if pos_group == "GoalKeepers" else non_gk_attrs
        pos_df, stats = unpack_positional_csv(raw_dir / filename, pos_group, attrs)
        frames.append(pos_df)
        stats_by_pos[pos_group] = stats
        logger.info(
            "Loaded %s: raw=%d, dedup_removed=%d, retained=%d, gk_12_aligned=%d",
            pos_group,
            stats["raw_rows"],
            stats["exact_dups_removed"],
            stats["retained_rows"],
            stats["gk_12_aligned"],
        )

    combined = pd.concat(frames, ignore_index=True, sort=False)
    return combined, non_gk_attrs, gk_attrs, stats_by_pos


def normalize_name(name: object) -> str:
    """Normalize player name (ASCII fold, lowercase, alphanumeric tokens)."""
    if pd.isna(name):
        return ""
    ascii_text = (
        unicodedata.normalize("NFKD", str(name))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    cleaned = re.sub(r"[^a-z0-9\s]", " ", ascii_text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _first_last_key(norm_name: str) -> str:
    tokens = norm_name.split()
    if len(tokens) < 2:
        return ""
    return f"{tokens[0]} {tokens[-1]}"


def _prepare_fifa_lookup(fifa_path: Path) -> pd.DataFrame:
    fifa = pd.read_csv(fifa_path)
    cols = ["name", "full_name", "positions", *FIFA_COLUMNS]
    fifa = fifa[cols].copy()
    fifa["norm_full"] = fifa["full_name"].apply(normalize_name)
    fifa["norm_short"] = fifa["name"].apply(normalize_name)
    fifa["first_last"] = fifa["norm_full"].apply(_first_last_key)
    fifa["is_gk"] = fifa["positions"].fillna("").str.contains(r"\bGK\b", regex=True)
    # Sort descending by overall_rating so best match is selected first
    return fifa.sort_values("overall_rating", ascending=False).reset_index(drop=True)


def _select_best_candidate(
    candidates: pd.DataFrame, is_gk: bool
) -> pd.Series | None:
    if candidates.empty:
        return None
    role_matched = candidates[candidates["is_gk"] == is_gk]
    pool = role_matched if not role_matched.empty else candidates
    return pool.iloc[0]


def merge_fifa_attributes(
    df: pd.DataFrame,
    fifa_path: Path = RAW_DATA_DIR / "fifa_players.csv",
    fuzzy_threshold: float = 0.90,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Merge FIFA player attributes via multi-tier normalized name matching."""
    fifa = _prepare_fifa_lookup(fifa_path)

    full_groups = {k: grp for k, grp in fifa.groupby("norm_full") if k}
    short_groups = {k: grp for k, grp in fifa.groupby("norm_short") if k}
    fl_groups = {k: grp for k, grp in fifa.groupby("first_last") if k}

    # Build role-partitioned candidate pools for fast high-threshold fuzzy matching
    gk_fifa = fifa[fifa["is_gk"]]
    outfield_fifa = fifa[~fifa["is_gk"]]
    gk_keys = list(set(gk_fifa["norm_full"]) | set(gk_fifa["norm_short"]))
    outfield_keys = list(set(outfield_fifa["norm_full"]) | set(outfield_fifa["norm_short"]))

    tier_counts = {"tier1_full": 0, "tier2_short": 0, "tier3_first_last": 0, "tier4_fuzzy": 0, "unmatched": 0}
    matched_rows: list[dict[str, float | bool]] = []

    for row_name, pos_group in zip(df["Name"], df["Position_Group"]):
        norm = normalize_name(row_name)
        is_gk = pos_group == "GoalKeepers"
        match_row: pd.Series | None = None

        if norm in full_groups:
            match_row = _select_best_candidate(full_groups[norm], is_gk)
            tier_counts["tier1_full"] += 1
        elif norm in short_groups:
            match_row = _select_best_candidate(short_groups[norm], is_gk)
            tier_counts["tier2_short"] += 1
        else:
            fl = _first_last_key(norm)
            if fl and fl in fl_groups:
                cand = fl_groups[fl]
                role_cand = cand[cand["is_gk"] == is_gk]
                if len(role_cand) == 1:
                    match_row = role_cand.iloc[0]
                    tier_counts["tier3_first_last"] += 1

        if match_row is None and norm:
            pool_keys = gk_keys if is_gk else outfield_keys
            best_key = ""
            best_score = 0.0
            first_char = norm[0]
            norm_len = len(norm)
            for key in pool_keys:
                if not key or key[0] != first_char or abs(len(key) - norm_len) > 3:
                    continue
                score = difflib.SequenceMatcher(None, norm, key).ratio()
                if score > best_score:
                    best_score = score
                    best_key = key
            if best_score >= fuzzy_threshold and best_key:
                cand = full_groups.get(best_key)
                if cand is None or cand.empty:
                    cand = short_groups.get(best_key, pd.DataFrame())
                match_row = _select_best_candidate(cand, is_gk)
                if match_row is not None:
                    tier_counts["tier4_fuzzy"] += 1

        if match_row is None:
            tier_counts["unmatched"] += 1
            record: dict[str, float | bool] = {col: np.nan for col in FIFA_COLUMNS}
            record["FIFA_Matched"] = False
        else:
            record = {col: match_row[col] for col in FIFA_COLUMNS}
            record["FIFA_Matched"] = True
        matched_rows.append(record)

    fifa_df = pd.DataFrame(matched_rows, index=df.index)
    merged = pd.concat([df, fifa_df], axis=1)
    logger.info("FIFA merge summary: %s", tier_counts)
    return merged, tier_counts


def impute_missing_values(
    df: pd.DataFrame,
    non_gk_attrs: Iterable[str],
    gk_attrs: Iterable[str],
) -> pd.DataFrame:
    """Impute genuine missing values with Position_Group medians and fill cross-role stats with 0."""
    out = df.copy()
    non_gk_cols = list(non_gk_attrs) + [f"{c}_pct" for c in non_gk_attrs]
    gk_cols = list(gk_attrs) + [f"{c}_pct" for c in gk_attrs]

    # 1. Impute genuine GK missing values (e.g., 12-element Save% (Penalty Kicks)) within GK group
    gk_mask = out["Position_Group"] == "GoalKeepers"
    for col in gk_cols:
        if out.loc[gk_mask, col].isna().any():
            median_val = out.loc[gk_mask, col].median()
            out.loc[gk_mask, col] = out.loc[gk_mask, col].fillna(median_val)

    # 2. Impute genuine outfield missing values within each outfield Position_Group (if any)
    for col in non_gk_cols:
        if out.loc[~gk_mask, col].isna().any():
            out.loc[~gk_mask, col] = out.loc[~gk_mask].groupby("Position_Group")[col].transform(
                lambda s: s.fillna(s.median())
            )
            if out.loc[~gk_mask, col].isna().any():
                out.loc[~gk_mask, col] = out.loc[~gk_mask, col].fillna(out.loc[~gk_mask, col].median())

    # 3. Impute FIFA attributes via within-Position_Group median (fallback to global median)
    for col in FIFA_COLUMNS:
        if out[col].isna().any():
            out[col] = out.groupby("Position_Group")[col].transform(lambda s: s.fillna(s.median()))
            if out[col].isna().any():
                out[col] = out[col].fillna(out[col].median())

    # 4. Fill structural cross-role columns (GK stats for outfielders, outfield stats for GKs) with 0.0
    out.loc[~gk_mask, gk_cols] = 0.0
    out.loc[gk_mask, non_gk_cols] = 0.0

    remaining_nans = int(out.isna().sum().sum())
    if remaining_nans != 0:
        raise RuntimeError(f"Expected 0 remaining NaNs after imputation, found {remaining_nans}.")
    return out


def log_iqr_outliers(
    df: pd.DataFrame,
    non_gk_attrs: Iterable[str],
    gk_attrs: Iterable[str],
) -> pd.DataFrame:
    """Detect and log IQR outliers across applicable player subsets while retaining all rows."""
    records: list[dict[str, object]] = []
    gk_mask = df["Position_Group"] == "GoalKeepers"

    feature_domains: list[tuple[str, pd.Series]] = []
    for col in list(non_gk_attrs) + [f"{c}_pct" for c in non_gk_attrs]:
        feature_domains.append((col, ~gk_mask))
    for col in list(gk_attrs) + [f"{c}_pct" for c in gk_attrs]:
        feature_domains.append((col, gk_mask))
    for col in FIFA_COLUMNS:
        feature_domains.append((col, pd.Series(True, index=df.index)))

    for col, mask in feature_domains:
        subset = df.loc[mask, ["Name", "Position_Group", col]]
        q1 = float(subset[col].quantile(0.25))
        q3 = float(subset[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = subset[(subset[col] < lower) | (subset[col] > upper)]
        top_elite = outliers.sort_values(col, ascending=False).head(3)["Name"].tolist()
        records.append(
            {
                "Feature": col,
                "Applicable_N": int(len(subset)),
                "Q1": round(q1, 4),
                "Q3": round(q3, 4),
                "IQR": round(iqr, 4),
                "Lower_Bound": round(lower, 4),
                "Upper_Bound": round(upper, 4),
                "Outlier_Count": int(len(outliers)),
                "Outlier_Pct": round(100.0 * len(outliers) / max(len(subset), 1), 2),
                "Top_Elite_Performers": ", ".join(top_elite),
            }
        )

    summary_df = pd.DataFrame(records).sort_values("Outlier_Count", ascending=False).reset_index(drop=True)
    total_flagged = int(summary_df["Outlier_Count"].sum())
    logger.info(
        "IQR outlier audit complete across %d features (%d total outlier observations flagged; all rows retained).",
        len(summary_df),
        total_flagged,
    )
    return summary_df


def get_feature_columns(non_gk_attrs: Iterable[str], gk_attrs: Iterable[str]) -> list[str]:
    """Return ordered list of numeric modeling feature columns."""
    return (
        list(non_gk_attrs)
        + [f"{c}_pct" for c in non_gk_attrs]
        + list(gk_attrs)
        + [f"{c}_pct" for c in gk_attrs]
        + list(FIFA_COLUMNS)
    )


def split_and_fit_scaler(
    df: pd.DataFrame,
    feature_cols: list[str],
    scaler_path: Path = SCALER_PATH,
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[StandardScaler, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/30 split on Position_Group; fit StandardScaler ONLY on train split."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["Position_Group"],
        random_state=random_state,
    )
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols])

    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    with scaler_path.open("wb") as fh:
        pickle.dump(scaler, fh)

    logger.info(
        "Fitted StandardScaler on %d training rows (%d test rows held out) across %d features; saved to %s",
        len(train_df),
        len(test_df),
        len(feature_cols),
        scaler_path,
    )
    return scaler, train_df, test_df


def run_pipeline(
    raw_dir: Path = RAW_DATA_DIR,
    cleaned_data_path: Path = CLEANED_DATA_PATH,
    scaler_path: Path = SCALER_PATH,
) -> dict[str, object]:
    """Run the full Zero Ball Knowledge preprocessing pipeline."""
    combined_df, non_gk_attrs, gk_attrs, pos_stats = unpack_all_positional_csvs(raw_dir)
    merged_df, fifa_stats = merge_fifa_attributes(combined_df, raw_dir / "fifa_players.csv")
    cleaned_df = impute_missing_values(merged_df, non_gk_attrs, gk_attrs)
    outlier_summary = log_iqr_outliers(cleaned_df, non_gk_attrs, gk_attrs)

    cleaned_data_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_data_path, index=False)
    logger.info("Saved unscaled cleaned dataset (%s) to %s", cleaned_df.shape, cleaned_data_path)

    feature_cols = get_feature_columns(non_gk_attrs, gk_attrs)
    scaler, train_df, test_df = split_and_fit_scaler(
        cleaned_df, feature_cols=feature_cols, scaler_path=scaler_path
    )

    return {
        "cleaned_df": cleaned_df,
        "outlier_summary": outlier_summary,
        "pos_stats": pos_stats,
        "fifa_stats": fifa_stats,
        "feature_cols": feature_cols,
        "scaler": scaler,
        "train_df": train_df,
        "test_df": test_df,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    results = run_pipeline()
    cleaned = results["cleaned_df"]
    outliers = results["outlier_summary"]
    print(f"\nCleaned dataset shape: {cleaned.shape}")
    print("Position_Group counts:\n", cleaned["Position_Group"].value_counts().to_string())
    print("\nTop 10 features by IQR outlier count:")
    print(outliers.head(10)[["Feature", "Outlier_Count", "Outlier_Pct", "Top_Elite_Performers"]].to_string(index=False))
