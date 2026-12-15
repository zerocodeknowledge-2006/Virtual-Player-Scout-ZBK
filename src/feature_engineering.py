"""Tactical Fit Scores (6 playing styles) and Manager Tactical Archetypes
feature engineering module for Zero Ball Knowledge.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "cleaned_data.csv"
FEATURED_DATA_PATH = PROJECT_ROOT / "data" / "featured_players.csv"

PLAYING_STYLE_SPECS: dict[str, dict[str, list[str] | str]] = {
    "Style_Gegenpress": {
        "label": "Gegenpress",
        "outfield_cols": [
            "Tackles_pct",
            "Interceptions_pct",
            "Touches (Att Pen)_pct",
            "sprint_speed",
            "stamina",
        ],
        "gk_cols": [
            "Tackles_pct",
            "Interceptions_pct",
            "Touches (Att Pen)_pct",
            "sprint_speed",
            "stamina",
        ],
    },
    "Style_Possession_Play": {
        "label": "Possession Play",
        "outfield_cols": [
            "Passes Attempted_pct",
            "Pass Completion %_pct",
            "Progressive Passes_pct",
            "Progressive Passes Rec_pct",
        ],
        "gk_cols": [
            "Def. Actions Outside Pen. Area_pct",
        ],
    },
    "Style_Counter_Attack": {
        "label": "Counter Attack",
        "outfield_cols": [
            "Progressive Carries_pct",
            "Successful Take-Ons_pct",
            "Non-Penalty xG_pct",
            "xAG_pct",
            "Shot-Creating Actions_pct",
            "acceleration",
            "sprint_speed",
        ],
        "gk_cols": [
            "Progressive Carries_pct",
            "Successful Take-Ons_pct",
            "Non-Penalty xG_pct",
            "xAG_pct",
            "Shot-Creating Actions_pct",
            "acceleration",
            "sprint_speed",
        ],
    },
    "Style_Low_Block": {
        "label": "Low Block",
        "outfield_cols": [
            "Clearances_pct",
            "Blocks_pct",
            "Aerials won_pct",
            "Tackles_pct",
        ],
        "gk_cols": [
            "Save Percentage_pct",
            "Crosses Stopped %_pct",
        ],
    },
    "Style_High_Line": {
        "label": "High Line",
        "outfield_cols": [
            "Interceptions_pct",
            "Progressive Passes_pct",
            "sprint_speed",
        ],
        "gk_cols": [
            "Def. Actions Outside Pen. Area_pct",
            "Avg. Distance of Def. Actions_pct",
            "sprint_speed",
        ],
    },
    "Style_Mid_Block": {
        "label": "Mid Block",
        "outfield_cols": [
            "Interceptions_pct",
            "Tackles_pct",
            "Pass Completion %_pct",
            "Progressive Carries_pct",
            "Blocks_pct",
        ],
        "gk_cols": [
            "Interceptions_pct",
            "Tackles_pct",
            "Pass Completion %_pct",
            "Progressive Carries_pct",
            "Blocks_pct",
        ],
    },
}

ARCHETYPE_WEIGHTS: dict[str, tuple[str, dict[str, float]]] = {
    "Archetype_Ball_Playing_Defender": (
        "Ball-Playing Defender",
        {
            "Passes Attempted_pct": 0.20,
            "Pass Completion %_pct": 0.20,
            "Progressive Passes_pct": 0.25,
            "Progressive Carries_pct": 0.15,
            "Interceptions_pct": 0.10,
            "Aerials won_pct": 0.10,
        },
    ),
    "Archetype_Overlapping_Inverted_Fullback": (
        "Overlapping/Inverted Fullback",
        {
            "Progressive Carries_pct": 0.20,
            "Progressive Passes_pct": 0.15,
            "xAG_pct": 0.15,
            "Shot-Creating Actions_pct": 0.15,
            "Successful Take-Ons_pct": 0.10,
            "Tackles_pct": 0.10,
            "sprint_speed": 0.08,
            "stamina": 0.07,
        },
    ),
    "Archetype_Deep_Lying_Playmaker": (
        "Deep-Lying Playmaker",
        {
            "Passes Attempted_pct": 0.25,
            "Pass Completion %_pct": 0.20,
            "Progressive Passes_pct": 0.25,
            "Interceptions_pct": 0.15,
            "Tackles_pct": 0.15,
        },
    ),
    "Archetype_Box_to_Box_Engine": (
        "Box-to-Box Engine",
        {
            "Progressive Carries_pct": 0.20,
            "Progressive Passes Rec_pct": 0.15,
            "npxG + xAG_pct": 0.15,
            "Tackles_pct": 0.15,
            "Interceptions_pct": 0.15,
            "stamina": 0.20,
        },
    ),
    "Archetype_Inside_Forward": (
        "Inside Forward",
        {
            "Non-Penalty Goals_pct": 0.20,
            "Non-Penalty xG_pct": 0.15,
            "Touches (Att Pen)_pct": 0.15,
            "Successful Take-Ons_pct": 0.20,
            "Shot-Creating Actions_pct": 0.15,
            "acceleration": 0.15,
        },
    ),
    "Archetype_Pressing_Target_Forward": (
        "Pressing/Target Forward",
        {
            "Non-Penalty Goals_pct": 0.20,
            "Non-Penalty xG_pct": 0.20,
            "Aerials won_pct": 0.20,
            "Touches (Att Pen)_pct": 0.15,
            "Tackles_pct": 0.15,
            "stamina": 0.10,
        },
    ),
    "Archetype_Sweeper_Keeper": (
        "Sweeper Keeper",
        {
            "Def. Actions Outside Pen. Area_pct": 0.30,
            "Avg. Distance of Def. Actions_pct": 0.25,
            "Touches_pct": 0.20,
            "Save Percentage_pct": 0.15,
            "PSxG-GA_pct": 0.10,
        },
    ),
}

POSITION_COMPATIBLE_ARCHETYPES: dict[str, list[str]] = {
    "CenterBacks": ["Archetype_Ball_Playing_Defender"],
    "FullBacks": ["Archetype_Overlapping_Inverted_Fullback"],
    "Midfielders": ["Archetype_Deep_Lying_Playmaker", "Archetype_Box_to_Box_Engine"],
    "AtMid_Wingers": [
        "Archetype_Inside_Forward",
        "Archetype_Box_to_Box_Engine",
        "Archetype_Deep_Lying_Playmaker",
    ],
    "Forwards": ["Archetype_Pressing_Target_Forward", "Archetype_Inside_Forward"],
    "GoalKeepers": ["Archetype_Sweeper_Keeper"],
}


def compute_tactical_fit_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer 0-100 Tactical Fit Scores for all 6 playing styles and Primary_Playing_Style."""
    out = df.copy()
    gk_mask = out["Position_Group"] == "GoalKeepers"

    style_cols: list[str] = []
    style_labels: dict[str, str] = {}

    for col_name, spec in PLAYING_STYLE_SPECS.items():
        outfield_cols: list[str] = spec["outfield_cols"]  # type: ignore[assignment]
        gk_cols: list[str] = spec["gk_cols"]  # type: ignore[assignment]
        label: str = spec["label"]  # type: ignore[assignment]

        scores = pd.Series(0.0, index=out.index, dtype=float)
        scores.loc[~gk_mask] = out.loc[~gk_mask, outfield_cols].mean(axis=1)
        scores.loc[gk_mask] = out.loc[gk_mask, gk_cols].mean(axis=1)
        out[col_name] = scores.clip(0.0, 100.0).round(2)

        style_cols.append(col_name)
        style_labels[col_name] = label

    best_style_col = out[style_cols].idxmax(axis=1)
    out["Primary_Playing_Style"] = best_style_col.map(style_labels)
    return out


def compute_tactical_archetypes(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer 7 continuous Archetype scores (0-100) and assign Tactical_Archetype."""
    out = df.copy()
    gk_mask = out["Position_Group"] == "GoalKeepers"

    col_to_label: dict[str, str] = {}
    for col_name, (label, weights) in ARCHETYPE_WEIGHTS.items():
        weighted_sum = pd.Series(0.0, index=out.index, dtype=float)
        for feat, w in weights.items():
            weighted_sum += out[feat] * w

        if col_name == "Archetype_Sweeper_Keeper":
            weighted_sum.loc[~gk_mask] = 0.0
        else:
            weighted_sum.loc[gk_mask] = 0.0

        out[col_name] = weighted_sum.clip(0.0, 100.0).round(2)
        col_to_label[col_name] = label

    assigned_labels: list[str] = []
    assigned_scores: list[float] = []

    for _, row in out.iterrows():
        candidates = POSITION_COMPATIBLE_ARCHETYPES[row["Position_Group"]]
        best_col = max(candidates, key=lambda c: float(row[c]))
        assigned_labels.append(col_to_label[best_col])
        assigned_scores.append(float(row[best_col]))

    out["Tactical_Archetype"] = assigned_labels
    out["Archetype_Fit_Score"] = assigned_scores
    return out


def run_feature_engineering(
    cleaned_path: Path = CLEANED_DATA_PATH,
    featured_path: Path = FEATURED_DATA_PATH,
) -> pd.DataFrame:
    """Load cleaned_data.csv, engineer tactical style scores and archetypes, and save."""
    df = pd.read_csv(cleaned_path)
    df = compute_tactical_fit_scores(df)
    df = compute_tactical_archetypes(df)

    if int(df.isna().sum().sum()) != 0:
        raise RuntimeError("NaNs detected in featured_players output.")

    featured_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(featured_path, index=False)
    logger.info("Saved featured dataset (%s) to %s", df.shape, featured_path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    featured = run_feature_engineering()
    style_cols = list(PLAYING_STYLE_SPECS.keys())
    print("\nTactical Fit Score Summary:")
    print(featured[style_cols].describe().round(2).T[["min", "mean", "50%", "max"]])
    print("\nTactical_Archetype Counts:")
    print(featured["Tactical_Archetype"].value_counts().to_string())
