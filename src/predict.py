"""Prediction, tactical ranking, Transfermarkt lookup (with FIFA fallback),
and budget-filtering pipeline for Virtual Player Scout (ZBK).
"""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.metrics.pairwise import cosine_similarity

from src.feature_engineering import ARCHETYPE_WEIGHTS, PLAYING_STYLE_SPECS
from src.preprocessing import parse_attribute_names

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURED_DATA_PATH = PROJECT_ROOT / "data" / "featured_players.csv"
TRAINED_MODEL_PATH = PROJECT_ROOT / "models" / "trained_model.pkl"

STYLE_LABEL_TO_COL: dict[str, str] = {
    str(spec["label"]): col_name for col_name, spec in PLAYING_STYLE_SPECS.items()
}

ARCHETYPE_LABEL_TO_COL: dict[str, str] = {
    label: col_name for col_name, (label, _) in ARCHETYPE_WEIGHTS.items()
}

TRANSFERMARKT_SEARCH_URL = (
    "https://www.transfermarkt.com/schnellsuche/ergebnis/schnellsuche?query={query}"
)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Keyword heuristics so Manager custom notes influence tactical ranking
NOTE_KEYWORD_FEATURES: dict[str, list[str]] = {
    "pace": ["sprint_speed", "acceleration"],
    "fast": ["sprint_speed", "acceleration"],
    "speed": ["sprint_speed", "acceleration"],
    "stamina": ["stamina"],
    "press": ["Tackles_pct", "Interceptions_pct", "stamina"],
    "workrate": ["stamina", "Tackles_pct"],
    "pass": ["Passes Attempted_pct", "Pass Completion %_pct", "Progressive Passes_pct"],
    "playmak": ["Progressive Passes_pct", "xAG_pct", "Shot-Creating Actions_pct"],
    "dribbl": ["Successful Take-Ons_pct", "Progressive Carries_pct"],
    "carry": ["Progressive Carries_pct"],
    "aerial": ["Aerials won_pct"],
    "head": ["Aerials won_pct"],
    "finish": ["Non-Penalty Goals_pct", "Non-Penalty xG_pct"],
    "goal": ["Non-Penalty Goals_pct", "Non-Penalty xG_pct"],
    "tackl": ["Tackles_pct", "Interceptions_pct"],
    "sweep": ["Def. Actions Outside Pen. Area_pct", "Avg. Distance of Def. Actions_pct"],
    "shot": ["Save Percentage_pct", "PSxG-GA_pct"],
}


def load_featured_data(path: Path = FEATURED_DATA_PATH) -> pd.DataFrame:
    """Load the engineered featured_players.csv dataset."""
    return pd.read_csv(path)


def load_model_bundle(path: Path = TRAINED_MODEL_PATH) -> dict[str, object]:
    """Load the trained model bundle from models/trained_model.pkl."""
    with path.open("rb") as fh:
        return pickle.load(fh)


def parse_market_value_eur(raw_text: str | None) -> float | None:
    """Parse Transfermarkt value text like '€180.00m' or '€850k' into EUR float."""
    if not raw_text:
        return None
    cleaned = raw_text.strip().lower().replace(",", ".")
    if cleaned in {"-", "n/a", ""}:
        return None
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(m|bn|k)?", cleaned)
    if not match:
        return None
    num = float(match.group(1))
    unit = match.group(2)
    if unit == "bn":
        return num * 1_000_000_000.0
    if unit == "m":
        return num * 1_000_000.0
    if unit == "k":
        return num * 1_000.0
    return num


def fetch_transfermarkt_info(
    player_name: str,
    fallback_value_euro: float,
    timeout: float = 4.0,
) -> dict[str, object]:
    """Query Transfermarkt search endpoint for live market value and profile URL.

    Falls back cleanly to `fallback_value_euro` if rate-limited, timed out, or unparsed.
    """
    search_url = TRANSFERMARKT_SEARCH_URL.format(query=quote_plus(player_name))
    result = {
        "Market_Value_Euro": float(fallback_value_euro),
        "Value_Source": "FIFA Fallback",
        "Transfermarkt_URL": search_url,
    }
    try:
        resp = requests.get(search_url, headers=BROWSER_HEADERS, timeout=timeout)
        if resp.status_code != 200:
            logger.debug("Transfermarkt HTTP %s for %s; using fallback.", resp.status_code, player_name)
            return result

        soup = BeautifulSoup(resp.text, "html.parser")
        table = soup.select_one("table.items")
        if not table:
            return result

        first_row = table.select_one("tbody tr")
        if not first_row:
            return result

        profile_link = first_row.select_one("a[href*='/profil/spieler/']")
        if profile_link and profile_link.get("href"):
            href = str(profile_link["href"])
            result["Transfermarkt_URL"] = (
                f"https://www.transfermarkt.com{href}" if href.startswith("/") else href
            )

        value_cell = first_row.select_one("td.rechts.hauptlink")
        if value_cell:
            parsed_eur = parse_market_value_eur(value_cell.get_text(strip=True))
            if parsed_eur is not None and parsed_eur > 0:
                result["Market_Value_Euro"] = parsed_eur
                result["Value_Source"] = "Transfermarkt Live"
    except (requests.RequestException, ValueError, AttributeError) as exc:
        logger.debug("Transfermarkt lookup failed for %s (%s); using fallback.", player_name, exc)

    return result


def get_style_ideal_profile(
    position_group: str,
    playing_style: str,
    manager_archetype: str,
) -> tuple[list[str], dict[str, float]]:
    """Build the positional percentile axes and ideal style benchmark profile (0-100)."""
    non_gk_attrs, gk_attrs = parse_attribute_names()
    base_attrs = gk_attrs if position_group == "GoalKeepers" else non_gk_attrs
    pct_cols = [f"{a}_pct" for a in base_attrs]

    style_col = STYLE_LABEL_TO_COL[playing_style]
    spec = PLAYING_STYLE_SPECS[style_col]
    style_active = set(spec["gk_cols"] if position_group == "GoalKeepers" else spec["outfield_cols"])

    arch_col = ARCHETYPE_LABEL_TO_COL[manager_archetype]
    _, arch_weights = ARCHETYPE_WEIGHTS[arch_col]

    # Ideal target percentile profile: 95 for primary style/archetype traits, 60 baseline
    ideal_map: dict[str, float] = {}
    for pct_col in pct_cols:
        if pct_col in style_active or pct_col in arch_weights:
            ideal_map[pct_col] = 95.0
        else:
            ideal_map[pct_col] = 60.0

    return pct_cols, ideal_map


def _compute_notes_bonus(pool: pd.DataFrame, custom_notes: str) -> pd.Series:
    """Compute a 0-100 keyword alignment score from optional manager custom notes."""
    notes_lower = (custom_notes or "").strip().lower()
    if not notes_lower:
        return pd.Series(0.0, index=pool.index, dtype=float)

    matched_cols: list[str] = []
    for kw, cols in NOTE_KEYWORD_FEATURES.items():
        if kw in notes_lower:
            for c in cols:
                if c in pool.columns and c not in matched_cols:
                    matched_cols.append(c)

    bonus = pd.Series(0.0, index=pool.index, dtype=float)
    if matched_cols:
        bonus += pool[matched_cols].mean(axis=1) * 0.08  # up to ~8 pts boost

    if any(tok in notes_lower for tok in ("young", "u23", "u24", "prospect", "talent")):
        age_bonus = np.clip((25.0 - pool["age"]) * 1.5, 0.0, 8.0)
        bonus += age_bonus

    return bonus


def rank_top_tactical_fits(
    df: pd.DataFrame,
    bundle: dict[str, object],
    position_group: str,
    playing_style: str,
    manager_archetype: str,
    custom_notes: str = "",
    top_n: int = 10,
) -> pd.DataFrame:
    """Filter by Position_Group and rank top_n tactical fits using trained_model.pkl."""
    pool = df[df["Position_Group"] == position_group].copy()
    if pool.empty:
        return pool

    style_col = STYLE_LABEL_TO_COL[playing_style]
    arch_col = ARCHETYPE_LABEL_TO_COL[manager_archetype]

    # 1. Model predictions from trained_model.pkl
    clf_pipe = bundle["classifier_pipeline"]
    reg_pipe = bundle["regressor_pipeline"]
    clf_features: list[str] = bundle["feature_sets"]["clf_features"]  # type: ignore[index]
    reg_features: list[str] = bundle["feature_sets"]["reg_features"]  # type: ignore[index]

    pool["Predicted_Archetype"] = clf_pipe.predict(pool[clf_features])
    pool["Predicted_Value_Euro"] = np.clip(reg_pipe.predict(pool[reg_features]), 0.0, None)

    # Classifier probability alignment for chosen manager archetype
    clf_classes = list(clf_pipe.classes_)
    if manager_archetype in clf_classes:
        arch_idx = clf_classes.index(manager_archetype)
        pool["Archetype_Match_Prob"] = clf_pipe.predict_proba(pool[clf_features])[:, arch_idx] * 100.0
    else:
        pool["Archetype_Match_Prob"] = 0.0

    # 2. Cosine similarity on per-90 percentiles vs ideal style+archetype profile
    pct_cols, ideal_map = get_style_ideal_profile(position_group, playing_style, manager_archetype)
    ideal_vec = np.array([[ideal_map[c] for c in pct_cols]], dtype=float)
    player_pct_mat = pool[pct_cols].to_numpy(dtype=float)
    pct_cos = cosine_similarity(player_pct_mat, ideal_vec).ravel() * 100.0
    pool["Percentile_Cosine_Sim"] = np.round(np.clip(pct_cos, 0.0, 100.0), 2)

    # 3. Combine Style Fit, Manager Archetype match (score + model prob), Percentile Cosine Sim & Notes
    notes_bonus = _compute_notes_bonus(pool, custom_notes)
    archetype_blend = 0.75 * pool[arch_col] + 0.25 * pool["Archetype_Match_Prob"]
    pool["Style_Fit_Score"] = pool[style_col].round(2)
    pool["Archetype_Score"] = pool[arch_col].round(2)
    pool["Composite_Fit_Score"] = np.clip(
        0.40 * pool[style_col]
        + 0.35 * archetype_blend
        + 0.25 * pool["Percentile_Cosine_Sim"]
        + notes_bonus,
        0.0,
        100.0,
    ).round(2)

    return pool.sort_values(
        ["Composite_Fit_Score", "overall_rating"], ascending=[False, False]
    ).head(top_n).reset_index(drop=True)


def recommend_signings(
    df: pd.DataFrame,
    bundle: dict[str, object],
    position_group: str,
    playing_style: str,
    manager_archetype: str,
    max_budget_millions: float,
    custom_notes: str = "",
    top_n: int = 10,
    fetch_live_tm: bool = True,
    tm_timeout: float = 4.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank top_n tactical fits, enrich with Transfermarkt/FIFA values, and filter by budget.

    Returns (within_budget_df, full_shortlist_df).
    """
    shortlist = rank_top_tactical_fits(
        df=df,
        bundle=bundle,
        position_group=position_group,
        playing_style=playing_style,
        manager_archetype=manager_archetype,
        custom_notes=custom_notes,
        top_n=top_n,
    )
    if shortlist.empty:
        return shortlist, shortlist

    enriched_records: list[dict[str, object]] = []
    for _, row in shortlist.iterrows():
        fallback_eur = float(row["value_euro"])
        if fetch_live_tm:
            tm_info = fetch_transfermarkt_info(
                str(row["Name"]), fallback_value_euro=fallback_eur, timeout=tm_timeout
            )
        else:
            tm_info = {
                "Market_Value_Euro": fallback_eur,
                "Value_Source": "FIFA Fallback",
                "Transfermarkt_URL": TRANSFERMARKT_SEARCH_URL.format(
                    query=quote_plus(str(row["Name"]))
                ),
            }
        enriched_records.append(tm_info)

    tm_df = pd.DataFrame(enriched_records, index=shortlist.index)
    full_shortlist = pd.concat([shortlist, tm_df], axis=1)
    full_shortlist["Market_Value_M"] = (full_shortlist["Market_Value_Euro"] / 1_000_000.0).round(2)
    full_shortlist["Predicted_Value_M"] = (full_shortlist["Predicted_Value_Euro"] / 1_000_000.0).round(2)
    full_shortlist["Within_Budget"] = full_shortlist["Market_Value_M"] <= float(max_budget_millions)

    within_budget = full_shortlist[full_shortlist["Within_Budget"]].reset_index(drop=True)
    return within_budget, full_shortlist
