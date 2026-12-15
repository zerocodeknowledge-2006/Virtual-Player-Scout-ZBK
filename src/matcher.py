"""Cosine-similarity tactical player matcher for Zero Ball Knowledge."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


class TacticalMatcher:
    """Find tactically similar players via cosine similarity on Train-scaled vectors."""

    def __init__(self, feature_cols: list[str]) -> None:
        self.feature_cols = list(feature_cols)
        self.scaler = StandardScaler()
        self.metadata_: pd.DataFrame | None = None
        self.scaled_matrix_: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame, catalog_df: pd.DataFrame) -> "TacticalMatcher":
        """Fit StandardScaler ONLY on train_df, then index catalog_df for retrieval."""
        self.scaler.fit(train_df[self.feature_cols])
        self.metadata_ = catalog_df[
            [
                "Name",
                "Position_Group",
                "Tactical_Archetype",
                "Primary_Playing_Style",
                "overall_rating",
                "value_euro",
                "Style_Gegenpress",
                "Style_Possession_Play",
                "Style_Counter_Attack",
                "Style_Low_Block",
                "Style_High_Line",
                "Style_Mid_Block",
            ]
        ].reset_index(drop=True)
        self.scaled_matrix_ = self.scaler.transform(catalog_df[self.feature_cols])
        return self

    def find_similar_players(
        self,
        player_name: str,
        top_n: int = 5,
        same_position: bool = False,
    ) -> pd.DataFrame:
        """Return top_n most tactically similar players by cosine similarity."""
        if self.metadata_ is None or self.scaled_matrix_ is None:
            raise RuntimeError("TacticalMatcher must be fitted before querying.")

        matches = self.metadata_[self.metadata_["Name"].str.lower() == player_name.lower()]
        if matches.empty:
            matches = self.metadata_[
                self.metadata_["Name"].str.contains(player_name, case=False, na=False)
            ]
        if matches.empty:
            raise ValueError(f"Player '{player_name}' not found in catalog.")

        target_idx = int(matches.index[0])
        target_pos = self.metadata_.loc[target_idx, "Position_Group"]
        target_vec = self.scaled_matrix_[target_idx : target_idx + 1]

        sims = cosine_similarity(target_vec, self.scaled_matrix_).ravel()
        out = self.metadata_.copy()
        out["Cosine_Similarity"] = np.round(sims, 4)
        out = out.drop(index=target_idx)
        if same_position:
            out = out[out["Position_Group"] == target_pos]
        return out.sort_values("Cosine_Similarity", ascending=False).head(top_n).reset_index(drop=True)

    def recommend_for_style(
        self,
        style_col: str,
        position_group: str | None = None,
        max_value_euro: float | None = None,
        top_n: int = 10,
    ) -> pd.DataFrame:
        """Recommend top players fitting a tactical style within optional position/budget filters."""
        if self.metadata_ is None:
            raise RuntimeError("TacticalMatcher must be fitted before querying.")
        if style_col not in self.metadata_.columns:
            raise ValueError(f"Unknown style column: {style_col}")

        pool = self.metadata_.copy()
        if position_group is not None:
            pool = pool[pool["Position_Group"] == position_group]
        if max_value_euro is not None:
            pool = pool[pool["value_euro"] <= max_value_euro]
        return (
            pool.sort_values([style_col, "overall_rating"], ascending=[False, False])
            .head(top_n)
            .reset_index(drop=True)
        )
