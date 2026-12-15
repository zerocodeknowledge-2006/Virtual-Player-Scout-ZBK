"""Virtual Player Scout (ZBK) — Full Interactive Streamlit Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predict import (
    ARCHETYPE_LABEL_TO_COL,
    STYLE_LABEL_TO_COL,
    get_style_ideal_profile,
    load_featured_data,
    load_model_bundle,
    recommend_signings,
)

POSITIONS = [
    "GoalKeepers",
    "CenterBacks",
    "FullBacks",
    "Midfielders",
    "AtMid_Wingers",
    "Forwards",
]
PLAYING_STYLES = list(STYLE_LABEL_TO_COL.keys())
MANAGER_ARCHETYPES = list(ARCHETYPE_LABEL_TO_COL.keys())

DEFAULT_ARCHETYPE_BY_POS = {
    "GoalKeepers": "Sweeper Keeper",
    "CenterBacks": "Ball-Playing Defender",
    "FullBacks": "Overlapping/Inverted Fullback",
    "Midfielders": "Box-to-Box Engine",
    "AtMid_Wingers": "Inside Forward",
    "Forwards": "Pressing/Target Forward",
}

st.set_page_config(
    page_title="Virtual Player Scout (ZBK)",
    page_icon="⚽",
    layout="wide",
)


@st.cache_data
def get_featured_df() -> pd.DataFrame:
    return load_featured_data()


@st.cache_resource
def get_model_bundle() -> dict[str, object]:
    return load_model_bundle()


@st.cache_data(ttl=1800, show_spinner=False)
def get_cached_shortlist(
    position_group: str,
    playing_style: str,
    manager_archetype: str,
    custom_notes: str,
    max_budget_millions: float,
    fetch_live_tm: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = get_featured_df()
    bundle = get_model_bundle()
    return recommend_signings(
        df=df,
        bundle=bundle,
        position_group=position_group,
        playing_style=playing_style,
        manager_archetype=manager_archetype,
        max_budget_millions=max_budget_millions,
        custom_notes=custom_notes,
        top_n=10,
        fetch_live_tm=fetch_live_tm,
        tm_timeout=4.0,
    )


def _sync_budget_from_slider() -> None:
    st.session_state["budget_num"] = float(st.session_state["budget_slider"])


def _sync_budget_from_num() -> None:
    st.session_state["budget_slider"] = min(float(st.session_state["budget_num"]), 150.0)


def build_radar_chart(
    player_row: pd.Series,
    position_group: str,
    playing_style: str,
    manager_archetype: str,
) -> go.Figure:
    """Create Plotly Radar Chart comparing player percentiles vs ideal style profile."""
    pct_cols, ideal_map = get_style_ideal_profile(
        position_group=position_group,
        playing_style=playing_style,
        manager_archetype=manager_archetype,
    )

    # Select up to 10 most informative axes (prioritizing ideal style/archetype traits)
    prioritized = sorted(pct_cols, key=lambda c: (-ideal_map[c], c))[:10]
    labels = [c.replace("_pct", "") for c in prioritized]
    player_vals = [float(player_row[c]) for c in prioritized]
    ideal_vals = [float(ideal_map[c]) for c in prioritized]

    labels_closed = labels + [labels[0]]
    player_closed = player_vals + [player_vals[0]]
    ideal_closed = ideal_vals + [ideal_vals[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=ideal_closed,
            theta=labels_closed,
            fill="toself",
            name=f"Ideal {playing_style} Profile",
            line=dict(color="#f4a261", dash="dash", width=2),
            fillcolor="rgba(244, 162, 97, 0.18)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=player_closed,
            theta=labels_closed,
            fill="toself",
            name=str(player_row["Name"]),
            line=dict(color="#2a9d8f", width=2.5),
            fillcolor="rgba(42, 157, 143, 0.30)",
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=True,
        title=f"{player_row['Name']} vs. Ideal {playing_style} ({manager_archetype})",
        height=500,
        margin=dict(t=60, b=40, l=60, r=60),
    )
    return fig


def main() -> None:
    st.title("Virtual Player Scout (ZBK)")
    st.caption(
        "Zero Ball Knowledge — Tactical Fit Ranking, Manager Archetype Matching & Live Transfermarkt Valuation"
    )

    df = get_featured_df()
    bundle = get_model_bundle()

    # Sidebar Controls
    st.sidebar.header("Scouting Brief")
    selected_pos = st.sidebar.selectbox("Player Position", options=POSITIONS, index=4)
    selected_style = st.sidebar.selectbox("Team Playing Style", options=PLAYING_STYLES, index=0)

    default_arch = DEFAULT_ARCHETYPE_BY_POS.get(selected_pos, MANAGER_ARCHETYPES[0])
    default_arch_idx = MANAGER_ARCHETYPES.index(default_arch)
    selected_archetype = st.sidebar.selectbox(
        "Manager Tactics (Archetype)", options=MANAGER_ARCHETYPES, index=default_arch_idx
    )
    custom_notes = st.sidebar.text_area(
        "Manager Custom Notes",
        placeholder="e.g., Need high pace, stamina, progressive passing, or U24 prospect",
        height=85,
    )

    if "budget_slider" not in st.session_state:
        st.session_state["budget_slider"] = 45.0
    if "budget_num" not in st.session_state:
        st.session_state["budget_num"] = 45.0

    st.sidebar.subheader("Maximum Transfer Budget (€ Millions)")
    st.sidebar.slider(
        "Budget Slider (€M)",
        min_value=1.0,
        max_value=150.0,
        step=1.0,
        key="budget_slider",
        on_change=_sync_budget_from_slider,
    )
    max_budget_m = st.sidebar.number_input(
        "Exact Budget (€M)",
        min_value=1.0,
        max_value=250.0,
        step=1.0,
        key="budget_num",
        on_change=_sync_budget_from_num,
    )

    fetch_live_tm = st.sidebar.checkbox(
        "Fetch live Transfermarkt values (4s timeout)", value=True
    )

    with st.spinner("Ranking top 10 tactical fits and checking market valuations..."):
        within_budget, full_shortlist = get_cached_shortlist(
            position_group=selected_pos,
            playing_style=selected_style,
            manager_archetype=selected_archetype,
            custom_notes=custom_notes,
            max_budget_millions=float(max_budget_m),
            fetch_live_tm=fetch_live_tm,
        )

    # Top-level KPIs
    live_count = (
        int((full_shortlist["Value_Source"] == "Transfermarkt Live").sum())
        if not full_shortlist.empty
        else 0
    )
    fallback_count = len(full_shortlist) - live_count
    top_fit = (
        float(within_budget["Composite_Fit_Score"].max())
        if not within_budget.empty
        else (float(full_shortlist["Composite_Fit_Score"].max()) if not full_shortlist.empty else 0.0)
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top Fits Evaluated", f"{len(full_shortlist)}")
    c2.metric("Optimal Signings (<= €{:.0f}M)".format(max_budget_m), f"{len(within_budget)}")
    c3.metric("Best Composite Fit", f"{top_fit:.1f} / 100")
    c4.metric("Valuation Source", f"{live_count} Live / {fallback_count} FIFA")

    st.divider()

    # Optimal Signings Table
    st.subheader("Optimal Signings Within Budget")
    if within_budget.empty:
        st.warning(
            f"None of the top 10 {selected_pos} fits fall within €{max_budget_m:.1f}M. "
            "Increase your transfer budget or inspect the over-budget shortlist below."
        )
    else:
        display_df = within_budget.copy()
        display_df.insert(0, "Rank", range(1, len(display_df) + 1))
        table_cols = [
            "Rank",
            "Name",
            "age",
            "overall_rating",
            "Tactical_Archetype",
            "Predicted_Archetype",
            "Composite_Fit_Score",
            "Style_Fit_Score",
            "Archetype_Score",
            "Percentile_Cosine_Sim",
            "Market_Value_M",
            "Predicted_Value_M",
            "Value_Source",
            "Transfermarkt_URL",
        ]
        st.dataframe(
            display_df[table_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "age": st.column_config.NumberColumn("Age", format="%d"),
                "overall_rating": st.column_config.NumberColumn("OVR", format="%d"),
                "Composite_Fit_Score": st.column_config.ProgressColumn(
                    "Composite Fit", min_value=0, max_value=100, format="%.1f"
                ),
                "Style_Fit_Score": st.column_config.NumberColumn("Style Fit", format="%.1f"),
                "Archetype_Score": st.column_config.NumberColumn("Archetype Fit", format="%.1f"),
                "Percentile_Cosine_Sim": st.column_config.NumberColumn("Pct Cosine Sim", format="%.1f"),
                "Market_Value_M": st.column_config.NumberColumn("Market Value (€M)", format="€%.2fM"),
                "Predicted_Value_M": st.column_config.NumberColumn("Model Value (€M)", format="€%.2fM"),
                "Transfermarkt_URL": st.column_config.LinkColumn("Transfermarkt"),
            },
        )

    over_budget = full_shortlist[~full_shortlist["Within_Budget"]]
    if not over_budget.empty:
        with st.expander(f"Over-Budget Shortlisted Fits Excluded ({len(over_budget)})"):
            st.dataframe(
                over_budget[
                    [
                        "Name",
                        "Composite_Fit_Score",
                        "Market_Value_M",
                        "Predicted_Value_M",
                        "Value_Source",
                        "Transfermarkt_URL",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Market_Value_M": st.column_config.NumberColumn("Market Value (€M)", format="€%.2fM"),
                    "Predicted_Value_M": st.column_config.NumberColumn("Model Value (€M)", format="€%.2fM"),
                    "Transfermarkt_URL": st.column_config.LinkColumn("Transfermarkt"),
                },
            )

    st.divider()

    # Radar Chart + Player Spotlight + Cosine Similarity Alternatives
    inspect_pool = within_budget if not within_budget.empty else full_shortlist
    if not inspect_pool.empty:
        st.subheader("Tactical Profile Radar & Cosine-Similarity Alternatives")
        selected_player = st.selectbox(
            "Select player to inspect", options=inspect_pool["Name"].tolist()
        )
        player_row = inspect_pool[inspect_pool["Name"] == selected_player].iloc[0]

        left_col, right_col = st.columns([1.35, 1.0])
        with left_col:
            radar_fig = build_radar_chart(
                player_row=player_row,
                position_group=selected_pos,
                playing_style=selected_style,
                manager_archetype=selected_archetype,
            )
            st.plotly_chart(radar_fig, use_container_width=True)

        with right_col:
            st.markdown(f"### {selected_player}")
            m1, m2 = st.columns(2)
            m1.metric("Age / Overall", f"{int(player_row['age'])} yrs / {int(player_row['overall_rating'])} OVR")
            m2.metric(
                f"Market Value ({player_row['Value_Source']})",
                f"€{player_row['Market_Value_M']:.2f}M",
            )
            m3, m4 = st.columns(2)
            m3.metric("Model Value Estimate", f"€{player_row['Predicted_Value_M']:.2f}M")
            m4.metric("Composite Tactical Fit", f"{player_row['Composite_Fit_Score']:.1f} / 100")

            st.markdown(
                f"**Assigned Archetype:** `{player_row['Tactical_Archetype']}`  \n"
                f"**Classifier Prediction:** `{player_row['Predicted_Archetype']}`  \n"
                f"[Open Transfermarkt Profile/Search]({player_row['Transfermarkt_URL']})"
            )

            st.markdown("#### Closest Tactical Alternatives (Cosine Similarity)")
            matcher = bundle["tactical_matcher"]
            sim_df = matcher.find_similar_players(
                selected_player, top_n=5, same_position=True
            ).copy()
            sim_df["Value (€M)"] = (sim_df["value_euro"] / 1_000_000.0).round(2)
            st.dataframe(
                sim_df[["Name", "Tactical_Archetype", "overall_rating", "Value (€M)", "Cosine_Similarity"]],
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
