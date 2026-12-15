"""Fast verification script for Zero Ball Knowledge / Virtual Player Scout (ZBK).

1. Loads reports/evaluation_metrics.csv and models/trained_model.pkl to print
   Train vs. Test metrics and flag any Train-Test gap exceeding 5%.
2. Runs src/predict.py against 3 domain sanity tests.
3. Saves the full verification report to reports/test_results.txt.
"""

from __future__ import annotations

import io
import pickle
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_featured_data, recommend_signings
EVAL_METRICS_PATH = PROJECT_ROOT / "reports" / "evaluation_metrics.csv"
TRAINED_MODEL_PATH = PROJECT_ROOT / "models" / "trained_model.pkl"
TEST_RESULTS_PATH = PROJECT_ROOT / "reports" / "test_results.txt"

GAP_THRESHOLD = 0.05  # 5% threshold


def _flag_bounded_gap(train_val: float, test_val: float) -> tuple[float, str]:
    gap = train_val - test_val
    status = "[FLAG >5%]" if abs(gap) > GAP_THRESHOLD else "[OK]"
    return gap, status


def _flag_error_gap(train_err: float, test_err: float) -> tuple[float, str]:
    denom = max(test_err, 1e-9)
    rel_gap = (test_err - train_err) / denom
    status = "[FLAG >5%]" if rel_gap > GAP_THRESHOLD else "[OK]"
    return rel_gap, status


def verify_metrics(eval_df: pd.DataFrame, bundle: dict[str, object]) -> list[str]:
    """Print Train vs. Test metrics and flag any gap > 5%."""
    flags: list[str] = []
    print("=" * 88)
    print("VIRTUAL PLAYER SCOUT (ZBK) — MODEL VERIFICATION & GENERALIZATION AUDIT")
    print("=" * 88)
    print(
        f"Bundle Loaded: {TRAINED_MODEL_PATH.name} | "
        f"Best Classifier: {bundle['best_classifier_name']} | "
        f"Best Regressor: {bundle['best_regressor_name']} | "
        f"Best K-Means k: {bundle['best_kmeans_k']}"
    )
    print(f"Split Sizes: {bundle['split_sizes']}")
    print()

    # 1. Classification & Tactical Matcher
    print("--- 1. Role / Tactical Fit Metrics (Train vs. Test) ---")
    clf_df = eval_df[eval_df["Task"].isin(["Classification", "Tactical_Matcher"])]
    for (task, model_name), grp in clf_df.groupby(["Task", "Model"], sort=False):
        tr = grp[grp["Split"] == "Train"].iloc[0]
        te = grp[grp["Split"] == "Test"].iloc[0]
        print(f"\n[{task}] {model_name}")
        for metric in ["F1_Score", "Precision_at_5", "ROC_AUC"]:
            if pd.isna(tr[metric]) or pd.isna(te[metric]):
                continue
            tr_v, te_v = float(tr[metric]), float(te[metric])
            gap, status = _flag_bounded_gap(tr_v, te_v)
            if status != "[OK]":
                flags.append(f"{task} | {model_name} | {metric}: Train={tr_v:.4f}, Test={te_v:.4f}, Gap={gap:+.2%}")
            print(f"  {metric:<15} Train={tr_v:.4f} | Test={te_v:.4f} | Gap={gap:+.2%} {status}")

    # 2. Market Value Regression
    print("\n--- 2. Market Value Estimation Metrics (Train vs. Test) ---")
    reg_df = eval_df[eval_df["Task"] == "Regression"]
    for model_name, grp in reg_df.groupby("Model", sort=False):
        tr = grp[grp["Split"] == "Train"].iloc[0]
        te = grp[grp["Split"] == "Test"].iloc[0]
        print(f"\n[Regression] {model_name}")
        for err_metric in ["MAE", "RMSE"]:
            tr_e, te_e = float(tr[err_metric]), float(te[err_metric])
            rel_gap, status = _flag_error_gap(tr_e, te_e)
            if status != "[OK]":
                flags.append(
                    f"Regression | {model_name} | {err_metric}: Train={tr_e:,.2f}, Test={te_e:,.2f}, RelGap={rel_gap:+.2%}"
                )
            print(f"  {err_metric:<15} Train=€{tr_e:>12,.2f} | Test=€{te_e:>12,.2f} | RelGap={rel_gap:+.2%} {status}")
        tr_r2, te_r2 = float(tr["R2"]), float(te["R2"])
        r2_gap, r2_status = _flag_bounded_gap(tr_r2, te_r2)
        if r2_status != "[OK]":
            flags.append(f"Regression | {model_name} | R2: Train={tr_r2:.4f}, Test={te_r2:.4f}, Gap={r2_gap:+.2%}")
        print(f"  {'R2':<15} Train={tr_r2:.4f}       | Test={te_r2:.4f}       | Gap={r2_gap:+.2%} {r2_status}")

    # 3. K-Means Clustering
    print("\n--- 3. K-Means Clustering Metrics (Train vs. Test) ---")
    km_df = eval_df[eval_df["Task"] == "Clustering"]
    for model_name, grp in km_df.groupby("Model", sort=False):
        tr = grp[grp["Split"] == "Train"].iloc[0]
        te = grp[grp["Split"] == "Test"].iloc[0]
        tr_s, te_s = float(tr["Silhouette_Score"]), float(te["Silhouette_Score"])
        s_gap, s_status = _flag_bounded_gap(tr_s, te_s)
        if s_status != "[OK]":
            flags.append(f"Clustering | {model_name} | Silhouette_Score: Gap={s_gap:+.2%}")
        print(f"\n[Clustering] {model_name}")
        print(f"  {'Silhouette':<15} Train={tr_s:.4f} | Test={te_s:.4f} | Gap={s_gap:+.2%} {s_status}")
        print(
            f"  {'Davies-Bouldin':<15} Train={float(tr['Davies_Bouldin']):.4f} | "
            f"Test={float(te['Davies_Bouldin']):.4f}"
        )

    print("\n--- 4. >5% Train-Test Gap Summary ---")
    if flags:
        for item in flags:
            print(f"  [FLAG] {item}")
    else:
        print("  None — all metrics within <=5% Train-Test gap.")
    return flags


def run_sanity_tests(df: pd.DataFrame, bundle: dict[str, object]) -> None:
    """Run 3 domain sanity tests through src/predict.py."""
    print("\n" + "=" * 88)
    print("DOMAIN SANITY TESTS (src/predict.py)")
    print("=" * 88)

    test_cases = [
        {
            "label": "Test 1: CenterBacks + High Line + Ball-Playing Defender + Budget €40M",
            "position_group": "CenterBacks",
            "playing_style": "High Line",
            "manager_archetype": "Ball-Playing Defender",
            "max_budget_millions": 40.0,
        },
        {
            "label": "Test 2: Forwards + Counter Attack + Inside Forward + Budget €25M",
            "position_group": "Forwards",
            "playing_style": "Counter Attack",
            "manager_archetype": "Inside Forward",
            "max_budget_millions": 25.0,
        },
        {
            "label": "Test 3: Midfielders + Possession Play + Deep-Lying Playmaker + Budget €5M",
            "position_group": "Midfielders",
            "playing_style": "Possession Play",
            "manager_archetype": "Deep-Lying Playmaker",
            "max_budget_millions": 5.0,
        },
    ]

    for tc in test_cases:
        within_budget, full_shortlist = recommend_signings(
            df=df,
            bundle=bundle,
            position_group=str(tc["position_group"]),
            playing_style=str(tc["playing_style"]),
            manager_archetype=str(tc["manager_archetype"]),
            max_budget_millions=float(tc["max_budget_millions"]),
            top_n=10,
            fetch_live_tm=True,
            tm_timeout=4.0,
        )

        # Assertions for sanity
        assert len(full_shortlist) == 10, f"Expected 10 shortlisted players for {tc['label']}"
        assert (full_shortlist["Position_Group"] == tc["position_group"]).all()
        assert (within_budget["Market_Value_M"] <= float(tc["max_budget_millions"])).all()

        print(f"\n{tc['label']}")
        print(
            f"  Shortlisted: {len(full_shortlist)} | Within Budget: {len(within_budget)} | "
            f"Status: PASS"
        )
        if not within_budget.empty:
            cols = [
                "Name",
                "age",
                "overall_rating",
                "Tactical_Archetype",
                "Composite_Fit_Score",
                "Market_Value_M",
                "Predicted_Value_M",
                "Value_Source",
            ]
            print(within_budget[cols].head(5).to_string(index=False))
        else:
            print("  (No shortlisted top-10 fits under budget cap.)")


def main() -> None:
    eval_df = pd.read_csv(EVAL_METRICS_PATH)
    with TRAINED_MODEL_PATH.open("rb") as fh:
        bundle = pickle.load(fh)
    df = load_featured_data()

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        verify_metrics(eval_df, bundle)
        run_sanity_tests(df, bundle)

    output_text = buffer.getvalue()
    TEST_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_RESULTS_PATH.write_text(output_text, encoding="utf-8")
    print(output_text)
    print(f"\nSaved verification output to {TEST_RESULTS_PATH}")


if __name__ == "__main__":
    main()
