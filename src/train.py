"""Model training, hyperparameter tuning, clustering, and cosine-matcher bundling
for Zero Ball Knowledge.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.matcher import TacticalMatcher

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURED_DATA_PATH = PROJECT_ROOT / "data" / "featured_players.csv"
TRAINED_MODEL_PATH = PROJECT_ROOT / "models" / "trained_model.pkl"
EVALUATION_METRICS_PATH = PROJECT_ROOT / "reports" / "evaluation_metrics.csv"

NON_FEATURE_COLS = {
    "Name",
    "Position_Group",
    "FIFA_Matched",
    "Primary_Playing_Style",
    "Tactical_Archetype",
    "value_euro",
    "wage_euro",
    "Archetype_Fit_Score",
}


def get_model_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """Build leakage-free feature column lists for clustering, classification, regression, and matching."""
    base_features = [
        c
        for c in df.columns
        if c not in NON_FEATURE_COLS and not c.startswith(("Style_", "Archetype_"))
    ]
    reg_features = base_features + ["wage_euro"]
    cluster_features = [
        c for c in df.columns if c.startswith("Style_") or c.startswith("Archetype_")
    ]
    cluster_features.remove("Archetype_Fit_Score")
    matcher_features = (
        [
            c
            for c in df.columns
            if c not in NON_FEATURE_COLS
            and not c.endswith("_pct")
            and not c.startswith(("Style_", "Archetype_"))
            and c not in {"age", "overall_rating", "potential"}
        ]
        + [c for c in df.columns if c.startswith("Style_")]
    )
    return {
        "clf_features": base_features,
        "reg_features": reg_features,
        "cluster_features": cluster_features,
        "matcher_features": matcher_features,
    }


def make_splits(
    df: pd.DataFrame,
    stratify_col: str = "Tactical_Archetype",
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified 70% Train / 15% Validation / 15% Test splits."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df[stratify_col],
        random_state=random_state,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df[stratify_col],
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def train_kmeans_clustering(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cluster_features: list[str],
    k_values: tuple[int, ...] = (4, 5, 6, 7, 8),
    random_state: int = 42,
) -> tuple[Pipeline, int, pd.DataFrame]:
    """Sweep k for K-Means on PCA-compressed tactical vectors and report Silhouette & Davies-Bouldin."""
    records: list[dict[str, float | int]] = []
    pipelines: dict[int, Pipeline] = {}

    X_train = train_df[cluster_features]
    X_val = val_df[cluster_features]
    X_test = test_df[cluster_features]

    for k in k_values:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=4, random_state=random_state)),
                ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=random_state)),
            ]
        )
        pipe.fit(X_train)
        pipelines[k] = pipe

        tr_proj = pipe[:-1].transform(X_train)
        va_proj = pipe[:-1].transform(X_val)
        te_proj = pipe[:-1].transform(X_test)

        tr_labels = pipe.predict(X_train)
        va_labels = pipe.predict(X_val)
        te_labels = pipe.predict(X_test)

        records.append(
            {
                "k": k,
                "Train_Silhouette": round(float(silhouette_score(tr_proj, tr_labels)), 4),
                "Val_Silhouette": round(float(silhouette_score(va_proj, va_labels)), 4),
                "Test_Silhouette": round(float(silhouette_score(te_proj, te_labels)), 4),
                "Train_Davies_Bouldin": round(float(davies_bouldin_score(tr_proj, tr_labels)), 4),
                "Val_Davies_Bouldin": round(float(davies_bouldin_score(va_proj, va_labels)), 4),
                "Test_Davies_Bouldin": round(float(davies_bouldin_score(te_proj, te_labels)), 4),
            }
        )

    metrics_df = pd.DataFrame(records)
    best_row = metrics_df.sort_values(
        ["Val_Silhouette", "Val_Davies_Bouldin"], ascending=[False, True]
    ).iloc[0]
    best_k = int(best_row["k"])
    logger.info(
        "Best K-Means k=%d | Val Silhouette=%.4f | Val Davies-Bouldin=%.4f",
        best_k,
        best_row["Val_Silhouette"],
        best_row["Val_Davies_Bouldin"],
    )
    return pipelines[best_k], best_k, metrics_df


def _eval_classifier(
    name: str,
    model: Pipeline,
    splits: dict[str, tuple[pd.DataFrame, pd.Series]],
    best_params: dict[str, object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split_name, (X, y) in splits.items():
        preds = model.predict(X)
        rows.append(
            {
                "Model": name,
                "Split": split_name,
                "Accuracy": round(float(accuracy_score(y, preds)), 4),
                "Precision": round(float(precision_score(y, preds, average="weighted", zero_division=0)), 4),
                "Recall": round(float(recall_score(y, preds, average="weighted", zero_division=0)), 4),
                "F1_Score": round(float(f1_score(y, preds, average="weighted", zero_division=0)), 4),
                "Best_Params": str(best_params) if split_name == "Test" else "",
            }
        )
    return rows


def train_classifiers(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    clf_features: list[str],
    random_state: int = 42,
) -> tuple[dict[str, Pipeline], str, pd.DataFrame]:
    """Tune RF, Gradient Boosting, and KNN classifiers to predict Tactical_Archetype."""
    target = "Tactical_Archetype"
    X_tr, y_tr = train_df[clf_features], train_df[target]
    X_va, y_va = val_df[clf_features], val_df[target]
    X_te, y_te = test_df[clf_features], test_df[target]
    splits = {"Train": (X_tr, y_tr), "Validation": (X_va, y_va), "Test": (X_te, y_te)}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    search_specs = {
        "Random Forest": RandomizedSearchCV(
            Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(random_state=random_state))]),
            param_distributions={
                "clf__n_estimators": [150, 250, 350],
                "clf__max_depth": [5, 6, 7, 8],
                "clf__min_samples_leaf": [4, 6, 8, 10],
                "clf__max_features": ["sqrt", 0.3],
            },
            n_iter=12,
            scoring="f1_weighted",
            cv=cv,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Gradient Boosting": RandomizedSearchCV(
            Pipeline([("scaler", StandardScaler()), ("clf", GradientBoostingClassifier(random_state=random_state))]),
            param_distributions={
                "clf__n_estimators": [50, 75, 100],
                "clf__max_depth": [2],
                "clf__learning_rate": [0.03, 0.05],
                "clf__subsample": [0.70, 0.80],
                "clf__min_samples_leaf": [8, 12, 16],
                "clf__max_features": ["sqrt", 0.4],
            },
            n_iter=12,
            scoring="f1_weighted",
            cv=cv,
            n_jobs=-1,
            random_state=random_state,
        ),
        "KNN": GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(weights="uniform"))]),
            param_grid={
                "clf__n_neighbors": [5, 7, 9, 11, 15],
                "clf__metric": ["euclidean", "manhattan", "cosine"],
            },
            scoring="f1_weighted",
            cv=cv,
            n_jobs=-1,
        ),
    }

    models: dict[str, Pipeline] = {}
    metric_rows: list[dict[str, object]] = []
    for name, search in search_specs.items():
        search.fit(X_tr, y_tr)
        best_pipe: Pipeline = search.best_estimator_
        models[name] = best_pipe
        metric_rows.extend(_eval_classifier(name, best_pipe, splits, search.best_params_))
        logger.info("Tuned Classifier %s | best_cv_f1=%.4f", name, search.best_score_)

    metrics_df = pd.DataFrame(metric_rows)
    val_only = metrics_df[metrics_df["Split"] == "Validation"].sort_values("F1_Score", ascending=False)
    best_name = str(val_only.iloc[0]["Model"])
    return models, best_name, metrics_df


def _eval_regressor(
    name: str,
    model: Pipeline,
    splits: dict[str, tuple[pd.DataFrame, pd.Series]],
    best_params: dict[str, object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split_name, (X, y) in splits.items():
        preds = np.clip(model.predict(X), 0.0, None)
        rows.append(
            {
                "Model": name,
                "Split": split_name,
                "MAE": round(float(mean_absolute_error(y, preds)), 2),
                "RMSE": round(float(root_mean_squared_error(y, preds)), 2),
                "R2": round(float(r2_score(y, preds)), 4),
                "Best_Params": str(best_params) if split_name == "Test" else "",
            }
        )
    return rows


def train_regressors(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    reg_features: list[str],
    random_state: int = 42,
) -> tuple[dict[str, Pipeline], str, pd.DataFrame]:
    """Tune RF, Gradient Boosting, and KNN regressors to estimate player value_euro."""
    target = "value_euro"
    X_tr, y_tr = train_df[reg_features], train_df[target]
    X_va, y_va = val_df[reg_features], val_df[target]
    X_te, y_te = test_df[reg_features], test_df[target]
    splits = {"Train": (X_tr, y_tr), "Validation": (X_va, y_va), "Test": (X_te, y_te)}

    search_specs = {
        "Random Forest": RandomizedSearchCV(
            Pipeline([("scaler", StandardScaler()), ("reg", RandomForestRegressor(random_state=random_state))]),
            param_distributions={
                "reg__n_estimators": [150, 250, 350],
                "reg__max_depth": [6, 8, 10],
                "reg__min_samples_leaf": [3, 5, 8],
                "reg__max_features": [0.5, 0.8, "sqrt"],
            },
            n_iter=12,
            scoring="r2",
            cv=5,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Gradient Boosting": RandomizedSearchCV(
            Pipeline([("scaler", StandardScaler()), ("reg", GradientBoostingRegressor(random_state=random_state))]),
            param_distributions={
                "reg__n_estimators": [80, 120, 150],
                "reg__max_depth": [2, 3],
                "reg__learning_rate": [0.03, 0.05],
                "reg__subsample": [0.75, 0.85],
                "reg__min_samples_leaf": [5, 8, 12],
            },
            n_iter=12,
            scoring="r2",
            cv=5,
            n_jobs=-1,
            random_state=random_state,
        ),
        "KNN": GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("reg", KNeighborsRegressor(weights="uniform"))]),
            param_grid={
                "reg__n_neighbors": [3, 5, 7, 9, 11],
                "reg__metric": ["euclidean", "manhattan"],
            },
            scoring="r2",
            cv=5,
            n_jobs=-1,
        ),
    }

    models: dict[str, Pipeline] = {}
    metric_rows: list[dict[str, object]] = []
    for name, search in search_specs.items():
        search.fit(X_tr, y_tr)
        best_pipe: Pipeline = search.best_estimator_
        models[name] = best_pipe
        metric_rows.extend(_eval_regressor(name, best_pipe, splits, search.best_params_))
        logger.info("Tuned Regressor %s | best_cv_r2=%.4f", name, search.best_score_)

    metrics_df = pd.DataFrame(metric_rows)
    val_only = metrics_df[metrics_df["Split"] == "Validation"].sort_values("R2", ascending=False)
    best_name = str(val_only.iloc[0]["Model"])
    return models, best_name, metrics_df


def _classifier_precision_at_k(
    y_true: pd.Series,
    y_proba: np.ndarray,
    classes: np.ndarray,
    k: int = 5,
) -> float:
    """Compute mean Precision@k across all classes using predicted probabilities."""
    y_arr = np.asarray(y_true)
    precisions: list[float] = []
    for idx, cls_label in enumerate(classes):
        top_k_idx = np.argsort(y_proba[:, idx])[::-1][:k]
        precisions.append(float(np.mean(y_arr[top_k_idx] == cls_label)))
    return float(np.mean(precisions))


def _matcher_precision_at_k(
    matcher: TacticalMatcher,
    split_df: pd.DataFrame,
    k: int = 5,
) -> float:
    """Compute average Precision@k of TacticalMatcher archetype retrieval on split_df."""
    from sklearn.metrics.pairwise import cosine_similarity

    X_split = matcher.scaler.transform(split_df[matcher.feature_cols])
    sim_mat = cosine_similarity(X_split, X_split)
    archetypes = split_df["Tactical_Archetype"].to_numpy()
    precisions: list[float] = []
    for i in range(len(split_df)):
        order = np.argsort(sim_mat[i])[::-1]
        neighbors = [j for j in order if j != i][:k]
        precisions.append(float(np.mean(archetypes[neighbors] == archetypes[i])))
    return float(np.mean(precisions))


def export_evaluation_metrics(
    bundle: dict[str, object],
    df: pd.DataFrame,
    output_path: Path = EVALUATION_METRICS_PATH,
) -> pd.DataFrame:
    """Compute unified Train/Val/Test metrics CSV from bundle and featured_players.csv."""
    train_df, val_df, test_df = make_splits(
        df, stratify_col="Tactical_Archetype", random_state=int(bundle["random_state"])
    )
    splits = [("Train", train_df), ("Validation", val_df), ("Test", test_df)]
    clf_features: list[str] = bundle["feature_sets"]["clf_features"]  # type: ignore[index]
    reg_features: list[str] = bundle["feature_sets"]["reg_features"]  # type: ignore[index]

    rows: list[dict[str, object]] = []
    clf_models: dict[str, Pipeline] = bundle["classifier_models"]  # type: ignore[assignment]
    for model_name, model in clf_models.items():
        for split_name, split_df in splits:
            y_true = split_df["Tactical_Archetype"]
            y_pred = model.predict(split_df[clf_features])
            y_proba = model.predict_proba(split_df[clf_features])
            rows.append(
                {
                    "Task": "Classification",
                    "Model": model_name,
                    "Split": split_name,
                    "F1_Score": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
                    "Precision_at_5": round(_classifier_precision_at_k(y_true, y_proba, model.classes_, k=5), 4),
                    "ROC_AUC": round(float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted", labels=model.classes_)), 4),
                    "MAE": np.nan,
                    "RMSE": np.nan,
                    "R2": np.nan,
                    "Silhouette_Score": np.nan,
                    "Davies_Bouldin": np.nan,
                }
            )

    reg_models: dict[str, Pipeline] = bundle["regressor_models"]  # type: ignore[assignment]
    for model_name, model in reg_models.items():
        for split_name, split_df in splits:
            y_true = split_df["value_euro"]
            y_pred = np.clip(model.predict(split_df[reg_features]), 0.0, None)
            rows.append(
                {
                    "Task": "Regression",
                    "Model": model_name,
                    "Split": split_name,
                    "F1_Score": np.nan,
                    "Precision_at_5": np.nan,
                    "ROC_AUC": np.nan,
                    "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
                    "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
                    "R2": round(float(r2_score(y_true, y_pred)), 4),
                    "Silhouette_Score": np.nan,
                    "Davies_Bouldin": np.nan,
                }
            )

    best_k = int(bundle["best_kmeans_k"])
    km_df: pd.DataFrame = bundle["kmeans_metrics"]  # type: ignore[assignment]
    km_row = km_df[km_df["k"] == best_k].iloc[0]
    for split_name, prefix in [("Train", "Train"), ("Validation", "Val"), ("Test", "Test")]:
        rows.append(
            {
                "Task": "Clustering",
                "Model": f"K-Means (k={best_k})",
                "Split": split_name,
                "F1_Score": np.nan,
                "Precision_at_5": np.nan,
                "ROC_AUC": np.nan,
                "MAE": np.nan,
                "RMSE": np.nan,
                "R2": np.nan,
                "Silhouette_Score": float(km_row[f"{prefix}_Silhouette"]),
                "Davies_Bouldin": float(km_row[f"{prefix}_Davies_Bouldin"]),
            }
        )

    matcher: TacticalMatcher = bundle["tactical_matcher"]  # type: ignore[assignment]
    for split_name, split_df in splits:
        rows.append(
            {
                "Task": "Tactical_Matcher",
                "Model": "Cosine Similarity",
                "Split": split_name,
                "F1_Score": np.nan,
                "Precision_at_5": round(_matcher_precision_at_k(matcher, split_df, k=5), 4),
                "ROC_AUC": np.nan,
                "MAE": np.nan,
                "RMSE": np.nan,
                "R2": np.nan,
                "Silhouette_Score": np.nan,
                "Davies_Bouldin": np.nan,
            }
        )

    eval_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(output_path, index=False)
    logger.info("Saved evaluation metrics CSV (%s) to %s", eval_df.shape, output_path)
    return eval_df


def run_training_pipeline(
    featured_path: Path = FEATURED_DATA_PATH,
    model_output_path: Path = TRAINED_MODEL_PATH,
    eval_output_path: Path = EVALUATION_METRICS_PATH,
    random_state: int = 42,
) -> dict[str, object]:
    """Run full 70/15/15 training pipeline and serialize models/trained_model.pkl."""
    df = pd.read_csv(featured_path)
    feature_sets = get_model_feature_sets(df)
    train_df, val_df, test_df = make_splits(df, stratify_col="Tactical_Archetype", random_state=random_state)

    kmeans_pipe, best_k, kmeans_metrics = train_kmeans_clustering(
        train_df, val_df, test_df, feature_sets["cluster_features"], random_state=random_state
    )
    clf_models, best_clf_name, clf_metrics = train_classifiers(
        train_df, val_df, test_df, feature_sets["clf_features"], random_state=random_state
    )
    reg_models, best_reg_name, reg_metrics = train_regressors(
        train_df, val_df, test_df, feature_sets["reg_features"], random_state=random_state
    )

    matcher = TacticalMatcher(feature_cols=feature_sets["matcher_features"]).fit(
        train_df=train_df, catalog_df=df
    )

    bundle = {
        "classifier_pipeline": clf_models[best_clf_name],
        "classifier_models": clf_models,
        "best_classifier_name": best_clf_name,
        "regressor_pipeline": reg_models[best_reg_name],
        "regressor_models": reg_models,
        "best_regressor_name": best_reg_name,
        "kmeans_pipeline": kmeans_pipe,
        "best_kmeans_k": best_k,
        "tactical_matcher": matcher,
        "feature_sets": feature_sets,
        "kmeans_metrics": kmeans_metrics,
        "clf_metrics": clf_metrics,
        "reg_metrics": reg_metrics,
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "random_state": random_state,
    }

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    with model_output_path.open("wb") as fh:
        pickle.dump(bundle, fh)
    logger.info("Saved full model bundle to %s", model_output_path)
    export_evaluation_metrics(bundle, df, output_path=eval_output_path)
    return bundle


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    results = run_training_pipeline()
    print("\n--- K-Means Clustering Metrics ---")
    print(results["kmeans_metrics"].to_string(index=False))
    print("\n--- Classifier Train/Val/Test Comparison ---")
    print(results["clf_metrics"][["Model", "Split", "Accuracy", "Precision", "Recall", "F1_Score"]].to_string(index=False))
    print("\n--- Regressor Train/Val/Test Comparison ---")
    print(results["reg_metrics"][["Model", "Split", "MAE", "RMSE", "R2"]].to_string(index=False))
    print("\nSample Cosine Similarity for Kylian Mbappé:")
    print(results["tactical_matcher"].find_similar_players("Kylian Mbappé", top_n=5)[["Name", "Position_Group", "Tactical_Archetype", "Cosine_Similarity"]].to_string(index=False))
