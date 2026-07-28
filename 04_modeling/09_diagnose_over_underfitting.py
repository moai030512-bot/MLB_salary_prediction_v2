"""Diagnose over/underfitting and re-rank models with a last-year holdout."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
MODELING = ROOT / "04_modeling"
RESULTS = MODELING / "results"
TARGET_RAW = "target_salary_total"
TARGET_LOG = "log1p_target_salary"


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, MODELING / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fold_parts(sample: pd.DataFrame, fold: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame]:
    start, end = fold["train_target_years"]
    train = sample.loc[sample["target_salary_season"].between(start, end)].copy()
    validation = sample.loc[
        sample["target_salary_season"].eq(int(fold["validation_target_year"]))
    ].copy()
    return train, validation


def selected_on_first_three(
    metrics: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    development = metrics.loc[metrics["fold"].le(3)]
    means = (
        development.groupby(group_columns, dropna=False)["mae_dollars"]
        .mean()
        .rename("development_mae_dollars")
        .reset_index()
    )
    return means.sort_values("development_mae_dollars").groupby(
        group_columns[:1], as_index=False, dropna=False
    ).first()


def diagnose_linear(
    linear,
    data: pd.DataFrame,
    manifest: dict[str, object],
    temporal: dict[str, object],
) -> list[dict[str, object]]:
    feature_set = manifest["feature_sets"]["linear_reduced_main"]
    numeric, categorical = feature_set["numeric"], feature_set["categorical"]
    sample = linear.validate_inputs(data, numeric, categorical, temporal)
    stored = pd.read_csv(RESULTS / "regularized_candidate_fold_metrics.csv")
    chosen = selected_on_first_three(stored, ["model_family", "candidate_id"])
    grid = {index: value for index, value in enumerate(linear.parameter_grid(), start=1)}
    rows: list[dict[str, object]] = []
    for choice in chosen.itertuples(index=False):
        parameters = grid[int(choice.candidate_id)]
        label = str(parameters["model_family"])
        for fold in temporal["folds"]:
            train, validation = fold_parts(sample, fold)
            features = numeric + categorical
            pipeline = linear.make_pipeline(
                label,
                float(parameters["alpha"]),
                parameters["l1_ratio"],
                numeric,
                categorical,
            )
            pipeline.fit(train[features], train[TARGET_LOG])
            for split, frame in [("train", train), ("validation", validation)]:
                prediction = pipeline.predict(frame[features])
                metrics = linear.metric_values(
                    frame[TARGET_LOG].to_numpy(),
                    frame[TARGET_RAW].to_numpy(),
                    prediction,
                )
                rows.append(
                    {
                        "model": label,
                        "family": label,
                        "candidate_id": int(choice.candidate_id),
                        "fold": int(fold["fold"]),
                        "validation_target_year": int(fold["validation_target_year"]),
                        "split": split,
                        "n": len(frame),
                        **metrics,
                    }
                )
    return rows


def diagnose_trees(
    trees,
    data: pd.DataFrame,
    manifest: dict[str, object],
    temporal: dict[str, object],
) -> list[dict[str, object]]:
    feature_set = manifest["feature_sets"]["tree_reduced_main"]
    numeric, categorical = feature_set["numeric"], feature_set["categorical"]
    sample = trees.validate_inputs(data, numeric, categorical, temporal)
    stored = pd.read_csv(RESULTS / "tree_candidate_fold_metrics.csv")
    chosen = selected_on_first_three(
        stored, ["model_family", "candidate_id", "target_mode"]
    )
    grid = {int(value["candidate_id"]): value for value in trees.parameter_grid()}
    rows: list[dict[str, object]] = []
    for choice in chosen.itertuples(index=False):
        parameters = grid[int(choice.candidate_id)]
        family = str(parameters["model_family"])
        target_mode = str(parameters["target_mode"])
        label = f"{family}__{target_mode}"
        for fold in temporal["folds"]:
            train, validation = fold_parts(sample, fold)
            features = numeric + categorical
            pipeline = trees.make_pipeline(parameters, numeric, categorical)
            pipeline.fit(train[features], trees.training_target(train, target_mode))
            for split, frame in [("train", train), ("validation", validation)]:
                raw = pipeline.predict(frame[features])
                prediction = trees.reconstruct_log_prediction(raw, frame, target_mode)
                metrics = trees.metric_values(
                    frame[TARGET_LOG].to_numpy(),
                    frame[TARGET_RAW].to_numpy(),
                    prediction,
                )
                rows.append(
                    {
                        "model": label,
                        "family": family,
                        "candidate_id": int(choice.candidate_id),
                        "fold": int(fold["fold"]),
                        "validation_target_year": int(fold["validation_target_year"]),
                        "split": split,
                        "n": len(frame),
                        **metrics,
                    }
                )
    return rows


def diagnose_two_stage(
    mixture,
    data: pd.DataFrame,
    manifest: dict[str, object],
    temporal: dict[str, object],
) -> list[dict[str, object]]:
    feature_set = manifest["feature_sets"]["tree_reduced_main"]
    numeric, categorical = feature_set["numeric"], feature_set["categorical"]
    features = numeric + categorical
    sample = data.loc[data["train_eligible_main_pa50"].eq(1)].copy()
    stored = pd.read_csv(RESULTS / "two_stage_candidate_fold_metrics.csv")
    development = stored.loc[
        stored["fold"].le(3) & stored["routing"].ne("oracle")
    ]
    choice = (
        development.groupby(["model", "classifier_family", "routing"])["mae_dollars"]
        .mean()
        .sort_values()
        .reset_index()
        .iloc[0]
    )
    rows: list[dict[str, object]] = []
    for fold in temporal["folds"]:
        train, validation = fold_parts(sample, fold)
        gate, experts = mixture.fit_gate_and_experts(
            train, features, numeric, categorical, choice["classifier_family"]
        )
        for split, frame in [("train", train), ("validation", validation)]:
            probabilities = mixture.aligned_probabilities(gate, frame, features)
            expert_predictions = mixture.expert_matrix(experts, frame, features)
            prediction = mixture.route_predictions(probabilities, expert_predictions)[
                choice["routing"]
            ]
            metrics = mixture.metric_values(frame[TARGET_RAW].to_numpy(), prediction)
            rows.append(
                {
                    "model": choice["model"],
                    "family": "two_stage",
                    "candidate_id": -1,
                    "fold": int(fold["fold"]),
                    "validation_target_year": int(fold["validation_target_year"]),
                    "split": split,
                    "n": len(frame),
                    **metrics,
                }
            )
    return rows


def diagnose_conditional(
    trees,
    mixture,
    data: pd.DataFrame,
    manifest: dict[str, object],
    temporal: dict[str, object],
) -> list[dict[str, object]]:
    feature_set = manifest["feature_sets"]["tree_reduced_main"]
    numeric, categorical = feature_set["numeric"], feature_set["categorical"]
    features = numeric + categorical
    sample = data.loc[data["train_eligible_main_pa50"].eq(1)].copy()
    tree_parameters = {
        int(candidate["candidate_id"]): candidate for candidate in trees.parameter_grid()
    }[26]
    threshold = float(
        json.loads(
            (MODELING / "config" / "conditional_ensemble_selection.json").read_text(
                encoding="utf-8"
            )
        )["selected_threshold"]
    )
    rows: list[dict[str, object]] = []
    for fold in temporal["folds"]:
        train, validation = fold_parts(sample, fold)
        final_pipeline = trees.make_pipeline(tree_parameters, numeric, categorical)
        final_pipeline.fit(
            train[features],
            trees.training_target(train, str(tree_parameters["target_mode"])),
        )
        gate, experts = mixture.fit_gate_and_experts(
            train, features, numeric, categorical, "extra_trees"
        )
        for split, frame in [("train", train), ("validation", validation)]:
            raw_final = final_pipeline.predict(frame[features])
            final_log = trees.reconstruct_log_prediction(
                raw_final, frame, str(tree_parameters["target_mode"])
            )
            final_dollars = trees.dollars_from_log(final_log)
            probabilities = mixture.aligned_probabilities(gate, frame, features)
            expert_predictions = mixture.expert_matrix(experts, frame, features)
            mixture_dollars = mixture.route_predictions(
                probabilities, expert_predictions
            )["soft_dollars"]
            high_salary_probability = probabilities[:, 2:].sum(axis=1)
            prediction = np.where(
                high_salary_probability >= threshold,
                mixture_dollars,
                final_dollars,
            )
            metrics = mixture.metric_values(frame[TARGET_RAW].to_numpy(), prediction)
            rows.append(
                {
                    "model": "conditional_ensemble",
                    "family": "conditional_ensemble",
                    "candidate_id": -1,
                    "fold": int(fold["fold"]),
                    "validation_target_year": int(fold["validation_target_year"]),
                    "split": split,
                    "n": len(frame),
                    **metrics,
                }
            )
    return rows


def summarize_gaps(diagnostics: pd.DataFrame, naive_mae: float) -> pd.DataFrame:
    wide = diagnostics.pivot_table(
        index=["model", "family", "candidate_id", "fold", "validation_target_year"],
        columns="split",
        values="mae_dollars",
    ).reset_index()
    wide["gap_dollars"] = wide["validation"] - wide["train"]
    wide["gap_percent_of_validation"] = 100 * wide["gap_dollars"] / wide["validation"]
    summary = (
        wide.groupby(["model", "family"], as_index=False)
        .agg(
            fold_count=("fold", "count"),
            train_mean_mae_dollars=("train", "mean"),
            validation_mean_mae_dollars=("validation", "mean"),
            mean_gap_dollars=("gap_dollars", "mean"),
            mean_gap_percent=("gap_percent_of_validation", "mean"),
            max_gap_percent=("gap_percent_of_validation", "max"),
            validation_std_mae_dollars=("validation", "std"),
        )
    )
    summary["beats_naive_validation"] = summary["validation_mean_mae_dollars"] < naive_mae
    summary["fit_diagnosis"] = np.select(
        [
            summary["mean_gap_percent"].ge(35),
            (~summary["beats_naive_validation"]) & summary["mean_gap_percent"].le(15),
            summary["mean_gap_percent"].between(20, 35, inclusive="left"),
        ],
        ["high_overfit_risk", "underfit_or_misspecified", "moderate_overfit_risk"],
        default="acceptable_gap",
    )
    return wide, summary.sort_values("validation_mean_mae_dollars")


def last_year_selection() -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add_selected(
        path: str,
        group: list[str],
        label_column: str,
        category: str,
    ) -> None:
        metrics = pd.read_csv(RESULTS / path)
        if category == "two_stage":
            metrics = metrics.loc[metrics["routing"].ne("oracle")].copy()
        development = (
            metrics.loc[metrics["fold"].le(3)]
            .groupby(group, dropna=False)["mae_dollars"]
            .mean()
            .sort_values()
            .reset_index()
        )
        if category in {"regularized", "tree"}:
            choices = development.sort_values("mae_dollars").groupby(
                group[0], as_index=False, dropna=False
            ).first()
        else:
            choices = development.iloc[[0]]
        for _, choice in choices.iterrows():
            mask = metrics["fold"].eq(4)
            for column in group:
                if pd.isna(choice[column]):
                    mask &= metrics[column].isna()
                else:
                    mask &= metrics[column].eq(choice[column])
            test = metrics.loc[mask].iloc[0]
            label = str(choice[label_column])
            if category == "tree":
                label = f"{label}__{choice['target_mode']}"
            rows.append(
                {
                    "model": label,
                    "category": category,
                    "development_2023_2025_mae_dollars": choice["mae_dollars"],
                    "test_2026_mae_dollars": test["mae_dollars"],
                    "selection_detail": ", ".join(
                        f"{column}={choice[column]}" for column in group if column != label_column
                    ),
                }
            )

    add_selected(
        "regularized_candidate_fold_metrics.csv",
        ["model_family", "candidate_id"],
        "model_family",
        "regularized",
    )
    add_selected(
        "tree_candidate_fold_metrics.csv",
        ["model_family", "target_mode", "candidate_id"],
        "model_family",
        "tree",
    )
    add_selected(
        "two_stage_candidate_fold_metrics.csv",
        ["model", "classifier_family", "routing"],
        "model",
        "two_stage",
    )

    threshold_metrics = pd.read_csv(
        RESULTS / "conditional_ensemble_threshold_fold_metrics.csv"
    )
    threshold_choice = (
        threshold_metrics.loc[threshold_metrics["fold"].le(3)]
        .groupby("threshold")["mae_dollars"]
        .mean()
        .sort_values()
        .reset_index()
        .iloc[0]
    )
    threshold_test = threshold_metrics.loc[
        threshold_metrics["fold"].eq(4)
        & np.isclose(threshold_metrics["threshold"], threshold_choice["threshold"])
    ].iloc[0]
    rows.append(
        {
            "model": "conditional_ensemble",
            "category": "conditional_ensemble",
            "development_2023_2025_mae_dollars": threshold_choice["mae_dollars"],
            "test_2026_mae_dollars": threshold_test["mae_dollars"],
            "selection_detail": f"threshold={threshold_choice['threshold']:.3f}",
        }
    )

    baseline = pd.read_csv(RESULTS / "baseline_fold_metrics.csv")
    for model, group in baseline.groupby("model"):
        rows.append(
            {
                "model": model,
                "category": "baseline",
                "development_2023_2025_mae_dollars": group.loc[
                    group["fold"].le(3), "mae_dollars"
                ].mean(),
                "test_2026_mae_dollars": group.loc[
                    group["fold"].eq(4), "mae_dollars"
                ].iloc[0],
                "selection_detail": "",
            }
        )
    result = pd.DataFrame(rows).sort_values("test_2026_mae_dollars").reset_index(drop=True)
    result["test_2026_rank"] = np.arange(1, len(result) + 1)
    return result


def bootstrap_top_model_differences(iterations: int = 10_000) -> pd.DataFrame:
    keys = ["fold", "Season", "target_salary_season", "playerid"]
    tree = pd.read_csv(RESULTS.parent / "predictions" / "tree_out_of_fold_predictions.csv")
    two_stage = pd.read_csv(
        RESULTS.parent / "predictions" / "two_stage_out_of_fold_predictions.csv"
    )
    conditional = pd.read_csv(
        RESULTS.parent / "predictions" / "conditional_ensemble_out_of_fold_predictions.csv"
    )
    frames = []
    for label, source, prediction_column, model_filter in [
        (
            "gradient_boosting",
            tree,
            "predicted_salary_dollars",
            "gradient_boosting__log_change_from_current",
        ),
        (
            "extra_trees",
            tree,
            "predicted_salary_dollars",
            "extra_trees__log_change_from_current",
        ),
        (
            "two_stage",
            two_stage,
            "predicted_salary_dollars",
            "two_stage_extra_trees__soft_dollars",
        ),
    ]:
        selected = source.loc[
            source["model"].eq(model_filter) & source["fold"].eq(4),
            keys + [TARGET_RAW, prediction_column],
        ].copy()
        selected[f"{label}_absolute_error"] = np.abs(
            selected[TARGET_RAW] - selected[prediction_column]
        )
        frames.append(selected[keys + [f"{label}_absolute_error"]])
    selected_conditional = conditional.loc[
        conditional["fold"].eq(4),
        keys + [TARGET_RAW, "conditional_prediction_dollars"],
    ].copy()
    selected_conditional["conditional_absolute_error"] = np.abs(
        selected_conditional[TARGET_RAW]
        - selected_conditional["conditional_prediction_dollars"]
    )
    combined = selected_conditional[keys + ["conditional_absolute_error"]]
    for frame in frames:
        combined = combined.merge(frame, on=keys, validate="one_to_one")

    rng = np.random.default_rng(42)
    sample_indices = rng.integers(0, len(combined), size=(iterations, len(combined)))
    rows = []
    reference = combined["conditional_absolute_error"].to_numpy()
    for label in ["gradient_boosting", "extra_trees", "two_stage"]:
        competitor = combined[f"{label}_absolute_error"].to_numpy()
        difference = competitor - reference
        bootstrap_means = difference[sample_indices].mean(axis=1)
        rows.append(
            {
                "comparison": f"{label}_minus_conditional",
                "n_2026": len(combined),
                "mae_difference_dollars": difference.mean(),
                "ci95_low_dollars": np.quantile(bootstrap_means, 0.025),
                "ci95_high_dollars": np.quantile(bootstrap_means, 0.975),
                "probability_conditional_better": np.mean(bootstrap_means > 0),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    linear = load_module("regularized_linear", "03_evaluate_regularized_linear.py")
    trees = load_module("tree_models", "04_evaluate_tree_models.py")
    mixture = load_module("two_stage", "07_evaluate_two_stage_mixture.py")
    data = pd.read_csv(
        ROOT / "02_data_preprocessing" / "model_ready" / "training_model_ready.csv",
        encoding="utf-8-sig",
    )
    manifest = json.loads(
        (ROOT / "02_data_preprocessing" / "model_ready" / "feature_manifest_final.json")
        .read_text(encoding="utf-8")
    )
    temporal = json.loads(
        (MODELING / "config" / "temporal_validation.json").read_text(encoding="utf-8")
    )
    naive = pd.read_csv(RESULTS / "baseline_summary_metrics.csv")
    naive_mae = float(
        naive.loc[naive["model"].eq("naive_current_salary"), "fold_mean_mae_dollars"].iloc[0]
    )

    rows = []
    rows.extend(diagnose_linear(linear, data, manifest, temporal))
    rows.extend(diagnose_trees(trees, data, manifest, temporal))
    rows.extend(diagnose_two_stage(mixture, data, manifest, temporal))
    rows.extend(diagnose_conditional(trees, mixture, data, manifest, temporal))
    diagnostics = pd.DataFrame(rows)
    gaps, summary = summarize_gaps(diagnostics, naive_mae)
    holdout = last_year_selection()
    bootstrap = bootstrap_top_model_differences()

    diagnostics.to_csv(RESULTS / "fit_diagnostics_by_split.csv", index=False, encoding="utf-8-sig")
    gaps.to_csv(RESULTS / "fit_gap_by_fold.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(RESULTS / "fit_diagnostic_summary.csv", index=False, encoding="utf-8-sig")
    holdout.to_csv(RESULTS / "model_selection_with_2026_holdout.csv", index=False, encoding="utf-8-sig")
    bootstrap.to_csv(
        RESULTS / "top_model_2026_paired_bootstrap.csv", index=False, encoding="utf-8-sig"
    )

    print("Fit diagnosis complete")
    print(summary.to_string(index=False))
    print("\n2026 holdout ranking")
    print(holdout.to_string(index=False))
    print("\nPaired 2026 bootstrap comparisons")
    print(bootstrap.to_string(index=False))


if __name__ == "__main__":
    main()
