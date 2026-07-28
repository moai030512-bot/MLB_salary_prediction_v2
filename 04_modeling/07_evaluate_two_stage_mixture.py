"""Evaluate and refit a salary-band classifier plus band-specific regressors.

The outer validation folds are identical to the existing temporal evaluation.
The gate predicts one of five next-season salary bands.  A separate regressor is
trained inside each observed target band.  Hard routing and probability-weighted
soft routing are compared, along with an oracle route that uses the true band
only as a diagnostic upper bound.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TARGET_LOG = "log1p_target_salary"
TARGET_RAW = "target_salary_total"
CURRENT_LOG = "log1p_current_salary"
RANDOM_STATE = 42
ID_COLUMNS = ["Season", "target_salary_season", "Player", "playerid"]
BAND_LABELS = ["under_1m", "1m_5m", "5m_10m", "10m_20m", "20m_plus"]
BAND_DISPLAY = ["Under $1M", "$1M-$5M", "$5M-$10M", "$10M-$20M", "$20M+"]
BAND_EDGES = np.array([0.0, 1_000_000.0, 5_000_000.0, 10_000_000.0, 20_000_000.0, np.inf])


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    modeling = project_root / "04_modeling"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-input",
        type=Path,
        default=project_root / "02_data_preprocessing" / "model_ready" / "training_model_ready.csv",
    )
    parser.add_argument(
        "--prediction-input",
        type=Path,
        default=project_root / "02_data_preprocessing" / "model_ready" / "prediction_2027_model_ready.csv",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=project_root / "02_data_preprocessing" / "model_ready" / "feature_manifest_final.json",
    )
    parser.add_argument(
        "--temporal-config",
        type=Path,
        default=modeling / "config" / "temporal_validation.json",
    )
    parser.add_argument(
        "--final-oof",
        type=Path,
        default=modeling / "predictions" / "tree_out_of_fold_predictions.csv",
    )
    parser.add_argument(
        "--final-selection",
        type=Path,
        default=modeling / "config" / "final_model_selection.json",
    )
    parser.add_argument("--output-dir", type=Path, default=modeling)
    return parser.parse_args()


def salary_band_index(values: pd.Series | np.ndarray) -> np.ndarray:
    raw = np.asarray(values, dtype=float)
    # right=False gives [0, 1M), [1M, 5M), ... and includes zero.
    return np.clip(np.digitize(raw, BAND_EDGES[1:-1], right=False), 0, len(BAND_LABELS) - 1)


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_classifier(
    family: str,
    numeric: list[str],
    categorical: list[str],
) -> Pipeline:
    if family == "gradient_boosting":
        model = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=10,
            loss="log_loss",
            random_state=RANDOM_STATE,
        )
    elif family == "extra_trees":
        model = ExtraTreesClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_leaf=5,
            max_features=0.8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unsupported classifier family: {family}")
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(numeric, categorical)),
            ("model", model),
        ]
    )


def make_expert(numeric: list[str], categorical: list[str]) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(numeric, categorical)),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=150,
                    learning_rate=0.03,
                    max_depth=2,
                    min_samples_leaf=5,
                    loss="huber",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def clip_to_band(prediction: np.ndarray, band_index: int) -> np.ndarray:
    lower = BAND_EDGES[band_index]
    upper = BAND_EDGES[band_index + 1]
    clipped = np.maximum(np.asarray(prediction, dtype=float), lower)
    if np.isfinite(upper):
        clipped = np.minimum(clipped, np.nextafter(upper, lower))
    return clipped


def metric_values(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual_log = np.log1p(np.asarray(actual, dtype=float))
    predicted = np.maximum(0.0, np.asarray(predicted, dtype=float))
    predicted_log = np.log1p(predicted)
    return {
        "mae_dollars": mean_absolute_error(actual, predicted),
        "rmse_dollars": mean_squared_error(actual, predicted) ** 0.5,
        "median_absolute_error_dollars": median_absolute_error(actual, predicted),
        "rmse_log1p_salary": mean_squared_error(actual_log, predicted_log) ** 0.5,
        "r2_log1p_salary": r2_score(actual_log, predicted_log),
    }


def fit_gate_and_experts(
    train: pd.DataFrame,
    feature_columns: list[str],
    numeric: list[str],
    categorical: list[str],
    classifier_family: str,
) -> tuple[Pipeline, dict[int, Pipeline]]:
    bands = salary_band_index(train[TARGET_RAW])
    gate = make_classifier(classifier_family, numeric, categorical)
    if classifier_family == "gradient_boosting":
        counts = np.bincount(bands, minlength=len(BAND_LABELS))
        weights = len(bands) / (len(BAND_LABELS) * counts[bands])
        gate.fit(train[feature_columns], bands, model__sample_weight=weights)
    else:
        gate.fit(train[feature_columns], bands)

    experts: dict[int, Pipeline] = {}
    for band_index in range(len(BAND_LABELS)):
        band_train = train.loc[bands == band_index]
        if len(band_train) < 25:
            raise ValueError(f"Too few training rows in {BAND_LABELS[band_index]}: {len(band_train)}")
        expert = make_expert(numeric, categorical)
        expert.fit(band_train[feature_columns], band_train[TARGET_LOG].to_numpy(dtype=float))
        experts[band_index] = expert
    return gate, experts


def expert_matrix(
    experts: dict[int, Pipeline],
    data: pd.DataFrame,
    feature_columns: list[str],
) -> np.ndarray:
    columns: list[np.ndarray] = []
    for band_index in range(len(BAND_LABELS)):
        log_prediction = experts[band_index].predict(data[feature_columns])
        dollar_prediction = np.maximum(0.0, np.expm1(log_prediction))
        columns.append(clip_to_band(dollar_prediction, band_index))
    return np.column_stack(columns)


def aligned_probabilities(gate: Pipeline, data: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    raw = gate.predict_proba(data[feature_columns])
    classes = np.asarray(gate.named_steps["model"].classes_, dtype=int)
    aligned = np.zeros((len(data), len(BAND_LABELS)), dtype=float)
    aligned[:, classes] = raw
    return aligned


def route_predictions(
    probabilities: np.ndarray,
    experts: np.ndarray,
    actual_band: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    predicted_band = probabilities.argmax(axis=1)
    row_index = np.arange(len(predicted_band))
    routed = {
        "hard": experts[row_index, predicted_band],
        "soft_dollars": np.sum(probabilities * experts, axis=1),
        "soft_log": np.expm1(np.sum(probabilities * np.log1p(experts), axis=1)),
    }
    if actual_band is not None:
        routed["oracle"] = experts[row_index, actual_band]
    return routed


def validation_samples(
    sample: pd.DataFrame,
    fold_config: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_start, train_end = fold_config["train_target_years"]
    validation_year = int(fold_config["validation_target_year"])
    train = sample.loc[sample["target_salary_season"].between(train_start, train_end)].copy()
    validation = sample.loc[sample["target_salary_season"].eq(validation_year)].copy()
    if len(train) != int(fold_config["train_rows"]) or len(validation) != int(fold_config["validation_rows"]):
        raise ValueError("Temporal fold row counts do not match the saved configuration.")
    return train, validation


def evaluate(
    sample: pd.DataFrame,
    feature_columns: list[str],
    numeric: list[str],
    categorical: list[str],
    temporal: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, object]] = []
    classification_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    confusion_frames: list[pd.DataFrame] = []

    for classifier_family in ["gradient_boosting", "extra_trees"]:
        for fold_config in temporal["folds"]:
            fold = int(fold_config["fold"])
            validation_year = int(fold_config["validation_target_year"])
            train, validation = validation_samples(sample, fold_config)
            gate, experts = fit_gate_and_experts(
                train, feature_columns, numeric, categorical, classifier_family
            )
            actual_band = salary_band_index(validation[TARGET_RAW])
            probabilities = aligned_probabilities(gate, validation, feature_columns)
            predicted_band = probabilities.argmax(axis=1)
            expert_predictions = expert_matrix(experts, validation, feature_columns)
            routed = route_predictions(probabilities, expert_predictions, actual_band)

            classification_rows.append(
                {
                    "classifier_family": classifier_family,
                    "fold": fold,
                    "validation_target_year": validation_year,
                    "n": len(validation),
                    "accuracy": accuracy_score(actual_band, predicted_band),
                    "macro_f1": f1_score(actual_band, predicted_band, average="macro"),
                    "within_one_band_accuracy": np.mean(np.abs(actual_band - predicted_band) <= 1),
                    "mean_absolute_band_error": np.mean(np.abs(actual_band - predicted_band)),
                }
            )
            cm = confusion_matrix(actual_band, predicted_band, labels=range(len(BAND_LABELS)))
            confusion_frame = pd.DataFrame(cm, index=BAND_LABELS, columns=BAND_LABELS)
            confusion_frame = confusion_frame.rename_axis("actual_band").reset_index()
            confusion_frame.insert(0, "validation_target_year", validation_year)
            confusion_frame.insert(0, "fold", fold)
            confusion_frame.insert(0, "classifier_family", classifier_family)
            confusion_frames.append(confusion_frame)

            for routing, prediction in routed.items():
                model = f"two_stage_{classifier_family}__{routing}"
                metrics = metric_values(validation[TARGET_RAW].to_numpy(dtype=float), prediction)
                metric_rows.append(
                    {
                        "model": model,
                        "classifier_family": classifier_family,
                        "routing": routing,
                        "fold": fold,
                        "validation_target_year": validation_year,
                        "n": len(validation),
                        **metrics,
                    }
                )
                frame = validation[
                    ID_COLUMNS + ["current_contract_stage", TARGET_RAW, TARGET_LOG, CURRENT_LOG]
                ].copy()
                frame.insert(0, "model", model)
                frame.insert(1, "fold", fold)
                frame["actual_band_index"] = actual_band
                frame["actual_salary_band"] = [BAND_DISPLAY[index] for index in actual_band]
                frame["predicted_band_index"] = predicted_band
                frame["predicted_salary_band"] = [BAND_DISPLAY[index] for index in predicted_band]
                for band_index, band_label in enumerate(BAND_LABELS):
                    frame[f"prob_{band_label}"] = probabilities[:, band_index]
                frame["predicted_salary_dollars"] = prediction
                frame["predicted_log1p_salary"] = np.log1p(prediction)
                frame["absolute_error_dollars"] = np.abs(
                    validation[TARGET_RAW].to_numpy(dtype=float) - prediction
                )
                prediction_frames.append(frame)

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(classification_rows),
        pd.concat(prediction_frames, ignore_index=True),
        pd.concat(confusion_frames, ignore_index=True),
    )


def summarize_models(metrics: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model, fold_metrics in metrics.groupby("model"):
        model_predictions = predictions.loc[predictions["model"].eq(model)]
        combined = metric_values(
            model_predictions[TARGET_RAW].to_numpy(dtype=float),
            model_predictions["predicted_salary_dollars"].to_numpy(dtype=float),
        )
        first = fold_metrics.iloc[0]
        rows.append(
            {
                "model": model,
                "classifier_family": first["classifier_family"],
                "routing": first["routing"],
                "fold_count": len(fold_metrics),
                "oof_rows": len(model_predictions),
                "fold_mean_mae_dollars": fold_metrics["mae_dollars"].mean(),
                "fold_std_mae_dollars": fold_metrics["mae_dollars"].std(ddof=1),
                "combined_oof_mae_dollars": combined["mae_dollars"],
                "combined_oof_rmse_dollars": combined["rmse_dollars"],
                "combined_oof_median_absolute_error_dollars": combined[
                    "median_absolute_error_dollars"
                ],
                "combined_oof_rmse_log1p_salary": combined["rmse_log1p_salary"],
                "combined_oof_r2_log1p_salary": combined["r2_log1p_salary"],
            }
        )
    summary = pd.DataFrame(rows)
    summary["rank_by_fold_mean_mae"] = (
        summary["fold_mean_mae_dollars"].rank(method="min").astype(int)
    )
    return summary.sort_values("rank_by_fold_mean_mae").reset_index(drop=True)


def error_by_band(predictions: pd.DataFrame, selected_model: str) -> pd.DataFrame:
    selected = predictions.loc[predictions["model"].eq(selected_model)].copy()
    selected["signed_error_dollars"] = (
        selected["predicted_salary_dollars"] - selected[TARGET_RAW]
    )
    rows: list[dict[str, object]] = []
    for display in BAND_DISPLAY:
        group = selected.loc[selected["actual_salary_band"].eq(display)]
        rows.append(
            {
                "salary_band": display,
                "n": len(group),
                "mae_dollars": group["absolute_error_dollars"].mean(),
                "median_absolute_error_dollars": group["absolute_error_dollars"].median(),
                "mean_error_dollars": group["signed_error_dollars"].mean(),
                "actual_salary_median": group[TARGET_RAW].median(),
                "predicted_salary_median": group["predicted_salary_dollars"].median(),
            }
        )
    return pd.DataFrame(rows)


def compare_with_final(
    summary: pd.DataFrame,
    final_oof_path: Path,
    final_model: str,
    selected_model: str,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    final_all = pd.read_csv(final_oof_path, encoding="utf-8-sig")
    final = final_all.loc[final_all["model"].eq(final_model)].copy()
    selected = predictions.loc[predictions["model"].eq(selected_model)].copy()
    if len(final) != len(selected):
        raise ValueError("Existing final-model OOF predictions are missing or incomplete.")
    final_metrics = metric_values(
        final[TARGET_RAW].to_numpy(dtype=float),
        final["predicted_salary_dollars"].to_numpy(dtype=float),
    )
    final_fold_mae = (
        final.groupby("fold")
        .apply(
            lambda group: mean_absolute_error(
                group[TARGET_RAW], group["predicted_salary_dollars"]
            ),
            include_groups=False,
        )
        .mean()
    )
    selected_summary = summary.loc[summary["model"].eq(selected_model)].iloc[0]
    comparison = pd.DataFrame(
        [
            {
                "model": final_model,
                "fold_mean_mae_dollars": final_fold_mae,
                "combined_oof_mae_dollars": final_metrics["mae_dollars"],
                "combined_oof_rmse_dollars": final_metrics["rmse_dollars"],
                "combined_oof_median_absolute_error_dollars": final_metrics[
                    "median_absolute_error_dollars"
                ],
                "combined_oof_r2_log1p_salary": final_metrics["r2_log1p_salary"],
            },
            {
                "model": selected_model,
                "fold_mean_mae_dollars": selected_summary["fold_mean_mae_dollars"],
                "combined_oof_mae_dollars": selected_summary["combined_oof_mae_dollars"],
                "combined_oof_rmse_dollars": selected_summary["combined_oof_rmse_dollars"],
                "combined_oof_median_absolute_error_dollars": selected_summary[
                    "combined_oof_median_absolute_error_dollars"
                ],
                "combined_oof_r2_log1p_salary": selected_summary[
                    "combined_oof_r2_log1p_salary"
                ],
            },
        ]
    )
    base_mae = float(comparison.iloc[0]["fold_mean_mae_dollars"])
    comparison["mae_change_vs_final_dollars"] = (
        comparison["fold_mean_mae_dollars"] - base_mae
    )
    comparison["mae_change_vs_final_percent"] = (
        comparison["mae_change_vs_final_dollars"] / base_mae * 100
    )

    selected["salary_band"] = selected["actual_salary_band"]
    final["salary_band"] = [
        BAND_DISPLAY[index] for index in salary_band_index(final[TARGET_RAW])
    ]
    rows: list[dict[str, object]] = []
    for display in BAND_DISPLAY:
        final_group = final.loc[final["salary_band"].eq(display)]
        mixture_group = selected.loc[selected["salary_band"].eq(display)]
        final_mae = mean_absolute_error(
            final_group[TARGET_RAW], final_group["predicted_salary_dollars"]
        )
        mixture_mae = mean_absolute_error(
            mixture_group[TARGET_RAW], mixture_group["predicted_salary_dollars"]
        )
        rows.append(
            {
                "salary_band": display,
                "n": len(final_group),
                "final_model_mae_dollars": final_mae,
                "two_stage_mae_dollars": mixture_mae,
                "mae_change_dollars": mixture_mae - final_mae,
                "mae_change_percent": (mixture_mae - final_mae) / final_mae * 100,
            }
        )
    return comparison, pd.DataFrame(rows)


def build_2027_predictions(
    prediction_sample: pd.DataFrame,
    feature_columns: list[str],
    gate: Pipeline,
    experts: dict[int, Pipeline],
    selected_routing: str,
) -> pd.DataFrame:
    probabilities = aligned_probabilities(gate, prediction_sample, feature_columns)
    predicted_band = probabilities.argmax(axis=1)
    expert_predictions = expert_matrix(experts, prediction_sample, feature_columns)
    prediction = route_predictions(probabilities, expert_predictions)[selected_routing]
    current_salary = np.maximum(
        0.0, np.expm1(prediction_sample[CURRENT_LOG].to_numpy(dtype=float))
    )
    desired = [
        "Player",
        "playerid",
        "Team",
        "player_position",
        "current_contract_stage",
        "current_age",
        "current_service_total_days",
        "PA",
        "AVG",
        "value_war_per_600_pa",
    ]
    output = prediction_sample[[column for column in desired if column in prediction_sample]].copy()
    output.insert(0, "feature_season", prediction_sample["Season"].astype(int).to_numpy())
    output.insert(
        1,
        "predicted_salary_season",
        prediction_sample["target_salary_season"].astype(int).to_numpy(),
    )
    output["predicted_band_index"] = predicted_band
    output["predicted_salary_band"] = [BAND_DISPLAY[index] for index in predicted_band]
    for index, label in enumerate(BAND_LABELS):
        output[f"prob_{label}"] = probabilities[:, index]
        output[f"expert_{label}_prediction"] = expert_predictions[:, index]
    output["current_salary_2026"] = current_salary
    output["predicted_salary_2027"] = prediction
    output["predicted_change_dollars"] = prediction - current_salary
    output["predicted_change_percent"] = np.where(
        current_salary > 0,
        (prediction - current_salary) / current_salary * 100,
        np.nan,
    )
    output["prediction_rank"] = (
        output["predicted_salary_2027"].rank(method="min", ascending=False).astype(int)
    )
    output["prediction_snapshot_note"] = (
        "two-stage mixture using 2026 partial-season rate-safe features"
    )
    return output.sort_values(
        ["predicted_salary_2027", "Player"], ascending=[False, True]
    ).reset_index(drop=True)


def prediction_summaries(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    salary = predictions["predicted_salary_2027"]
    overall = pd.DataFrame(
        [
            {
                "prediction_year": 2027,
                "n": len(predictions),
                "mean": salary.mean(),
                "median": salary.median(),
                "p25": salary.quantile(0.25),
                "p75": salary.quantile(0.75),
                "p90": salary.quantile(0.90),
                "minimum": salary.min(),
                "maximum": salary.max(),
                "predicted_increase_count": predictions["predicted_change_dollars"].gt(0).sum(),
                "predicted_decrease_count": predictions["predicted_change_dollars"].lt(0).sum(),
            }
        ]
    )
    by_band = (
        predictions.groupby("predicted_salary_band", observed=False)["predicted_salary_2027"]
        .agg(n="count", mean="mean", median="median", minimum="min", maximum="max")
        .reindex(BAND_DISPLAY)
        .reset_index()
    )
    return overall, by_band


def save_diagnostic_figure(
    comparison: pd.DataFrame,
    band_comparison: pd.DataFrame,
    classification: pd.DataFrame,
    selected_predictions: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    axes[0, 0].bar(
        ["Current final model", "Two-stage mixture"],
        comparison["fold_mean_mae_dollars"] / 1_000_000,
        color=["#4C78A8", "#E45756"],
    )
    axes[0, 0].set_ylabel("Four-fold mean MAE ($ millions)")
    axes[0, 0].set_title("Overall temporal-validation MAE")
    for index, value in enumerate(comparison["fold_mean_mae_dollars"]):
        axes[0, 0].text(index, value / 1_000_000, f"${value / 1_000_000:.2f}M", ha="center", va="bottom")

    x = np.arange(len(BAND_DISPLAY))
    width = 0.38
    axes[0, 1].bar(
        x - width / 2,
        band_comparison["final_model_mae_dollars"] / 1_000_000,
        width,
        label="Current final model",
    )
    axes[0, 1].bar(
        x + width / 2,
        band_comparison["two_stage_mae_dollars"] / 1_000_000,
        width,
        label="Two-stage mixture",
    )
    axes[0, 1].set_xticks(x, BAND_DISPLAY, rotation=20)
    axes[0, 1].set_ylabel("MAE ($ millions)")
    axes[0, 1].set_title("MAE by actual salary band")
    axes[0, 1].legend()

    class_year = classification.groupby("validation_target_year").agg(
        accuracy=("accuracy", "mean"),
        within_one=("within_one_band_accuracy", "mean"),
    )
    axes[1, 0].plot(class_year.index, class_year["accuracy"], marker="o", label="Exact band")
    axes[1, 0].plot(
        class_year.index, class_year["within_one"], marker="o", label="Within one band"
    )
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_xticks(class_year.index)
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].set_title("Salary-band classification accuracy")
    axes[1, 0].legend()

    axes[1, 1].scatter(
        selected_predictions[TARGET_RAW] / 1_000_000,
        selected_predictions["predicted_salary_dollars"] / 1_000_000,
        alpha=0.3,
        s=18,
    )
    maximum = max(
        selected_predictions[TARGET_RAW].max(),
        selected_predictions["predicted_salary_dollars"].max(),
    ) / 1_000_000
    axes[1, 1].plot([0, maximum], [0, maximum], linestyle="--", color="black")
    axes[1, 1].set_xlabel("Actual salary ($ millions)")
    axes[1, 1].set_ylabel("Predicted salary ($ millions)")
    axes[1, 1].set_title("Two-stage out-of-fold predictions")

    fig.suptitle("Two-stage salary-band mixture diagnostics", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    result_dir = output_dir / "results"
    prediction_dir = output_dir / "predictions"
    config_dir = output_dir / "config"
    model_dir = output_dir / "models"
    figure_dir = output_dir / "figures"
    for directory in [result_dir, prediction_dir, config_dir, model_dir, figure_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    training = pd.read_csv(args.training_input.resolve(), encoding="utf-8-sig")
    prediction = pd.read_csv(args.prediction_input.resolve(), encoding="utf-8-sig")
    manifest = json.loads(args.manifest.resolve().read_text(encoding="utf-8"))
    temporal = json.loads(args.temporal_config.resolve().read_text(encoding="utf-8"))
    feature_set = manifest["feature_sets"]["tree_reduced_main"]
    numeric = feature_set["numeric"]
    categorical = feature_set["categorical"]
    feature_columns = numeric + categorical

    required_train = set(
        feature_columns
        + ID_COLUMNS
        + [TARGET_RAW, TARGET_LOG, CURRENT_LOG, "train_eligible_main_pa50"]
    )
    required_prediction = set(
        feature_columns
        + ID_COLUMNS
        + [CURRENT_LOG, "predict_eligible_main_pa50"]
    )
    missing_train = sorted(required_train - set(training.columns))
    missing_prediction = sorted(required_prediction - set(prediction.columns))
    if missing_train or missing_prediction:
        raise ValueError(
            f"Missing inputs: training={missing_train}, prediction={missing_prediction}"
        )
    sample = training.loc[training["train_eligible_main_pa50"].eq(1)].copy()
    prediction_sample = prediction.loc[prediction["predict_eligible_main_pa50"].eq(1)].copy()
    if len(sample) != int(temporal["final_fit"]["rows"]):
        raise ValueError("Training row count does not match temporal configuration.")
    if len(prediction_sample) != int(temporal["final_prediction"]["rows"]):
        raise ValueError("Prediction row count does not match temporal configuration.")

    fold_metrics, classification, oof_predictions, confusion = evaluate(
        sample, feature_columns, numeric, categorical, temporal
    )
    summary = summarize_models(fold_metrics, oof_predictions)
    final_selection = json.loads(
        args.final_selection.resolve().read_text(encoding="utf-8")
    )
    final_model = str(final_selection["selected_model"])
    eligible = summary.loc[~summary["routing"].eq("oracle")].copy()
    selected_model = str(eligible.iloc[0]["model"])
    selected_row = eligible.iloc[0]
    selected_family = str(selected_row["classifier_family"])
    selected_routing = str(selected_row["routing"])
    selected_oof = oof_predictions.loc[oof_predictions["model"].eq(selected_model)].copy()
    selected_band_error = error_by_band(oof_predictions, selected_model)
    comparison, band_comparison = compare_with_final(
        summary, args.final_oof.resolve(), final_model, selected_model, oof_predictions
    )

    gate, experts = fit_gate_and_experts(
        sample, feature_columns, numeric, categorical, selected_family
    )
    predictions_2027 = build_2027_predictions(
        prediction_sample, feature_columns, gate, experts, selected_routing
    )
    if not np.isfinite(predictions_2027["predicted_salary_2027"]).all():
        raise ValueError("Non-finite 2027 predictions were produced.")
    prediction_summary, prediction_by_band = prediction_summaries(predictions_2027)

    existing_final = pd.read_csv(args.final_oof.resolve(), encoding="utf-8-sig")
    existing_final = existing_final.loc[existing_final["model"].eq(final_model)]
    year_rows: list[dict[str, object]] = []
    for validation_year in sorted(selected_oof["target_salary_season"].unique()):
        final_year = existing_final.loc[
            existing_final["target_salary_season"].eq(validation_year)
        ]
        mixture_year = selected_oof.loc[
            selected_oof["target_salary_season"].eq(validation_year)
        ]
        final_mae = mean_absolute_error(
            final_year[TARGET_RAW], final_year["predicted_salary_dollars"]
        )
        mixture_mae = mean_absolute_error(
            mixture_year[TARGET_RAW], mixture_year["predicted_salary_dollars"]
        )
        year_rows.append(
            {
                "validation_target_year": int(validation_year),
                "n": len(mixture_year),
                "final_model_mae_dollars": final_mae,
                "two_stage_mae_dollars": mixture_mae,
                "mae_change_dollars": mixture_mae - final_mae,
                "mae_change_percent": (mixture_mae - final_mae) / final_mae * 100,
            }
        )
    year_comparison = pd.DataFrame(year_rows)

    artifact = {
        "gate": gate,
        "experts": experts,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "band_edges": BAND_EDGES,
        "band_labels": BAND_LABELS,
        "band_display": BAND_DISPLAY,
        "selected_model": selected_model,
        "selected_routing": selected_routing,
    }
    joblib.dump(artifact, model_dir / "two_stage_mixture_2027.joblib")

    selection = {
        "selected_model": selected_model,
        "selection_metric": "four_fold_mean_mae_dollars",
        "selection_value": float(selected_row["fold_mean_mae_dollars"]),
        "classifier_family": selected_family,
        "routing": selected_routing,
        "expert_family": "gradient_boosting",
        "expert_target": "direct_log_salary",
        "salary_bands": [
            {"label": label, "display": display, "lower": float(BAND_EDGES[index]), "upper": None if not np.isfinite(BAND_EDGES[index + 1]) else float(BAND_EDGES[index + 1])}
            for index, (label, display) in enumerate(zip(BAND_LABELS, BAND_DISPLAY))
        ],
        "feature_set": "tree_reduced_main",
        "training_rows": len(sample),
        "prediction_rows": len(predictions_2027),
        "prediction_feature_year": 2026,
        "prediction_target_year": 2027,
        "partial_season_snapshot": True,
        "comparison_with_existing_final_model": {
            "final_model": final_model,
            "mae_change_dollars": float(comparison.iloc[1]["mae_change_vs_final_dollars"]),
            "mae_change_percent": float(comparison.iloc[1]["mae_change_vs_final_percent"]),
        },
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (config_dir / "two_stage_model_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    fold_metrics.to_csv(
        result_dir / "two_stage_candidate_fold_metrics.csv", index=False, encoding="utf-8-sig"
    )
    summary.to_csv(
        result_dir / "two_stage_candidate_summary.csv", index=False, encoding="utf-8-sig"
    )
    classification.to_csv(
        result_dir / "two_stage_classification_metrics.csv", index=False, encoding="utf-8-sig"
    )
    confusion.to_csv(
        result_dir / "two_stage_confusion_matrices.csv", index=False, encoding="utf-8-sig"
    )
    comparison.to_csv(
        result_dir / "two_stage_vs_final_comparison.csv", index=False, encoding="utf-8-sig"
    )
    selected_band_error.to_csv(
        result_dir / "two_stage_error_by_salary_band.csv", index=False, encoding="utf-8-sig"
    )
    band_comparison.to_csv(
        result_dir / "two_stage_vs_final_by_salary_band.csv", index=False, encoding="utf-8-sig"
    )
    year_comparison.to_csv(
        result_dir / "two_stage_vs_final_by_year.csv", index=False, encoding="utf-8-sig"
    )
    prediction_summary.to_csv(
        result_dir / "two_stage_prediction_2027_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    prediction_by_band.to_csv(
        result_dir / "two_stage_prediction_2027_by_band.csv",
        index=False,
        encoding="utf-8-sig",
    )
    oof_predictions.to_csv(
        prediction_dir / "two_stage_out_of_fold_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions_2027.to_csv(
        prediction_dir / "two_stage_salary_prediction_2027.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions_2027.head(50).to_csv(
        prediction_dir / "two_stage_top_50_salary_predictions_2027.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_diagnostic_figure(
        comparison,
        band_comparison,
        classification.loc[classification["classifier_family"].eq(selected_family)],
        selected_oof,
        figure_dir / "13_two_stage_mixture_diagnostics.png",
    )

    print("Two-stage salary mixture evaluation complete")
    print(f"selected_model: {selected_model}")
    print(f"fold_mean_mae: ${selected_row['fold_mean_mae_dollars']:,.0f}")
    print(
        "change_vs_existing_final: "
        f"${comparison.iloc[1]['mae_change_vs_final_dollars']:+,.0f} "
        f"({comparison.iloc[1]['mae_change_vs_final_percent']:+.2f}%)"
    )
    selected_class = classification.loc[
        classification["classifier_family"].eq(selected_family)
    ]
    print(f"mean_exact_band_accuracy: {selected_class['accuracy'].mean():.3f}")
    print(
        "mean_within_one_band_accuracy: "
        f"{selected_class['within_one_band_accuracy'].mean():.3f}"
    )
    print("MAE comparison by actual salary band:")
    for row in band_comparison.itertuples(index=False):
        print(
            f"  {row.salary_band}: final=${row.final_model_mae_dollars:,.0f}, "
            f"two_stage=${row.two_stage_mae_dollars:,.0f}, "
            f"change={row.mae_change_percent:+.1f}%"
        )
    print("top_10_2027_predictions:")
    for row in predictions_2027.head(10).itertuples(index=False):
        print(
            f"  {row.prediction_rank}. {row.Player}: "
            f"{row.predicted_salary_band}, ${row.predicted_salary_2027:,.0f}"
        )


if __name__ == "__main__":
    main()
