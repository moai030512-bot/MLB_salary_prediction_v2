"""Route high-salary-probability players to the two-stage mixture model.

The gate probability comes only from the out-of-fold salary-band classifier.
For each threshold, players with P(next salary >= $5M) at or above the threshold
use the two-stage soft-dollar prediction; all others use the original final
Gradient Boosting prediction.  The threshold is selected by four-fold mean MAE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)


TARGET_RAW = "target_salary_total"
TARGET_LOG = "log1p_target_salary"
FINAL_MODEL = ""
MIXTURE_MODEL = "two_stage_extra_trees__soft_dollars"
HIGH_PROBABILITY_COLUMNS = ["prob_5m_10m", "prob_10m_20m", "prob_20m_plus"]
SALARY_BAND_LABELS = ["Under $1M", "$1M-$5M", "$5M-$10M", "$10M-$20M", "$20M+"]
SALARY_BAND_EDGES = [-np.inf, 1_000_000, 5_000_000, 10_000_000, 20_000_000, np.inf]


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    modeling = project_root / "04_modeling"
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument(
        "--mixture-oof",
        type=Path,
        default=modeling / "predictions" / "two_stage_out_of_fold_predictions.csv",
    )
    parser.add_argument(
        "--final-2027",
        type=Path,
        default=modeling / "predictions" / "mlb_hitters_salary_prediction_2027.csv",
    )
    parser.add_argument(
        "--mixture-2027",
        type=Path,
        default=modeling / "predictions" / "two_stage_salary_prediction_2027.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=modeling)
    return parser.parse_args()


def threshold_grid() -> np.ndarray:
    return np.unique(
        np.concatenate(
            [
                np.array([0.0, 1.0]),
                np.arange(0.10, 0.901, 0.025),
            ]
        )
    )


def metric_values(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.maximum(0.0, np.asarray(predicted, dtype=float))
    return {
        "mae_dollars": mean_absolute_error(actual, predicted),
        "rmse_dollars": mean_squared_error(actual, predicted) ** 0.5,
        "median_absolute_error_dollars": median_absolute_error(actual, predicted),
        "rmse_log1p_salary": mean_squared_error(
            np.log1p(actual), np.log1p(predicted)
        )
        ** 0.5,
        "r2_log1p_salary": r2_score(np.log1p(actual), np.log1p(predicted)),
    }


def load_oof(final_path: Path, mixture_path: Path) -> pd.DataFrame:
    final_all = pd.read_csv(final_path, encoding="utf-8-sig")
    mixture_all = pd.read_csv(mixture_path, encoding="utf-8-sig")
    final = final_all.loc[final_all["model"].eq(FINAL_MODEL)].copy()
    mixture = mixture_all.loc[mixture_all["model"].eq(MIXTURE_MODEL)].copy()
    keys = ["fold", "Season", "target_salary_season", "playerid"]
    if final.duplicated(keys).any() or mixture.duplicated(keys).any():
        raise ValueError("Duplicate OOF keys exist.")
    required_probability = sorted(set(HIGH_PROBABILITY_COLUMNS) - set(mixture.columns))
    if required_probability:
        raise ValueError(
            f"Mixture OOF probabilities are missing: {required_probability}. "
            "Rerun 07_evaluate_two_stage_mixture.py."
        )

    final_keep = keys + [
        "Player",
        "current_contract_stage",
        TARGET_RAW,
        TARGET_LOG,
        "predicted_salary_dollars",
    ]
    final = final[final_keep].rename(
        columns={"predicted_salary_dollars": "final_prediction_dollars"}
    )
    mixture_keep = keys + HIGH_PROBABILITY_COLUMNS + [
        "predicted_salary_dollars",
        "predicted_salary_band",
    ]
    mixture = mixture[mixture_keep].rename(
        columns={"predicted_salary_dollars": "mixture_prediction_dollars"}
    )
    merged = final.merge(mixture, on=keys, how="inner", validate="one_to_one")
    if len(merged) != len(final) or len(merged) != len(mixture):
        raise ValueError("Final and mixture OOF rows do not align.")
    merged["prob_salary_5m_plus"] = merged[HIGH_PROBABILITY_COLUMNS].sum(axis=1)
    if not merged["prob_salary_5m_plus"].between(0, 1).all():
        raise ValueError("Invalid high-salary probabilities.")
    return merged


def evaluate_thresholds(
    oof: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for threshold in threshold_grid():
        use_mixture = oof["prob_salary_5m_plus"].ge(threshold).to_numpy()
        prediction = np.where(
            use_mixture,
            oof["mixture_prediction_dollars"],
            oof["final_prediction_dollars"],
        )
        candidate = oof.assign(
            conditional_prediction_dollars=prediction,
            use_mixture=use_mixture,
        )
        for fold, group in candidate.groupby("fold"):
            metrics = metric_values(
                group[TARGET_RAW], group["conditional_prediction_dollars"]
            )
            fold_rows.append(
                {
                    "threshold": threshold,
                    "fold": int(fold),
                    "validation_target_year": int(
                        group["target_salary_season"].iloc[0]
                    ),
                    "n": len(group),
                    "mixture_count": int(group["use_mixture"].sum()),
                    "mixture_share": group["use_mixture"].mean(),
                    **metrics,
                }
            )
        combined = metric_values(oof[TARGET_RAW], prediction)
        folds = [row for row in fold_rows if np.isclose(row["threshold"], threshold)]
        summary_rows.append(
            {
                "threshold": threshold,
                "fold_count": len(folds),
                "fold_mean_mae_dollars": np.mean(
                    [row["mae_dollars"] for row in folds]
                ),
                "fold_std_mae_dollars": np.std(
                    [row["mae_dollars"] for row in folds], ddof=1
                ),
                "combined_oof_mae_dollars": combined["mae_dollars"],
                "combined_oof_rmse_dollars": combined["rmse_dollars"],
                "combined_oof_median_absolute_error_dollars": combined[
                    "median_absolute_error_dollars"
                ],
                "combined_oof_rmse_log1p_salary": combined["rmse_log1p_salary"],
                "combined_oof_r2_log1p_salary": combined["r2_log1p_salary"],
                "mixture_count": int(use_mixture.sum()),
                "mixture_share": use_mixture.mean(),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["rank_by_fold_mean_mae"] = (
        summary["fold_mean_mae_dollars"].rank(method="min").astype(int)
    )
    return (
        pd.DataFrame(fold_rows),
        summary.sort_values(
            ["rank_by_fold_mean_mae", "threshold"], ascending=[True, False]
        ).reset_index(drop=True),
    )


def selected_predictions(oof: pd.DataFrame, threshold: float) -> pd.DataFrame:
    result = oof.copy()
    result["use_mixture"] = result["prob_salary_5m_plus"].ge(threshold)
    result["selected_component"] = np.where(
        result["use_mixture"], "two_stage_mixture", "original_final_model"
    )
    result["conditional_prediction_dollars"] = np.where(
        result["use_mixture"],
        result["mixture_prediction_dollars"],
        result["final_prediction_dollars"],
    )
    result["conditional_predicted_log1p_salary"] = np.log1p(
        result["conditional_prediction_dollars"]
    )
    result["absolute_error_dollars"] = np.abs(
        result[TARGET_RAW] - result["conditional_prediction_dollars"]
    )
    result["salary_band"] = pd.cut(
        result[TARGET_RAW],
        bins=SALARY_BAND_EDGES,
        labels=SALARY_BAND_LABELS,
        right=False,
    )
    return result


def component_comparison(oof: pd.DataFrame, conditional: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    predictions = {
        "original_final_model": oof["final_prediction_dollars"].to_numpy(),
        "two_stage_mixture": oof["mixture_prediction_dollars"].to_numpy(),
        "conditional_ensemble": conditional[
            "conditional_prediction_dollars"
        ].to_numpy(),
    }
    for model, prediction in predictions.items():
        combined = metric_values(oof[TARGET_RAW], prediction)
        fold_mae = []
        for fold in sorted(oof["fold"].unique()):
            mask = oof["fold"].eq(fold)
            fold_mae.append(
                mean_absolute_error(oof.loc[mask, TARGET_RAW], prediction[mask])
            )
        rows.append(
            {
                "model": model,
                "fold_mean_mae_dollars": np.mean(fold_mae),
                "combined_oof_mae_dollars": combined["mae_dollars"],
                "combined_oof_rmse_dollars": combined["rmse_dollars"],
                "combined_oof_median_absolute_error_dollars": combined[
                    "median_absolute_error_dollars"
                ],
                "combined_oof_r2_log1p_salary": combined["r2_log1p_salary"],
            }
        )
    comparison = pd.DataFrame(rows)
    final_mae = float(
        comparison.loc[
            comparison["model"].eq("original_final_model"),
            "fold_mean_mae_dollars",
        ].iloc[0]
    )
    comparison["mae_change_vs_final_dollars"] = (
        comparison["fold_mean_mae_dollars"] - final_mae
    )
    comparison["mae_change_vs_final_percent"] = (
        comparison["mae_change_vs_final_dollars"] / final_mae * 100
    )
    return comparison


def group_comparison(
    oof: pd.DataFrame,
    conditional: pd.DataFrame,
    group_column: str,
    order: list[object],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for value in order:
        mask = conditional[group_column].eq(value)
        if not mask.any():
            continue
        actual = conditional.loc[mask, TARGET_RAW]
        final_prediction = conditional.loc[mask, "final_prediction_dollars"]
        mixture_prediction = conditional.loc[mask, "mixture_prediction_dollars"]
        conditional_prediction = conditional.loc[
            mask, "conditional_prediction_dollars"
        ]
        final_mae = mean_absolute_error(actual, final_prediction)
        mixture_mae = mean_absolute_error(actual, mixture_prediction)
        ensemble_mae = mean_absolute_error(actual, conditional_prediction)
        rows.append(
            {
                group_column: value,
                "n": int(mask.sum()),
                "mixture_routed_n": int(conditional.loc[mask, "use_mixture"].sum()),
                "mixture_routed_share": conditional.loc[mask, "use_mixture"].mean(),
                "final_model_mae_dollars": final_mae,
                "two_stage_mae_dollars": mixture_mae,
                "conditional_ensemble_mae_dollars": ensemble_mae,
                "ensemble_change_vs_final_dollars": ensemble_mae - final_mae,
                "ensemble_change_vs_final_percent": (
                    (ensemble_mae - final_mae) / final_mae * 100
                ),
            }
        )
    return pd.DataFrame(rows)


def build_2027_predictions(
    final_path: Path,
    mixture_path: Path,
    threshold: float,
) -> pd.DataFrame:
    final = pd.read_csv(final_path, encoding="utf-8-sig")
    mixture = pd.read_csv(mixture_path, encoding="utf-8-sig")
    required_probability = sorted(set(HIGH_PROBABILITY_COLUMNS) - set(mixture.columns))
    if required_probability:
        raise ValueError(f"2027 mixture probabilities are missing: {required_probability}")
    final_keep = [
        "playerid",
        "predicted_salary_2027",
        "empirical_80pct_lower",
        "empirical_80pct_upper",
    ]
    final = final[final_keep].rename(
        columns={
            "predicted_salary_2027": "final_prediction_2027",
            "empirical_80pct_lower": "final_empirical_80pct_lower",
            "empirical_80pct_upper": "final_empirical_80pct_upper",
        }
    )
    mixture = mixture.copy()
    mixture["prob_salary_5m_plus"] = mixture[HIGH_PROBABILITY_COLUMNS].sum(axis=1)
    merged = mixture.merge(final, on="playerid", how="inner", validate="one_to_one")
    if len(merged) != len(mixture) or len(merged) != 368:
        raise ValueError("2027 component predictions do not align.")
    merged = merged.rename(
        columns={"predicted_salary_2027": "mixture_prediction_2027"}
    )
    merged["use_mixture"] = merged["prob_salary_5m_plus"].ge(threshold)
    merged["selected_component"] = np.where(
        merged["use_mixture"], "two_stage_mixture", "original_final_model"
    )
    merged["predicted_salary_2027"] = np.where(
        merged["use_mixture"],
        merged["mixture_prediction_2027"],
        merged["final_prediction_2027"],
    )
    merged["predicted_change_dollars"] = (
        merged["predicted_salary_2027"] - merged["current_salary_2026"]
    )
    merged["predicted_change_percent"] = np.where(
        merged["current_salary_2026"] > 0,
        merged["predicted_change_dollars"] / merged["current_salary_2026"] * 100,
        np.nan,
    )
    merged["prediction_rank"] = (
        merged["predicted_salary_2027"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    merged["prediction_snapshot_note"] = (
        "conditional ensemble using 2026 partial-season features"
    )
    return merged.sort_values(
        ["predicted_salary_2027", "Player"], ascending=[False, True]
    ).reset_index(drop=True)


def prediction_summaries(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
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
                "mixture_routed_count": predictions["use_mixture"].sum(),
                "final_model_routed_count": (~predictions["use_mixture"]).sum(),
                "predicted_increase_count": predictions[
                    "predicted_change_dollars"
                ].gt(0).sum(),
                "predicted_decrease_count": predictions[
                    "predicted_change_dollars"
                ].lt(0).sum(),
            }
        ]
    )
    by_component = (
        predictions.groupby("selected_component")["predicted_salary_2027"]
        .agg(n="count", mean="mean", median="median", minimum="min", maximum="max")
        .reset_index()
    )
    return overall, by_component


def save_figure(
    threshold_summary: pd.DataFrame,
    selected_threshold: float,
    comparison: pd.DataFrame,
    by_band: pd.DataFrame,
    by_year: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    ordered = threshold_summary.sort_values("threshold")
    axes[0, 0].plot(
        ordered["threshold"],
        ordered["fold_mean_mae_dollars"] / 1_000_000,
        marker="o",
        markersize=3,
    )
    axes[0, 0].axvline(
        selected_threshold,
        color="#E45756",
        linestyle="--",
        label=f"Selected {selected_threshold:.3f}",
    )
    axes[0, 0].set_xlabel("P(next salary >= $5M) threshold")
    axes[0, 0].set_ylabel("Four-fold mean MAE ($ millions)")
    axes[0, 0].set_title("Conditional-routing threshold search")
    axes[0, 0].legend()

    axes[0, 1].bar(
        comparison["model"],
        comparison["fold_mean_mae_dollars"] / 1_000_000,
        color=["#4C78A8", "#F58518", "#54A24B"],
    )
    axes[0, 1].set_ylabel("Four-fold mean MAE ($ millions)")
    axes[0, 1].set_title("Overall model comparison")
    axes[0, 1].tick_params(axis="x", rotation=15)
    for index, value in enumerate(comparison["fold_mean_mae_dollars"]):
        axes[0, 1].text(
            index,
            value / 1_000_000,
            f"${value / 1_000_000:.3f}M",
            ha="center",
            va="bottom",
        )

    x = np.arange(len(by_band))
    width = 0.38
    axes[1, 0].bar(
        x - width / 2,
        by_band["final_model_mae_dollars"] / 1_000_000,
        width,
        label="Original final",
    )
    axes[1, 0].bar(
        x + width / 2,
        by_band["conditional_ensemble_mae_dollars"] / 1_000_000,
        width,
        label="Conditional ensemble",
    )
    axes[1, 0].set_xticks(x, by_band["salary_band"], rotation=20)
    axes[1, 0].set_ylabel("MAE ($ millions)")
    axes[1, 0].set_title("MAE by actual salary band")
    axes[1, 0].legend()

    x_year = np.arange(len(by_year))
    axes[1, 1].bar(
        x_year - width / 2,
        by_year["final_model_mae_dollars"] / 1_000_000,
        width,
        label="Original final",
    )
    axes[1, 1].bar(
        x_year + width / 2,
        by_year["conditional_ensemble_mae_dollars"] / 1_000_000,
        width,
        label="Conditional ensemble",
    )
    axes[1, 1].set_xticks(
        x_year, by_year["target_salary_season"].astype(int)
    )
    axes[1, 1].set_ylabel("MAE ($ millions)")
    axes[1, 1].set_title("MAE by validation year")
    axes[1, 1].legend()

    fig.suptitle("Probability-routed conditional salary ensemble", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    global FINAL_MODEL
    args = parse_args()
    output_dir = args.output_dir.resolve()
    result_dir = output_dir / "results"
    prediction_dir = output_dir / "predictions"
    config_dir = output_dir / "config"
    figure_dir = output_dir / "figures"
    for directory in [result_dir, prediction_dir, config_dir, figure_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    final_selection = json.loads(
        args.final_selection.resolve().read_text(encoding="utf-8")
    )
    FINAL_MODEL = str(final_selection["selected_model"])
    oof = load_oof(args.final_oof.resolve(), args.mixture_oof.resolve())
    fold_metrics, threshold_summary = evaluate_thresholds(oof)
    selected = threshold_summary.iloc[0]
    selected_threshold = float(selected["threshold"])
    conditional = selected_predictions(oof, selected_threshold)
    comparison = component_comparison(oof, conditional)
    by_band = group_comparison(
        oof, conditional, "salary_band", SALARY_BAND_LABELS
    )
    by_year = group_comparison(
        oof,
        conditional,
        "target_salary_season",
        sorted(conditional["target_salary_season"].unique()),
    )

    predictions_2027 = build_2027_predictions(
        args.final_2027.resolve(),
        args.mixture_2027.resolve(),
        selected_threshold,
    )
    overall_2027, by_component_2027 = prediction_summaries(predictions_2027)

    final_row = comparison.loc[
        comparison["model"].eq("original_final_model")
    ].iloc[0]
    selected_row = comparison.loc[
        comparison["model"].eq("conditional_ensemble")
    ].iloc[0]
    selection = {
        "selected_model": "conditional_probability_routing_ensemble",
        "routing_probability": "P(next_salary >= 5M)",
        "selected_threshold": selected_threshold,
        "low_probability_model": FINAL_MODEL,
        "high_probability_model": MIXTURE_MODEL,
        "selection_metric": "four_fold_mean_mae_dollars",
        "selection_value": float(selected_row["fold_mean_mae_dollars"]),
        "improvement_vs_original_final_dollars": float(
            final_row["fold_mean_mae_dollars"]
            - selected_row["fold_mean_mae_dollars"]
        ),
        "improvement_vs_original_final_percent": float(
            (
                final_row["fold_mean_mae_dollars"]
                - selected_row["fold_mean_mae_dollars"]
            )
            / final_row["fold_mean_mae_dollars"]
            * 100
        ),
        "oof_rows": len(conditional),
        "oof_mixture_routed_count": int(conditional["use_mixture"].sum()),
        "oof_mixture_routed_share": float(conditional["use_mixture"].mean()),
        "prediction_rows": len(predictions_2027),
        "prediction_feature_year": 2026,
        "prediction_target_year": 2027,
        "partial_season_snapshot": True,
    }
    (config_dir / "conditional_ensemble_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    fold_metrics.to_csv(
        result_dir / "conditional_ensemble_threshold_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    threshold_summary.to_csv(
        result_dir / "conditional_ensemble_threshold_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparison.to_csv(
        result_dir / "conditional_ensemble_model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    by_band.to_csv(
        result_dir / "conditional_ensemble_by_salary_band.csv",
        index=False,
        encoding="utf-8-sig",
    )
    by_year.to_csv(
        result_dir / "conditional_ensemble_by_year.csv",
        index=False,
        encoding="utf-8-sig",
    )
    overall_2027.to_csv(
        result_dir / "conditional_ensemble_prediction_2027_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    by_component_2027.to_csv(
        result_dir / "conditional_ensemble_prediction_2027_by_component.csv",
        index=False,
        encoding="utf-8-sig",
    )
    conditional.to_csv(
        prediction_dir / "conditional_ensemble_out_of_fold_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions_2027.to_csv(
        prediction_dir / "conditional_ensemble_salary_prediction_2027.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions_2027.head(50).to_csv(
        prediction_dir / "conditional_ensemble_top_50_salary_predictions_2027.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_figure(
        threshold_summary,
        selected_threshold,
        comparison,
        by_band,
        by_year,
        figure_dir / "14_conditional_ensemble_diagnostics.png",
    )

    print("Conditional salary ensemble evaluation complete")
    print(f"selected_threshold: {selected_threshold:.3f}")
    print(f"fold_mean_mae: ${selected_row['fold_mean_mae_dollars']:,.0f}")
    print(
        "improvement_vs_original_final: "
        f"${selection['improvement_vs_original_final_dollars']:,.0f} "
        f"({selection['improvement_vs_original_final_percent']:.2f}%)"
    )
    print(
        f"oof_mixture_routed: {selection['oof_mixture_routed_count']}/"
        f"{selection['oof_rows']} ({selection['oof_mixture_routed_share']:.1%})"
    )
    print("MAE by actual salary band:")
    for row in by_band.itertuples(index=False):
        print(
            f"  {row.salary_band}: final=${row.final_model_mae_dollars:,.0f}, "
            f"ensemble=${row.conditional_ensemble_mae_dollars:,.0f}, "
            f"change={row.ensemble_change_vs_final_percent:+.1f}%, "
            f"mixture_routed={row.mixture_routed_share:.1%}"
        )
    print("MAE by validation year:")
    for row in by_year.itertuples(index=False):
        print(
            f"  {int(row.target_salary_season)}: "
            f"final=${row.final_model_mae_dollars:,.0f}, "
            f"ensemble=${row.conditional_ensemble_mae_dollars:,.0f}, "
            f"change={row.ensemble_change_vs_final_percent:+.1f}%"
        )
    summary = overall_2027.iloc[0]
    print(
        f"2027 routing: mixture={int(summary['mixture_routed_count'])}, "
        f"final={int(summary['final_model_routed_count'])}"
    )
    print("top_10_2027_predictions:")
    for row in predictions_2027.head(10).itertuples(index=False):
        print(
            f"  {row.prediction_rank}. {row.Player}: "
            f"${row.predicted_salary_2027:,.0f} ({row.selected_component})"
        )


if __name__ == "__main__":
    main()
