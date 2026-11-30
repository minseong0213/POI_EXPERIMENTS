# 정상 지역분류 예측을 검증하고 모델 선택·피처 제거의 표와 PNG 및 신뢰구간을 만든다.
"""Validate predictions, freeze backbone, and summarize clean validation results."""
import argparse
from itertools import combinations, product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import precision_recall_curve, roc_curve

from benchmark import TABPFN_MODELS, binary_metrics, validation_threshold
from common import (ABLATIONS, BASE, METRICS, REGIONS, digest, load_inputs,
                    provenance, read_config, save_figure, write_config_snapshot, write_json)

COUNTS = ["tn", "fp", "fn", "tp"]
GROUPS = ["model", "variant", "seed", "region"]
SELECTION_RULE = ["mean_f1_within_0.005_of_max", "mean_inference_seconds_asc", "mean_f1_desc",
                  "mean_average_precision_desc", "mean_roc_auc_desc", "model_asc"]


def expected_jobs(config, mode, chosen=None):
    if mode == "baseline":
        return list(product(list(config["models"]) + TABPFN_MODELS, ["full"], config["seeds"]))
    return list(product([chosen], list(ABLATIONS), config["seeds"]))


def job_dir(root, model, variant, seed):
    return Path(root) / "jobs" / model / variant / str(seed)


def check_job(root, job, config, train, validation, identity):
    model, variant, seed = job
    directory = job_dir(root, *job)
    metadata_file = directory / "metadata.json"
    info = read_config(metadata_file)
    if info["identity"] != identity or info["features"] != ABLATIONS[variant]:
        raise ValueError(f"Unapproved fit identity {job}")
    known_files = {"identity.json", "metrics.csv", "predictions.parquet"}
    if model in TABPFN_MODELS:
        known_files.add("categorical_maps.json")
        parameters = info["model_metadata"]
        expected_checkpoint = config["tabpfn"]["checkpoints"][model]
        observed_checkpoint = parameters["checkpoint"]
        if (parameters["tabpfn"] != config["tabpfn"]["api_version"]
                or parameters["device"] != config["tabpfn"]["device"]
                or parameters["n_estimators"] != config["tabpfn"]["n_estimators"]
                or parameters["balance_probabilities"] != config["tabpfn"]["balance_probabilities"]
                or any(observed_checkpoint[field] != expected_checkpoint[field]
                       for field in ["repository", "revision", "sha256"])):
            raise ValueError(f"TabPFN runtime or official checkpoint differs {job}")
    if set(info["artifacts_sha256"]) != known_files:
        raise ValueError(f"Incomplete job file inventory {job}")
    for filename, sha in info["artifacts_sha256"].items():
        if digest(directory / filename) != sha:
            raise ValueError(f"Fit artifact hash differs {directory / filename}")
    metrics = pd.read_csv(directory / "metrics.csv")
    predictions = pd.read_parquet(directory / "predictions.parquet")
    if (len(metrics) != len(REGIONS) or len(predictions) != len(REGIONS) * len(validation)
            or info["region_count"] != len(REGIONS) or info["metric_rows"] != len(metrics)
            or info["prediction_rows"] != len(predictions)):
        raise ValueError(f"Fit cardinality differs {job}")
    for name, expected in {"model": model, "variant": variant, "seed": seed,
                           "condition": "clean", "split": "validation"}.items():
        if not metrics[name].eq(expected).all() or not predictions[name].eq(expected).all():
            raise ValueError(f"Unexpected fit {name} {job}")
    if sorted(metrics.region.tolist()) != REGIONS or sorted(predictions.target_region.unique()) != REGIONS:
        raise ValueError(f"Unexpected region coverage {job}")
    for region, part in predictions.groupby("target_region", sort=True):
        truth = validation.region.eq(region).to_numpy(dtype=np.int64)
        values = part.y_score.to_numpy()
        reported = metrics.set_index("region").loc[region]
        if variant == "full":
            threshold = validation_threshold(truth, values, config["validation_thresholds"])
        else:
            full = pd.read_csv(job_dir(root, model, "full", seed) / "metrics.csv")
            threshold = full.set_index("region").loc[region, "threshold"]
        predicted = (values >= threshold).astype(int)
        npos = int(train.region.eq(region).sum())
        counts = np.array([len(train) - npos, npos])
        if (part.POI_ID.tolist() != validation.POI_ID.tolist()
                or not np.array_equal(truth, part.y_true)
                or not np.array_equal(predicted, part.y_pred)
                or not np.isfinite(values).all()
                or np.any((values < 0) | (values > 1))
                or not part.threshold.eq(threshold).all() or reported.threshold != threshold
                or not np.array_equal(reported[["train_negative", "train_positive"]], counts)
                or not np.allclose(reported[["train_negative_inverse_frequency",
                                             "train_positive_inverse_frequency"]].astype(float),
                                   len(train) / (2 * counts))):
            raise ValueError(f"Prediction alignment, truth or probability differs {job} {region}")
        calculated = binary_metrics(truth, values, threshold)
        if not np.allclose(reported[list(calculated)].to_numpy(dtype=float), list(calculated.values()), rtol=1e-12, atol=1e-12):
            raise ValueError(f"Metrics do not reproduce from predictions {job} {region}")
    return metrics, predictions, digest(metadata_file)


def collect(root, config, train, validation, mode, chosen=None):
    identity = read_config(Path(root) / "identity.json")
    jobs = expected_jobs(config, mode, chosen)
    metric_frames, pred_frames, checked, missing = [], [], {}, []
    for job in jobs:
        directory = job_dir(root, *job)
        if not directory.exists():
            missing.append("/".join(map(str, job)))
            continue
        metrics, predictions, fingerprint = check_job(root, job, config, train, validation, identity)
        metric_frames.append(metrics)
        pred_frames.append(predictions)
        checked["/".join(map(str, job))] = fingerprint
    if not metric_frames:
        raise ValueError("No completed clean validation fits were found")
    return pd.concat(metric_frames, ignore_index=True), pd.concat(pred_frames, ignore_index=True), checked, missing


def ranking_table(metrics, config):
    ranking = metrics.groupby("model", as_index=False)[METRICS + ["predict_seconds"]].mean()
    ranking["below_max_macro_f1"] = ranking.f1.max() - ranking.f1
    ranking["within_tolerance"] = ranking.below_max_macro_f1 <= config["backbone_tolerance_f1"] + 1e-12
    candidates = ranking.loc[ranking.within_tolerance].sort_values(
        ["predict_seconds", "f1", "average_precision", "roc_auc", "model"],
        ascending=[True, False, False, False, True])
    others = ranking.loc[~ranking.within_tolerance].sort_values(
        ["f1", "average_precision", "roc_auc", "model"], ascending=[False, False, False, True])
    return pd.concat([candidates, others], ignore_index=True)


def selection_value(root, config, metrics, checked):
    ranking = ranking_table(metrics, config)
    selected = ranking.model.iloc[0]
    parameters = config["models"].get(selected)
    if parameters is None:
        parameters = {key: config["tabpfn"][key] for key in ["api_version", "n_estimators", "device", "balance_probabilities"]}
        parameters["checkpoint"] = config["tabpfn"]["checkpoints"][selected]
    selected_rows = metrics.loc[metrics.model.eq(selected)]
    thresholds = {str(seed): part.set_index("region").threshold.to_dict() for seed, part in selected_rows.groupby("seed")}
    return {"scope": "all_8_models", "selected_model": selected,
            "expected_metric_rows": len(expected_jobs(config, "baseline")) * len(REGIONS),
            "identity_sha256": digest(Path(root) / "identity.json"), "verified_job_sha256": checked,
            "selection_metric": "mean clean validation OvR F1 across 17 regions and 3 seeds",
            "tie_break_order": SELECTION_RULE, "selected_full_feature_list": ABLATIONS["full"],
            "ablation_feature_lists": ABLATIONS, "seeds": config["seeds"],
            "threshold_grid": config["validation_thresholds"], "thresholds": thresholds,
            "within_best_f1_tolerance": config["backbone_tolerance_f1"], "hyperparameters": parameters,
            "ranking": ranking.to_dict(orient="records"), "test_features_used_for_selection": False}


def verify_selection(selection, root, config, train, validation):
    metrics, _, checked, missing = collect(root, config, train, validation, "baseline")
    if missing or len(metrics) != 408 or selection != selection_value(root, config, metrics, checked):
        raise ValueError("Ablation requires a reproducible selection from all eight models and 408 metrics")


def bootstrap(metrics, predictions, validation, config, mode):
    # Resample entire POI rows, using each draw across all regions, seeds and variants.
    columns = list(product(REGIONS, config["seeds"]))
    n = len(validation)
    truth = np.column_stack([validation.region.eq(region) for region, _ in columns]).astype(float)
    replicates = config["bootstrap_replicates"]
    rng = np.random.default_rng(config["bootstrap_seed"])
    results = {}
    combinations_ready = []
    for (model, variant), part in predictions.groupby(["model", "variant"], sort=True):
        pivot = part.pivot(index="POI_ID", columns=["target_region", "seed"], values="y_pred")
        hits = pivot.reindex(index=validation.POI_ID, columns=pd.MultiIndex.from_tuples(columns))
        # Reports can include interrupted baseline runs. The bootstrap needs all three seeds.
        if hits.isna().any().any():
            continue
        predicted = hits.to_numpy(dtype=float)
        combinations_ready.append(((model, variant), truth * predicted, truth + predicted))
    for key, _, _ in combinations_ready:
        results[key] = np.empty(replicates, dtype=float)
    for start in range(0, replicates, 64):
        stop = min(start + 64, replicates)
        weights = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(start, stop)]).astype(float)
        for key, numerator, denominator in combinations_ready:
            total = weights @ denominator
            fraction = np.divide(2 * (weights @ numerator), total, out=np.zeros_like(total), where=total != 0)
            results[key][start:stop] = fraction.mean(axis=1)
    rows = []
    replicates_frame = pd.DataFrame({"replicate": np.arange(replicates)})
    point = metrics.groupby(["model", "variant"]).f1.mean()
    for (model, variant), values in results.items():
        low, high = np.quantile(values, [.025, .975])
        row = {"model": model, "variant": variant, "macro_f1": point.loc[model, variant],
               "ci_low": low, "ci_high": high, "replicates": replicates}
        replicates_frame[f"{model}__{variant}"] = values
        if mode == "ablation":
            difference = values - results[model, "full"]
            delta_low, delta_high = np.quantile(difference, [.025, .975])
            row.update({"delta_macro_f1": point.loc[model, variant] - point.loc[model, "full"],
                        "delta_ci_low": delta_low, "delta_ci_high": delta_high})
        rows.append(row)
    return pd.DataFrame(rows), replicates_frame


def curve_table(predictions):
    rows = []
    for (model, variant, seed, region), group in predictions.groupby(
            ["model", "variant", "seed", "target_region"], sort=True):
        precision, recall, pr_threshold = precision_recall_curve(group.y_true, group.y_score)
        fpr, tpr, roc_threshold = roc_curve(group.y_true, group.y_score, drop_intermediate=False)
        for kind, x, y, threshold in [
                ("PR", recall, precision, np.append(pr_threshold, np.nan)),
                ("ROC", fpr, tpr, roc_threshold)]:
            rows.append(pd.DataFrame({"model": model, "variant": variant, "seed": seed, "region": region,
                        "curve": kind, "point": np.arange(len(x)), "x": x, "y": y, "threshold": threshold}))
    return pd.concat(rows, ignore_index=True)


def metric_figures(aggregated, curves, output):
    for (model, variant), part in aggregated.groupby(["model", "variant"], sort=True):
        subset = curves.loc[curves.model.eq(model) & curves.variant.eq(variant)]
        for kind in ["PR", "ROC", "confusion"]:
            fig, axes = plt.subplots(5, 4, figsize=(12, 13), layout="constrained")
            fig.suptitle(f"{model} · {variant} · clean validation", fontsize=15)
            fig.supxlabel({"PR": "Recall", "ROC": "False positive rate", "confusion": "Predicted label"}[kind])
            fig.supylabel({"PR": "Precision", "ROC": "True positive rate", "confusion": "Actual label"}[kind])
            for region, ax in zip(REGIONS, axes.flat):
                ax.set_title(region, fontsize=10)
                if kind == "confusion":
                    values = part.loc[part.region.eq(region)].iloc[0]
                    matrix = values[["tn", "fp", "fn", "tp"]].to_numpy(dtype=float).reshape(2, 2)
                    normalized = matrix / matrix.sum(axis=1, keepdims=True)
                    ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
                    ax.set_xticks([0, 1])
                    ax.set_yticks([0, 1])
                    for y, x in product(range(2), repeat=2):
                        ax.text(x, y, f"{matrix[y,x]:,.0f}\n{normalized[y,x]:.1%}", ha="center", va="center",
                                color="white" if normalized[y, x] > .55 else "black", fontsize=8)
                else:
                    region_curves = subset.loc[subset.region.eq(region) & subset.curve.eq(kind)]
                    for seed, group in region_curves.groupby("seed", sort=True):
                        ax.plot(group.x, group.y, label=str(seed), alpha=.8, linewidth=1.2)
                    ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xticks=[0, .5, 1], yticks=[0, .5, 1])
            for ax in list(axes.flat)[len(REGIONS):]:
                ax.set_axis_off()
            if kind != "confusion":
                handles, labels = axes.flat[0].get_legend_handles_labels()
                list(axes.flat)[len(REGIONS)].legend(handles, labels, title="Seed", loc="center")
            save_figure(fig, output, f"{model}_{variant}_{kind.lower()}")


def model_comparison_figures(metrics, curves, tables, figures, n):
    matrix = metrics.pivot_table(index="region", columns="model", values="f1").reindex(index=REGIONS)
    matrix.to_csv(tables / "regional_model_f1_heatmap.csv")
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    values = ax.imshow(matrix, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_title(f"Regional F1 · clean validation n={n:,} · seed means")
    for y, x in product(range(len(matrix.index)), range(len(matrix.columns))):
        value = matrix.iloc[y, x]
        ax.text(x, y, f"{value:.3f}", ha="center", va="center", color="white" if value < .6 else "black")
    fig.colorbar(values, ax=ax, label="F1")
    save_figure(fig, figures, "regional_model_f1")
    grid = np.linspace(0, 1, 201)
    rows = []
    for (model, kind), points in curves.groupby(["model", "curve"]):
        components = []
        for _, part in points.groupby(["seed", "region"]):
            unique = part.groupby("x", as_index=False).y.max()
            components.append(np.interp(grid, unique.x, unique.y))
        rows.append(pd.DataFrame({"model": model, "curve": kind, "x": grid,
                                  "macro_y": np.mean(components, axis=0), "curves_averaged": len(components)}))
    points = pd.concat(rows, ignore_index=True)
    points.to_csv(tables / "macro_pr_roc_points.csv", index=False)
    for kind in ["PR", "ROC"]:
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        for model, series in points.loc[points.curve.eq(kind)].groupby("model"):
            ax.plot(series.x, series.macro_y, label=model)
        ax.set(xlabel="Recall" if kind == "PR" else "False positive rate",
               ylabel="Mean precision" if kind == "PR" else "Mean true positive rate",
               title=f"Macro {kind} · clean validation n={n:,} · region and seed means")
        ax.legend(loc="lower left" if kind == "PR" else "lower right")
        save_figure(fig, figures, "summary_" + kind.lower())


def baseline_bootstrap_differences(intervals, draws, output):
    rows = []
    if len(intervals):
        for a, b in combinations(intervals.itertuples(index=False), 2):
            difference = draws[f"{a.model}__full"] - draws[f"{b.model}__full"]
            low, high = np.quantile(difference, [.025, .975])
            rows.append({"model_a": a.model, "model_b": b.model, "delta_macro_f1": a.macro_f1 - b.macro_f1,
                         "ci_low": low, "ci_high": high, "replicates": a.replicates})
    pd.DataFrame(rows, columns=["model_a", "model_b", "delta_macro_f1", "ci_low", "ci_high", "replicates"]).to_csv(
        output / "paired_bootstrap_model_differences.csv", index=False)


def ablation_ci_figure(ci, figures):
    data = ci.set_index("variant").reindex(ABLATIONS)
    y = np.arange(len(data))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True, layout="constrained")
    fig.suptitle(f"Feature ablation · {data.model.iloc[0]} · paired 95% bootstrap intervals")
    for ax, value, low, high, label in [
            (axes[0], "macro_f1", "ci_low", "ci_high", "Validation Macro F1"),
            (axes[1], "delta_macro_f1", "delta_ci_low", "delta_ci_high", "Delta versus all five features")]:
        ax.barh(y, data[value], color="#769c8c")
        ax.hlines(y, data[low], data[high], color="#1e2128", linewidth=2)
        ax.axvline(0, color="#5d636a", linewidth=.8)
        ax.set_xlabel(label)
        ax.set_yticks(y, data.index)
    axes[0].invert_yaxis()
    save_figure(fig, figures, "ablation_macro_f1_intervals")


def ablation_figures(metrics, macro_seed, output, tables):
    matrix = metrics.pivot_table(index="region", columns="variant", values="f1").reindex(
        index=REGIONS, columns=list(ABLATIONS))
    matrix.to_csv(tables / "regional_f1_heatmap.csv")
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    values = ax.imshow(matrix.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=33, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    for y, x in product(range(len(matrix.index)), range(len(matrix.columns))):
        value = matrix.iloc[y, x]
        ax.text(x, y, f"{value:.2f}", ha="center", va="center", color="white" if value < .6 else "black", fontsize=8)
    fig.colorbar(values, ax=ax, label="Validation F1 averaged across seeds")
    save_figure(fig, output, "ablation_regional_f1")
    per_seed = macro_seed.pivot(index="variant", columns="seed", values="f1").reindex(list(ABLATIONS))
    rows = []
    for first, second in combinations(per_seed.columns, 2):
        a, b = per_seed[first], per_seed[second]
        value = spearmanr(a, b).statistic if a.nunique() > 1 and b.nunique() > 1 else np.nan
        rows.append({"seed_a": first, "seed_b": second, "spearman": value,
                     "conditions": len(per_seed), "status": "OK" if np.isfinite(value) else "UNDEFINED_CONSTANT"})
    pd.DataFrame(rows).to_csv(tables / "ablation_rank_spearman.csv", index=False)


def run(config_path, contract_path, root, output, mode, selection_path=None):
    config = read_config(config_path)
    train, validation, input_hashes = load_inputs(contract_path)
    root, output = Path(root), Path(output)
    identity = read_config(root / "identity.json")
    if (identity["input_sha256"] != input_hashes or identity["config_sha256"] != digest(config_path)
            or identity["data_contract_sha256"] != digest(contract_path)):
        raise ValueError("Job and summary input identities differ")
    selected = None
    if mode == "ablation":
        selection = read_config(selection_path)
        verify_selection(selection, root, config, train, validation)
        selected = selection["selected_model"]
    metrics, predictions, checked, missing = collect(root, config, train, validation, mode, selected)
    output.mkdir(parents=True, exist_ok=False)
    tables, figures = output / "tables", output / "figures"
    tables.mkdir()
    figures.mkdir()
    metrics.to_csv(tables / "regional_seed_metrics.csv", index=False)
    predictions.to_parquet(tables / "all_predictions.parquet", index=False)
    macro = metrics.groupby(["model", "variant", "seed"], as_index=False)[METRICS].mean()
    macro.to_csv(tables / "macro_by_seed.csv", index=False)
    summary = macro.groupby(["model", "variant"])[METRICS].agg(["mean", "std"])
    summary.to_csv(tables / "macro_seed_mean_sd.csv")
    regional = metrics.groupby(["model", "variant", "region"])[METRICS].agg(["mean", "std"])
    regional.to_csv(tables / "regional_seed_mean_sd.csv")
    telemetry = metrics.groupby(["model", "variant"]).agg(
        mean_fit_seconds=("fit_seconds", "mean"), mean_predict_seconds=("predict_seconds", "mean"),
        max_process_rss_kib=("process_peak_rss_kib", "max"), max_gpu_allocated_bytes=("gpu_peak_allocated_bytes", "max"))
    telemetry.to_csv(tables / "model_runtime_summary.csv")
    cm = metrics[GROUPS + COUNTS].copy()
    for first, second in [("tn", "fp"), ("fn", "tp")]:
        for name in [first, second]:
            cm[name + "_row_normalized"] = cm[name] / (cm[first] + cm[second])
    cm.to_csv(tables / "confusion_by_seed.csv", index=False)
    cm_aggregated = cm.groupby(["model", "variant", "region"], as_index=False)[COUNTS].sum()
    curves = curve_table(predictions)
    curves.to_parquet(tables / "pr_roc_points.parquet", index=False)
    metric_figures(cm_aggregated, curves, figures)
    ci, replicates = bootstrap(metrics, predictions, validation, config, mode)
    ci.to_csv(tables / "paired_bootstrap_macro_f1.csv", index=False)
    replicates.to_parquet(tables / "paired_bootstrap_replicates.parquet", index=False)
    if mode == "baseline":
        model_comparison_figures(metrics, curves, tables, figures, len(validation))
        baseline_bootstrap_differences(ci, replicates, tables)
        ranking = ranking_table(metrics, config)
        ranking.to_csv(tables / "model_validation_ranking.csv", index=False)
        if not missing and len(metrics) == 408:
            value = selection_value(root, config, metrics, checked)
            write_json(output / "selection.json", value)
            selected = value["selected_model"]
        status = f"Validation에서 {selected}를 고정했다." if selected else "8모델 결과가 모일 때까지 backbone 선정은 NOT_RUN이다."
        missing_text = "\n".join(f"- {job}" for job in missing)
        (output / "model_selection.md").write_text("# 정상 validation backbone 선정\n\n" + status
            + "\n\nMacro F1 최대값에서 0.5%p 이내인 모델은 지역·seed별 평균 예측 시간이 짧은 순으로 선택한다. "
              "시간도 같으면 F1, AP, ROC-AUC 내림차순과 모델명 사전순을 사용한다. "
              "실행 장치와 스레드 구성이 예측 시간에 영향을 준다. "
              "Threshold와 모델 선정을 같은 validation에서 수행해 결과가 낙관적일 수 있다.\n\n"
            + (f"미실행 묶음\n\n{missing_text}\n" if missing else "미실행 모델 묶음 0개.\n"))
    elif not missing:
        ablation_figures(metrics, macro, figures, tables)
        ablation_ci_figure(ci, figures)
    metrics_summary = {"status": "PARTIAL" if missing else "PENDING_FRESH_INDEPENDENT_REVIEW",
                       "mode": mode, "metric_rows": len(metrics), "prediction_rows": len(predictions),
                       "curve_rows": len(curves), "figure_count": len(list(figures.glob("*.png"))),
                       "bootstrap_replicates": config["bootstrap_replicates"], "missing_jobs": missing,
                       "selected_model": selected}
    write_json(output / "metrics.json", metrics_summary)
    write_config_snapshot(output, config)
    write_json(output / "metadata.json", provenance({"run_identity": identity, "checked_jobs": checked,
               "validation_thresholds": config["validation_thresholds"],
               "selection_sha256": digest(selection_path) if selection_path else None,
               "bootstrap_unit": "one validation POI across all regions, seeds, and conditions"}))
    text = [f"# 정상 validation {mode}", "", f"상태는 {metrics_summary['status']}다.", "",
            f"지역·seed 지표 {len(metrics):,}행, OvR 예측 {len(predictions):,}행, PR·ROC 좌표 {len(curves):,}행을 기록했다.",
            f"동일 validation POI를 모든 seed·조건에서 같이 뽑아 bootstrap {config['bootstrap_replicates']:,}회로 95% 구간을 계산했다."]
    if selected:
        text.append(f"고정 backbone은 {selected}이다.")
    if missing:
        text.extend(["", f"미실행 fit 묶음 {len(missing)}개의 목록은 metrics.json에 있다."])
    text.extend(["", "지역별 혼동행렬 그림은 seed별 TN/FP/FN/TP를 합산했다. 각 백분율은 실제 클래스 행 내 비율이다.",
                 "각 지역·seed의 threshold는 정상 validation에서 F1 기준으로 선택했다. "
                 "Ablation의 threshold는 backbone의 full-feature 값으로 고정했다.",
                 "좌표와 지역 정의가 직접 연관되고 같은 validation에서 threshold와 모델을 선택해 외부 일반화 성능이 과대 추정될 수 있다."])
    (output / "report.md").write_text("\n".join(text) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "config.json"))
    parser.add_argument("--data-contract", required=True)
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["baseline", "ablation"], required=True)
    parser.add_argument("--selection")
    parser.add_argument("--cleanup-cleared", action="store_true", required=True)
    args = parser.parse_args()
    if args.mode == "ablation" and not args.selection:
        parser.error("--selection is required for ablation")
    run(args.config, args.data_contract, args.jobs, args.output, args.mode, args.selection)


if __name__ == "__main__":
    main()
