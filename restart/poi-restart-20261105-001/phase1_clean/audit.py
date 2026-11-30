# 정상 실험의 분할·표 원자료·예측·선정·그림 규격을 결정적으로 검증한다.
"""Deterministic checks for the approved clean validation scope."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.metrics import precision_recall_curve, roc_curve
from statsmodels.stats.multitest import multipletests

from common import BASE, CATEGORICAL, FEATURES, METRICS, NUMERIC, REGIONS, digest, load_inputs, read_config, write_json
from summarize import COUNTS, collect, verify_selection


def require(condition, error):
    if not condition:
        raise ValueError(error)


def csv(path):
    return pd.read_csv(path, dtype={"POI_ID": str, "value": str})


def paired_frame_identity(observed, approved):
    for column in ["POI_ID", "region", "split"]:
        require(observed[column].tolist() == approved[column].tolist(), f"{column} order or value differs")


def check_data(contract_path, train, validation, synthetic):
    root = Path(contract_path).parent
    contract = read_config(contract_path)
    manifest_path = root / "split_manifest.csv"
    require(digest(manifest_path) == contract["split_manifest_sha256"], "Split manifest SHA-256 differs")
    manifest = csv(manifest_path)
    require(list(manifest) == ["POI_ID", "region", "split"], "Split manifest includes feature values")
    require(not manifest.POI_ID.duplicated().any(), "Non-disjoint split allocation")
    require(sorted(manifest.region.unique()) == REGIONS, "Split region differs")
    group_size = contract["rows_per_region"]
    expected = {"train": group_size * 7 // 10, "validation": group_size // 10, "test": group_size * 2 // 10}
    if not synthetic:
        require(group_size == 2000 and contract["sample_seed"] == 20261126 and contract["split_seed"] == 20261127,
                "Production sampling design differs")
    source_counts = contract["source_counts_by_region"]
    panel_counts = contract["sample_rows_by_region"]
    require(set(source_counts) == set(panel_counts) == set(REGIONS)
            and sum(source_counts.values()) == contract["source_rows"]
            and sum(panel_counts.values()) == group_size * 17 and all(
                (panel_counts[r] == source_counts[r] if source_counts[r] < group_size
                 else group_size <= panel_counts[r] <= source_counts[r]) for r in REGIONS),
            "Panel allocation exceeds availability or omits a capped region")
    unfilled = [panel_counts[r] for r in REGIONS if source_counts[r] > panel_counts[r]]
    require(not unfilled or max(panel_counts.values()) - min(unfilled) <= 1,
            "Non-capped row allocations differ by more than one")
    apportioned = contract["split_rows_by_region"]
    for split, size in expected.items():
        approved = manifest.loc[manifest.split.eq(split)]
        observed = approved.groupby("region").size().to_dict()
        require(len(approved) == size * 17 and observed == apportioned[split] and set(observed) == set(REGIONS),
                f"Unexpected {split} allocation")
        if split != "test":
            observed = train if split == "train" else validation
            paired_frame_identity(observed.sort_values("POI_ID"), approved.sort_values("POI_ID"))
    require(len(manifest) == group_size * 17, "Additional split values in manifest")
    require(manifest.groupby("region").size().to_dict() == panel_counts,
            "Manifest region totals differ from the panel allocation")
    for region, total in panel_counts.items():
        training_used = apportioned["train"][region]
        validation_used = apportioned["validation"][region]
        require(abs(training_used * 10 - total * 7) < 10
                and abs(validation_used * 3 - (total - training_used)) < 3,
                f"Split allocation differs from regional quota rounding {region}")
    require(not (root / "test.csv").exists() and contract["test"]["rows"] == expected["test"] * 17,
            "Unexpected test feature export")
    return {split: size * 17 for split, size in expected.items()}


def check_figures(root, names):
    figures = Path(root) / "figures"
    files = set(figures.glob("*.png"))
    require({path.stem for path in files} == set(names), f"Unexpected figure set in {root}")
    for path in files:
        with Image.open(path) as image:
            require(image.format == "PNG" and min(image.size) > 200
                    and all(abs(dpi - 300) < 1 for dpi in image.info.get("dpi", (0, 0))),
                    f"Invalid PNG format, dimensions or DPI {path}")
            image.verify()
    return len(files)


def check_table_one(root, train, validation, contract):
    tables = Path(root) / "tables"
    numerical = csv(tables / "table_one_numeric.csv")
    categorical = pd.read_csv(tables / "table_one_categorical.csv", dtype={"value": str}, keep_default_na=False)
    comparisons = csv(tables / "tableone_package_comparison.csv")
    require(len(numerical) == 108, "Expected 3 split summaries × 18 regions × 2 numeric fields")
    require(set(comparisons.status) <= {"PASS", "SINGLETON_DISPLAY_DIFFERENCE"}
            and len(comparisons) == 108 * 8 + 3 * 18 * 3 + 2 * int((~categorical.is_missing).sum()),
            "Incomplete TableOne package comparison")
    packages = read_config(tables / "tableone_package_calls.json")
    require({p["split"]: p["version"] for p in packages} == dict.fromkeys(["train", "validation", "combined"], "0.9.5"),
            "Unexpected TableOne package version or coverage")
    for split, frame in [("train", train), ("validation", validation), ("combined", pd.concat([train, validation]))]:
        for region in ["Overall"] + REGIONS:
            part = frame if region == "Overall" else frame.loc[frame.region.eq(region)]
            for feature in NUMERIC:
                values = part[feature]
                row = numerical.loc[(numerical.split == split) & (numerical.region == region)
                                    & (numerical.feature == feature)].iloc[0]
                target = [len(part), values.count(), values.isna().sum(), values.mean(), values.std(ddof=1),
                          values.median(), values.quantile(.25), values.quantile(.75), values.min(), values.max()]
                labels = ["n_total", "n_valid", "n_missing", "mean", "sd", "median", "q1", "q3", "min", "max"]
                require(np.allclose(row[labels].to_numpy(dtype=float), target, equal_nan=True),
                        f"Incorrect TableOne numeric values {split} {region} {feature}")
            for feature in CATEGORICAL:
                rows = categorical.loc[(categorical.split == split) & (categorical.region == region)
                                       & (categorical.feature == feature)]
                expected = part[feature].value_counts().to_dict()
                require(rows.set_index("value")["count"].to_dict() == expected and len(rows) == len(expected),
                        f"Incorrect TableOne string frequency {split} {region} {feature}")
                require(np.allclose(rows.percent_total, rows["count"] / len(part) * 100)
                        and rows.n_total.eq(len(part)).all()
                        and rows.n_nonmissing.eq(len(part) - expected.get("", 0)).all(),
                        f"Incorrect TableOne total denominator {split} {region} {feature}")
                valid = rows.loc[~rows.is_missing]
                require(np.allclose(pd.to_numeric(valid.percent_nonmissing), valid["count"] / valid.n_nonmissing * 100)
                        and rows.loc[rows.is_missing, "percent_nonmissing"].eq("").all(),
                        f"Incorrect TableOne nonmissing denominator {split} {region} {feature}")
    workbook_frames = pd.read_excel(tables / "table_one.xlsx", sheet_name=None,
                                    dtype={"value": str}, keep_default_na=False)
    require(set(workbook_frames) == {"numeric", "categorical"}
            and len(workbook_frames["numeric"]) == len(numerical)
            and len(workbook_frames["categorical"]) == len(categorical)
            and workbook_frames["categorical"].value.tolist() == categorical.value.tolist(),
            "XLSX shape or category strings differ")
    allocation = csv(tables / "regional_sample_allocation.csv").set_index("region")
    observed_allocation = allocation.to_dict()
    expected_allocation = {"source_available": contract["source_counts_by_region"],
                           "target_sample_rows": dict.fromkeys(REGIONS, contract["rows_per_region"]),
                           "sample_rows": contract["sample_rows_by_region"],
                           **contract["split_rows_by_region"]}
    require(observed_allocation == expected_allocation, "TableOne split and capped allocation table differs")
    balance = csv(tables / "ovr_class_balance.csv")
    for split, counts in contract["split_rows_by_region"].items():
        part = balance.loc[balance.split.eq(split)].set_index("region")
        require(part.positive.to_dict() == counts and part.negative.to_dict() ==
                {r: sum(counts.values()) - n for r, n in counts.items()}, f"OvR positive/negative counts differ {split}")
    quality = csv(tables / "feature_quality_by_region.csv")
    require(len(quality) == 180 and quality.n_missing.le(quality.n_total).all(), "Feature completeness table differs")
    return {"numeric_rows": len(numerical), "categorical_rows": len(categorical),
            "package_comparison_rows": len(comparisons), "feature_quality_rows": len(quality),
            "class_balance_rows": len(balance), "png": check_figures(root, ["class_balance", "missingness"])}


def check_distribution(root, train, validation):
    tables = Path(root) / "tables"
    observations = csv(tables / "distribution_source.csv")
    approved = pd.concat([train, validation], ignore_index=True)
    paired_frame_identity(observations, approved)
    require(list(observations) == ["POI_ID", "region", "split", *FEATURES],
            "Distribution plot source differs from the approved schema")
    matrices = csv(tables / "coordinate_correlation_matrices.csv").set_index(["split", "method", "feature"])
    for split, frame in [("train", train), ("validation", validation)]:
        for method in ["pearson", "spearman"]:
            observed = matrices.loc[(split, method), NUMERIC].reindex(NUMERIC)
            require(np.allclose(observed, frame[NUMERIC].corr(method=method), equal_nan=True),
                    f"Distribution correlation matrix differs {split}/{method}")
    hexbin = csv(tables / "coordinate_hexbin_counts.csv")
    complete = approved.dropna(subset=NUMERIC)
    require(hexbin.groupby("split")["count"].sum().to_dict() == complete.groupby("split").size().to_dict(),
            "Density hexbin does not account for all nonmissing coordinate pairs")
    scatter = csv(tables / "scatter_source.csv")
    sections = [part.sample(n=min(len(part), 300), random_state=42)
                for split in ["train", "validation"] for region in REGIONS
                for part in [complete.loc[complete.split.eq(split) & complete.region.eq(region)]]]
    paired_frame_identity(scatter, pd.concat(sections))
    figures = check_figures(root, ["coordinate_boxplots_histograms", "regional_coordinate_scatter",
                                   "coordinate_correlation_matrices", "regional_histogram_x_coord",
                                   "regional_histogram_y_coord", "coordinate_hexbin"])
    return {"source_rows": len(observations), "matrix_rows": len(matrices), "hexbin_rows": len(hexbin),
            "scatter_rows": len(scatter), "png": figures}


def check_embedding(root, train, validation, config):
    tables = Path(root) / "tables"
    tsne = csv(tables / "tsne_train.csv")
    umap = csv(tables / "umap_train.csv")
    rng = np.random.default_rng(config["embedding"]["seed"])
    selected = []
    for region in REGIONS:
        pool = np.flatnonzero(train.region.eq(region))
        count = min(config["embedding"]["per_region"], len(pool))
        selected.extend(rng.choice(pool, count, replace=False))
    paired_frame_identity(tsne, train.iloc[sorted(selected)])
    paired_frame_identity(tsne, umap)
    validated = csv(tables / "umap_validation.csv")
    paired_frame_identity(validated, validation)
    for coordinates in [tsne, umap, validated]:
        require(np.isfinite(coordinates[["component_1", "component_2"]]).to_numpy().all(),
                "Embedding coordinates are missing or nonfinite")
    centroids = csv(tables / "region_centroids.csv")
    linkage = csv(tables / "dendrogram_linkage.csv")
    require(centroids.iloc[:, 0].tolist() == REGIONS and len(linkage) == 16 and linkage.n_leaves.iloc[-1] == 17,
            "Ward linkage does not include every train region")
    support = csv(tables / "dendrogram_clade_bootstrap.csv")
    params = read_config(tables / "embedding_parameters.json")
    quality = csv(tables / "embedding_quality.csv")
    require(len(support) == 16 and support.replicates.eq(config["embedding"]["dendrogram_bootstrap"]).all()
            and np.allclose(support.matched / support.replicates, support.support)
            and support.support.between(0, 1).all() and support.support.iloc[-1] == 1,
            "Invalid Ward clade bootstrap support")
    require(params["random_seed"] == config["embedding"]["seed"] and params["train_sample_rows"] == len(tsne)
            and params["dendrogram"]["metric"] == "euclidean" and params["dendrogram"]["linkage"] == "ward",
            "Unapproved embedding or linkage parameters")
    require(set(quality.embedding) == {"tsne", "umap"} and len(quality) == 2
            and quality.trustworthiness.between(0, 1).all() and quality.silhouette_by_region.between(-1, 1).all(),
            "Embedding quality diagnostics differ")
    return {"tsne_train": len(tsne), "umap_train": len(umap), "umap_validation": len(validated),
            "linkage_rows": len(linkage), "dendrogram_replicates": int(support.replicates.iloc[0]),
            "png": check_figures(root, ["tsne_train", "umap_train", "umap_validation",
                                       "umap_regions", "region_dendrogram"])}


def check_statistics(root, train, validation, config):
    tables = Path(root) / "tables"
    welch = csv(tables / "welch_region_vs_rest.csv")
    chisq = csv(tables / "chi2_region_vs_rest.csv")
    for values, features in [(welch, NUMERIC), (chisq, CATEGORICAL)]:
        require(len(values) == 17 * len(features) and set(zip(values.region, values.feature)) == set(product(REGIONS, features))
                and values.split.eq("train").all(), "Incorrect regional test coverage")
        observed = values.dropna(subset=["p_value"])
        require(np.allclose(observed.q_value_bh, multipletests(observed.p_value, method="fdr_bh")[1]),
                "BH-FDR differs within family")
    for row in welch.loc[welch.status.eq("OK")].itertuples():
        mask = train.region.eq(row.region)
        a, b = train.loc[mask, row.feature].dropna(), train.loc[~mask, row.feature].dropna()
        expected = ttest_ind(a, b, equal_var=False).pvalue
        require(np.isclose(expected, row.p_value) and np.isclose(a.mean()-b.mean(), row.mean_difference)
                and row.ci_low <= row.mean_difference <= row.ci_high, "Welch test or confidence interval differs")
    for row in chisq.loc[~chisq.status.eq("DEGENERATE")].itertuples():
        valid = train[row.feature].ne("")
        observed = pd.crosstab(train.loc[valid, "region"].eq(row.region), train.loc[valid, row.feature])
        expected = chi2_contingency(observed, correction=False)
        require(np.isclose(expected.pvalue, row.p_value)
                and np.isclose((expected.expected_freq < 5).mean(), row.fraction_expected_below_5),
                "Chi-square test or sparse-cell diagnostic differs")
    for effects in [welch, chisq]:
        intervals = effects.dropna(subset=["p_value"])
        require(np.isfinite(intervals[["effect_ci_low", "effect_ci_high"]]).all().all()
                and intervals.effect_ci_low.le(intervals.effect_ci_high).all(), "Effect-size intervals differ")
    correlations = csv(tables / "coordinate_correlations.csv")
    require(len(correlations) == 4 and set(zip(correlations.split, correlations.method)) ==
            set(product(["train", "validation"], ["pearson", "spearman"])), "Correlation split/method coverage differs")
    cca = csv(tables / "cca_correlations.csv")
    require(len(cca) == 4, "Two CCA components in train and validation are required")
    inference = csv(tables / "cca_inference_by_region.csv")
    require(len(inference) == 72 and set(zip(inference.split, inference.region, inference.component)) ==
            set(product(["train", "validation"], ["Overall"] + REGIONS, [1, 2])), "Regional CCA coverage differs")
    validated = inference.loc[inference.split.eq("validation") & inference.status.eq("OK")]
    require(validated.permutations.eq(config["statistics"]["permutations"]).all()
            and validated.bootstrap_requested.eq(config["statistics"]["bootstrap_replicates"]).all()
            and np.allclose(validated.q_value_bh, multipletests(validated.p_value, method="fdr_bh")[1]),
            "CCA resampling parameters or BH-FDR differs")
    for split, approved in [("train", train), ("validation", validation)]:
        scores = csv(tables / f"cca_scores_{split}.csv")
        require(scores.POI_ID.tolist() == approved.POI_ID.tolist(), f"CCA membership differs {split}")
        for component in [1, 2]:
            observed = scores[f"x_component_{component}"].corr(scores[f"category_component_{component}"])
            expected = cca.loc[cca.split.eq(split) & cca.component.eq(component), "correlation"].iloc[0]
            require(np.isclose(observed, expected), f"CCA correlation differs {split} {component}")
            for region in ["Overall"] + REGIONS:
                part = scores if region == "Overall" else scores.loc[scores.region.eq(region)]
                observed = part[f"x_component_{component}"].corr(part[f"category_component_{component}"])
                row = inference.loc[inference.split.eq(split) & inference.component.eq(component)
                                    & inference.region.eq(region)].iloc[0]
                require(row.n == len(part) and np.isclose(observed, row.correlation, equal_nan=True),
                        f"CCA regional value differs {split} {region} {component}")
    return {"welch_rows": len(welch), "chi2_rows": len(chisq), "correlation_rows": len(correlations),
            "cca_rows": len(cca), "cca_inference_rows": len(inference), "cca_resampling_rows": len(validated),
            "png": check_figures(root, ["cca_correlations", "regional_effect_sizes_forest", "feature_association_heatmaps"])}


def check_bootstrap_draws(draws, predictions, validation, config):
    iterations = config["bootstrap_replicates"]
    require(draws.replicate.tolist() == list(range(iterations)), "Bootstrap replicate index differs")
    rng = np.random.default_rng(config["bootstrap_seed"])
    probes = {0, iterations // 2, iterations - 1}
    n = len(validation)
    indexed_predictions = {}
    for (model, variant), part in predictions.groupby(["model", "variant"]):
        seeds = sorted(part.seed.unique())
        if seeds != sorted(config["seeds"]):
            continue
        columns = pd.MultiIndex.from_product([REGIONS, seeds])
        pivot = part.pivot(index="POI_ID", columns=["target_region", "seed"], values="y_pred")
        indexed_predictions[f"{model}__{variant}"] = pivot.reindex(
            index=validation.POI_ID, columns=columns).to_numpy(dtype=np.int64)
    require(set(draws.columns) == {"replicate", *indexed_predictions}, "Incomplete bootstrap model or ablation coverage")
    truth = np.repeat(validation.region.to_numpy()[:, None] == np.array(REGIONS), len(config["seeds"]), axis=1)
    for index in range(iterations):
        selected = rng.integers(n, size=n)
        if index not in probes:
            continue
        expected = truth[selected]
        for name, predicted in indexed_predictions.items():
            actual = predicted[selected]
            denominator = expected.sum(axis=0) + actual.sum(axis=0)
            true_positives = (expected & actual.astype(bool)).sum(axis=0)
            f1 = np.divide(2 * true_positives, denominator, out=np.zeros(len(denominator)), where=denominator > 0)
            require(np.isclose(f1.mean(), draws.loc[index, name]), f"Paired POI bootstrap draw differs {index}/{name}")


def check_model_report(root, jobs, mode, config, train, validation, baseline=None):
    selected = None
    if mode == "ablation":
        selection = read_config(Path(baseline) / "selection.json")
        verify_selection(selection, jobs, config, train, validation)
        selected = selection["selected_model"]
    metrics, predictions, _, missing = collect(jobs, config, train, validation, mode, selected)
    tables = Path(root) / "tables"
    published = csv(tables / "regional_seed_metrics.csv")
    pd.testing.assert_frame_equal(published, metrics)
    pd.testing.assert_frame_equal(pd.read_parquet(tables / "all_predictions.parquet"), predictions)
    macro = csv(tables / "macro_by_seed.csv").set_index(["model", "variant", "seed"])
    expected_macro = metrics.groupby(["model", "variant", "seed"])[METRICS].mean()
    pd.testing.assert_frame_equal(macro, expected_macro)
    cm = csv(tables / "confusion_by_seed.csv")
    for row_sum, positions in [(cm.tn + cm.fp, ["tn", "fp"]), (cm.fn + cm.tp, ["fn", "tp"])]:
        for position in positions:
            require(np.allclose(cm[position + "_row_normalized"], cm[position] / row_sum),
                    f"Row confusion normalization differs for {position}")
    require(np.array_equal(cm[COUNTS], metrics[COUNTS]), "Confusion counts differ")
    points = pd.read_parquet(tables / "pr_roc_points.parquet")
    prediction_groups = predictions.groupby(["model", "variant", "seed", "target_region"])
    for key, part in points.groupby(["model", "variant", "seed", "region"], sort=True):
        source = prediction_groups.get_group(key)
        pr = part.loc[part.curve.eq("PR")].sort_values("point")
        precision, recall, pr_threshold = precision_recall_curve(source.y_true, source.y_score)
        require(np.allclose(pr.x, recall) and np.allclose(pr.y, precision)
                and np.allclose(pr.threshold, np.append(pr_threshold, np.nan), equal_nan=True), f"PR differs {key}")
        roc = part.loc[part.curve.eq("ROC")].sort_values("point")
        fpr, tpr, threshold = roc_curve(source.y_true, source.y_score, drop_intermediate=False)
        require(np.allclose(roc.x, fpr) and np.allclose(roc.y, tpr) and np.allclose(roc.threshold, threshold),
                f"ROC differs {key}")
    require(points.groupby(["model", "variant", "seed", "region"]).ngroups == len(metrics), "Incomplete curve scope")
    groups = metrics[["model", "variant"]].drop_duplicates().itertuples(index=False, name=None)
    figure_names = [f"{model}_{variant}_{kind}" for model, variant in groups for kind in ["pr", "roc", "confusion"]]
    if mode == "ablation" and not missing:
        figure_names.extend(["ablation_regional_f1", "ablation_macro_f1_intervals"])
        require(len(csv(tables / "ablation_rank_spearman.csv")) == 3, "Missing seed pairs for ablation ranking")
    intervals = csv(tables / "paired_bootstrap_macro_f1.csv")
    draws = pd.read_parquet(tables / "paired_bootstrap_replicates.parquet")
    require(len(draws) == config["bootstrap_replicates"], "Unexpected bootstrap replicate count")
    check_bootstrap_draws(draws, predictions, validation, config)
    for row in intervals.itertuples():
        values = draws[f"{row.model}__{row.variant}"]
        require(np.allclose(np.quantile(values, [.025, .975]), [row.ci_low, row.ci_high]),
                "Percentile interval differs")
        if mode == "ablation":
            deltas = values - draws[f"{row.model}__full"]
            require(np.allclose(np.quantile(deltas, [.025, .975]), [row.delta_ci_low, row.delta_ci_high]),
                    "Paired percentile interval differs")
    if mode == "baseline":
        figure_names.extend(["regional_model_f1", "summary_pr", "summary_roc"])
        difference = csv(tables / "paired_bootstrap_model_differences.csv")
        require(len(difference) == len(intervals) * (len(intervals) - 1) // 2, "Incomplete paired model comparisons")
        for row in difference.itertuples():
            values = draws[f"{row.model_a}__full"] - draws[f"{row.model_b}__full"]
            require(np.allclose(np.quantile(values, [.025, .975]), [row.ci_low, row.ci_high]),
                    "Model paired percentile interval differs")
        selection_path = Path(root) / "selection.json"
        if not missing:
            verify_selection(read_config(selection_path), jobs, config, train, validation)
        else:
            require(not selection_path.exists(), "Backbone was selected from an incomplete baseline")
    return {"metric_rows": len(metrics), "prediction_rows": len(predictions), "curve_rows": len(points),
            "png": check_figures(root, figure_names), "missing_jobs": missing}


def run(args):
    config = read_config(args.config)
    train, validation, _ = load_inputs(args.data_contract)
    contract = read_config(args.data_contract)
    if not args.synthetic:
        canonical = read_config(BASE / "config.json")
        require(config == canonical, "Production config differs from the frozen clean protocol")
    cases = [
        ("split", args.data_contract, lambda path: check_data(path, train, validation, args.synthetic)),
        ("02_tableone", args.tableone, lambda path: check_table_one(path, train, validation, contract)),
        ("03_distribution", args.distribution, lambda path: check_distribution(path, train, validation)),
        ("04_embedding", args.embedding, lambda path: check_embedding(path, train, validation, config)),
        ("05_statistics", args.statistics, lambda path: check_statistics(path, train, validation, config)),
        ("06_baseline", args.baseline, lambda path: check_model_report(path, args.jobs, "baseline", config, train, validation)),
        ("07_ablation", args.ablation, lambda path: check_model_report(path, args.jobs, "ablation", config, train, validation, args.baseline)),
    ]
    verdicts = []
    for name, path, validator in cases:
        if path is None:
            verdicts.append({"requirement": name, "verdict": "NOT_RUN"})
            continue
        try:
            if name != "split":
                require(not list(Path(path).rglob("*.svg")), f"SVG artifact present in {path}")
            details = validator(path)
            verdicts.append({"requirement": name, "verdict": "PARTIAL" if details.get("missing_jobs") else "PASS",
                             "evidence": str(path), "observed": details})
        except Exception as error:
            verdicts.append({"requirement": name, "verdict": "FAIL", "evidence": str(path),
                             "limitation": f"{type(error).__name__}: {error}"})
    write_json(args.output, {"synthetic": args.synthetic,
               "deterministic_checks_only": True, "independent_review": "PENDING_FRESH_REVIEW",
               "verdicts": verdicts})
    return all(row["verdict"] == "PASS" for row in verdicts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "config.json"))
    for name in ["data-contract", "tableone", "distribution", "embedding", "statistics", "jobs", "baseline", "ablation", "output"]:
        parser.add_argument("--" + name, required=name in ["data-contract", "output"])
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cleanup-cleared", action="store_true", required=True)
    args = parser.parse_args()
    sys_exit = 0 if run(args) else 1
    raise SystemExit(sys_exit)


if __name__ == "__main__":
    main()
