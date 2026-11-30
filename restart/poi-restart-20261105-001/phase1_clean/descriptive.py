# 새 정상 표본의 Table One, 분포·임베딩 그림과 지역별 연관 통계 및 원표를 생성한다.
"""Clean-only descriptive stages with train-fitted representations."""
import argparse
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder
from statsmodels.stats.multitest import multipletests

from common import (BASE, CATEGORICAL, FEATURES, NUMERIC, REGIONS, dense, digest,
                    declare_category_missing, load_inputs, preprocessor, provenance, read_config, save_figure,
                    write_config_snapshot, write_json)


def tableone_checks(result, split, numerical, categorical):
    checks = []
    for region in ["Overall"] + REGIONS:
        summary = result.cont_describe_all if region == "Overall" else result.cont_describe
        categories = result.cat_describe_all if region == "Overall" else result.cat_describe
        for row in numerical.loc[(numerical.split == split) & (numerical.region == region)].itertuples():
            for field, package_field in {"n_valid": "count", "mean": "mean", "sd": "std", "median": "median",
                                         "q1": "q25", "q3": "q75", "min": "min", "max": "max"}.items():
                reported = getattr(row, field)
                observed = summary.reindex(index=[row.feature], columns=[(package_field, region)]).iloc[0, 0]
                equal = np.isclose(reported, observed, rtol=1e-10, atol=1e-10, equal_nan=True)
                singleton = field == "sd" and row.n_total == 1 and row.n_valid == 1 and observed == 0
                checks.append({"split": split, "region": region, "feature": row.feature, "value": "",
                               "summary": field, "custom": reported, "tableone": observed,
                               "status": "SINGLETON_DISPLAY_DIFFERENCE" if singleton else "PASS" if equal else "FAIL"})
        for row in categorical.loc[(categorical.split == split) & (categorical.region == region)].itertuples():
            if row.is_missing:
                continue
            for field, package_field in {"count": "freq", "percent_nonmissing": "percent"}.items():
                reported = getattr(row, field)
                observed = categories.loc[(row.feature, row.value), (package_field, region)]
                equal = np.isclose(reported, observed, rtol=1e-10, atol=1e-10)
                checks.append({"split": split, "region": region, "feature": row.feature, "value": row.value,
                               "summary": field, "custom": reported, "tableone": observed,
                               "status": "PASS" if equal else "FAIL"})
        for feature in CATEGORICAL:
            rows = categorical.loc[(categorical.split == split) & (categorical.region == region)
                                   & (categorical.feature == feature)]
            reported = int(rows.loc[rows.is_missing, "count"].sum())
            # TableOne exposes the missing count through the valid count repeated for each level.
            package_count = categories["n"][region].get(feature)
            group_size = int(rows.n_total.iloc[0])
            observed = group_size
            if package_count is not None and len(package_count):
                observed = group_size - int(package_count.iloc[0])
            checks.append({"split": split, "region": region, "feature": feature, "value": "",
                           "summary": "n_missing", "custom": reported, "tableone": observed,
                           "status": "PASS" if reported == observed else "FAIL"})
    return checks


def table_one(train, validation, output):
    import importlib.metadata
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from tableone import TableOne
    version = importlib.metadata.version("tableone")
    if version != "0.9.5":
        raise ValueError("TableOne validation requires tableone 0.9.5")
    numeric_rows, categorical_rows, package_records, checks = [], [], [], []
    frames = {"train": train, "validation": validation,
              "combined": pd.concat([train, validation], ignore_index=True)}
    for split, frame in frames.items():
        for region in ["Overall"] + REGIONS:
            part = frame if region == "Overall" else frame.loc[frame.region.eq(region)]
            for feature in NUMERIC:
                values = part[feature].dropna()
                numeric_rows.append({"split": split, "region": region, "feature": feature,
                    "n_total": len(part), "n_valid": len(values), "n_missing": len(part)-len(values),
                    "mean": values.mean(), "sd": values.std(ddof=1), "median": values.median(),
                    "q1": values.quantile(.25), "q3": values.quantile(.75),
                    "min": values.min(), "max": values.max()})
            for feature in CATEGORICAL:
                nonmissing = part[feature].ne("").sum()
                for value, count in part[feature].value_counts(dropna=False).sort_index().items():
                    categorical_rows.append({"split": split, "region": region, "feature": feature,
                        "value": value, "is_missing": value == "", "count": count,
                        "n_total": len(part), "n_nonmissing": nonmissing,
                        "percent_total": count / len(part) * 100,
                        "percent_nonmissing": count / nonmissing * 100 if value != "" and nonmissing else np.nan})
        package_input = frame[FEATURES + ["region"]].copy()
        # Declare only exact-empty categories as missing for the package copy.
        package_input[CATEGORICAL] = package_input[CATEGORICAL].replace("", np.nan)
        with warnings.catch_warnings(record=True) as caught:
            result = TableOne(package_input, columns=FEATURES, categorical=CATEGORICAL,
                              groupby="region", pval=False, missing=True, include_null=False, decimals=8, ddof=1)
        result.tableone.to_csv(output / ("tableone_package_" + split + ".csv"))
        checks.extend(tableone_checks(result, split, pd.DataFrame(numeric_rows), pd.DataFrame(categorical_rows)))
        package_records.append({"split": split, "version": version, "warnings": [str(w.message) for w in caught],
                                "package_rows": len(result.tableone)})
    numerical = pd.DataFrame(numeric_rows)
    categorical = pd.DataFrame(categorical_rows)
    numerical.to_csv(output / "table_one_numeric.csv", index=False)
    categorical.to_csv(output / "table_one_categorical.csv", index=False)
    comparison = pd.DataFrame(checks)
    comparison.to_csv(output / "tableone_package_comparison.csv", index=False)
    if comparison.status.eq("FAIL").any():
        raise ValueError("TableOne 0.9.5 discrepancies; inspect tableone_package_comparison.csv")
    workbook = Workbook(write_only=True)
    for title, frame in [("numeric", numerical), ("categorical", categorical)]:
        sheet = workbook.create_sheet(title)
        sheet.append(frame.columns.tolist())
        for row in frame.itertuples(index=False, name=None):
            cells = []
            for value in row:
                if isinstance(value, str):
                    cell = WriteOnlyCell(sheet, value=value)
                    cell.data_type = "s"
                    cells.append(cell)
                else:
                    cells.append(None if pd.isna(value) else value)
            sheet.append(cells)
    workbook.save(output / "table_one.xlsx")
    for split, frame in frames.items():
        if split != "combined":
            frame[["POI_ID", "region", "split"] + FEATURES].to_csv(output / ("table_one_source_" + split + ".csv"), index=False)
    write_json(output / "tableone_package_calls.json", package_records)
    balance = pd.concat([f.groupby("region").size().rename(split) for split, f in frames.items()], axis=1)
    balance.to_csv(output / "regional_counts.csv")
    return {"numeric_rows": len(numerical), "categorical_rows": len(categorical),
            "package_calls": len(package_records), "package_comparison_rows": len(comparison)}


def descriptive_figures(train, validation, allocation, tables, figures):
    quality = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharey=True, layout="constrained")
    for ax, (split, data) in zip(axes, [("train", train), ("validation", validation)]):
        for region in ["Overall"] + REGIONS:
            part = data if region == "Overall" else data.loc[data.region.eq(region)]
            for feature in FEATURES:
                values = part[feature].dropna() if feature in NUMERIC else part.loc[part[feature].ne(""), feature]
                outliers = np.nan
                if feature in NUMERIC and len(values):
                    low, high = values.quantile([.25, .75])
                    distance = 1.5 * (high - low)
                    outliers = ((values < low - distance) | (values > high + distance)).sum()
                quality.append({"split": split, "region": region, "feature": feature, "n_total": len(part),
                                "n_missing": len(part) - len(values), "missing_fraction": 1 - len(values) / len(part),
                                "n_distinct_nonmissing": values.nunique(), "tukey_outliers": outliers})
        rows = pd.DataFrame(quality)
        shown = rows.loc[rows.split.eq(split)].pivot(index="region", columns="feature", values="missing_fraction")
        shown = shown.reindex(index=["Overall"] + REGIONS, columns=FEATURES)
        im = ax.imshow(shown, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_title(f"{split} · n={len(data):,}")
        ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=35, ha="right")
        ax.set_yticks(range(len(shown)), shown.index)
    fig.suptitle("Declared feature missingness · clean POI")
    fig.colorbar(im, ax=axes, label="Missing fraction")
    save_figure(fig, figures, "missingness")
    pd.DataFrame(quality).to_csv(tables / "feature_quality_by_region.csv", index=False)

    split_counts = allocation[["train", "validation", "test"]]
    rows = []
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    bottom = np.zeros(len(REGIONS), dtype=int)
    for split, color in [("train", "#254f76"), ("validation", "#f08e47"), ("test", "#769c8c")]:
        n = int(split_counts[split].sum())
        counts = split_counts.loc[REGIONS, split]
        ax.barh(REGIONS, counts, left=bottom, label=f"{split} · n={n:,}", color=color)
        bottom += counts.to_numpy()
        rows.extend({"split": split, "region": region, "positive": int(positive), "negative": n - int(positive)}
                    for region, positive in counts.items())
    ax.invert_yaxis()
    ax.set_title("Clean POI allocation by target region")
    ax.set_xlabel("POI count · test from ID-only split manifest")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.18), ncol=3)
    save_figure(fig, figures, "class_balance")
    pd.DataFrame(rows).to_csv(tables / "ovr_class_balance.csv", index=False)
    return {"feature_quality_rows": len(quality), "class_balance_rows": len(rows)}


def distribution(train, validation, output, figures):
    frame = pd.concat([train, validation], ignore_index=True)
    frame[["POI_ID", "region", "split"] + FEATURES].to_csv(output / "distribution_source.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey="row")
    for index, feature in enumerate(NUMERIC):
        for column, (split, part) in enumerate([("train", train), ("validation", validation)]):
            groups = [part.loc[part.region.eq(region), feature].dropna() for region in REGIONS]
            axes[index, column].boxplot(groups, tick_labels=REGIONS, showfliers=False)
            axes[index, column].tick_params(axis="x", rotation=90)
            axes[index, column].set_title(split)
        axes[index, 0].set_ylabel(feature + " (source units)")
        bins = np.histogram_bin_edges(frame[feature].dropna(), bins=50)
        for split, part in [("train", train), ("validation", validation)]:
            axes[index, 2].hist(part[feature].dropna(), bins=bins, density=True, histtype="step",
                                orientation="horizontal", label=split)
        axes[index, 2].set_xlabel("Density")
        axes[index, 2].legend()
        regional_fig, grouped_axes = plt.subplots(5, 4, figsize=(13, 11), sharex=True, sharey=True,
                                                  layout="constrained")
        regional_fig.suptitle(feature + " regional histograms")
        regional_fig.supxlabel(feature + " (source units)")
        regional_fig.supylabel("Density")
        for region, ax in zip(REGIONS, grouped_axes.flat):
            ax.set_title(region, fontsize=9)
            for split, part in [("train", train), ("validation", validation)]:
                values = part.loc[part.region.eq(region), feature].dropna()
                if len(values):
                    ax.hist(values, bins=bins, density=True, histtype="step", label=split)
        handles, labels = grouped_axes.flat[0].get_legend_handles_labels()
        for ax in list(grouped_axes.flat)[len(REGIONS):]:
            ax.set_axis_off()
        grouped_axes.flat[len(REGIONS)].legend(handles, labels, loc="center")
        save_figure(regional_fig, figures, "regional_histogram_" + feature.lower())
    fig.tight_layout()
    save_figure(fig, figures, "coordinate_boxplots_histograms")
    colors = plt.get_cmap("tab20")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharex=True, sharey=True)
    scatter_sections = []
    for ax, (split, part) in zip(axes, [("train", train), ("validation", validation)]):
        sampled = []
        for index, region in enumerate(REGIONS):
            group = part.loc[part.region.eq(region), ["POI_ID", "region", "split", *NUMERIC]].dropna()
            group = group.sample(n=min(len(group), 300), random_state=42)
            sampled.append(group)
            ax.scatter(group.X_COORD, group.Y_COORD, s=3, alpha=.4, label=region, color=colors(index))
        selected = pd.concat(sampled, ignore_index=True)
        scatter_sections.append(selected)
        ax.set_title(f"{split} · n={len(selected):,}, seed=42")
        ax.set_xlabel("X_COORD (source units)")
        ax.set_ylabel("Y_COORD (source units)")
    axes[1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1, 1))
    save_figure(fig, figures, "regional_coordinate_scatter")
    scatter = pd.concat(scatter_sections, ignore_index=True)
    scatter.to_csv(output / "scatter_source.csv", index=False)
    complete = frame.dropna(subset=NUMERIC)
    xmin, xmax = complete.X_COORD.min(), complete.X_COORD.max()
    ymin, ymax = complete.Y_COORD.min(), complete.Y_COORD.max()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True, layout="constrained")
    bins = []
    collections = []
    for ax, split in zip(axes, ["train", "validation"]):
        part = complete.loc[complete.split.eq(split)]
        hexagons = ax.hexbin(part.X_COORD, part.Y_COORD, gridsize=65, mincnt=1,
                             extent=(xmin, xmax, ymin, ymax), cmap="viridis")
        collections.append(hexagons)
        centers = pd.DataFrame(hexagons.get_offsets(), columns=NUMERIC)
        bins.append(centers.assign(split=split, count=hexagons.get_array().astype(int)))
        ax.set_title(f"{split} · n={len(part):,}")
        ax.set_xlabel("X_COORD (source units)")
    extent_counts = pd.concat(bins, ignore_index=True)
    for collection in collections:
        collection.set_norm(LogNorm(1, max(2, int(extent_counts["count"].max()))))
    axes[0].set_ylabel("Y_COORD (source units)")
    fig.colorbar(collections[0], ax=axes, label="POI count per hexagon · log scale")
    save_figure(fig, figures, "coordinate_hexbin")
    extent_counts.to_csv(output / "coordinate_hexbin_counts.csv", index=False)
    matrices = {}
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    for row, (split, part) in enumerate([("train", train), ("validation", validation)]):
        for column, method in enumerate(["pearson", "spearman"]):
            matrix = part[NUMERIC].corr(method=method)
            matrices[(split, method)] = matrix
            ax = axes[row, column]
            colors = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
            ax.set_xticks(range(2), NUMERIC)
            ax.set_yticks(range(2), NUMERIC)
            ax.set_title(f"{split} · {method}")
            for y in range(2):
                for x in range(2):
                    ax.text(x, y, f"{matrix.iloc[y, x]:.3f}", ha="center", va="center")
    fig.colorbar(colors, ax=axes, label="Correlation")
    save_figure(fig, figures, "coordinate_correlation_matrices")
    pd.concat(matrices, names=["split", "method", "feature"]).to_csv(output / "coordinate_correlation_matrices.csv")
    return {"distribution_rows": len(frame), "scatter_rows": len(scatter), "hexbin_rows": len(extent_counts)}


def welch_values(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if min(len(a), len(b)) < 2:
        return {"mean_difference": np.nan, "p_value": np.nan, "statistic": np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "hedges_g": np.nan, "status": "INSUFFICIENT"}
    difference = float(a.mean()-b.mean())
    va, vb = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b)
    error = np.sqrt(va+vb)
    if error == 0:
        return {"mean_difference": difference, "p_value": np.nan, "statistic": np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "hedges_g": np.nan, "status": "DEGENERATE"}
    degrees = (va+vb)**2 / (va**2/(len(a)-1)+vb**2/(len(b)-1))
    statistic, pvalue = stats.ttest_ind(a, b, equal_var=False)
    width = stats.t.ppf(.975, degrees)*error
    pooled = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    correction = 1-3/(4*(len(a)+len(b))-9)
    hedges_g = correction * difference / pooled
    effect_error = np.sqrt((len(a)+len(b))/(len(a)*len(b)) + hedges_g**2/(2*(len(a)+len(b)-2)))
    return {"mean_difference": difference, "p_value": pvalue, "statistic": statistic,
            "degrees_of_freedom": degrees, "ci_low": difference-width, "ci_high": difference+width,
            "hedges_g": hedges_g, "effect_ci_low": hedges_g - 1.96 * effect_error,
            "effect_ci_high": hedges_g + 1.96 * effect_error, "status": "OK",
            "effect_ci_method": "Hedges g approximate normal interval",
            "assumption": "Independent POIs; Welch unequal-variance comparison; large-sample inference"}


def adjust_pvalues(frame):
    valid = frame.p_value.notna()
    frame["q_value_bh"] = np.nan
    if valid.any():
        frame.loc[valid, "q_value_bh"] = multipletests(frame.loc[valid, "p_value"], method="fdr_bh")[1]
    return frame


def cramers_v_bootstrap(counts, rng, replicates):
    """Resample observed levels independently inside each OvR group."""
    totals = counts.sum(axis=1)
    groups = [rng.multinomial(total, counts[index] / total, size=replicates)
              for index, total in enumerate(totals)]
    sample = np.stack(groups, axis=1)
    population = sample.sum(axis=1)
    expected = population[:, None, :] * (totals / totals.sum())[None, :, None]
    terms = np.divide((sample - expected) ** 2, expected, out=np.zeros_like(expected), where=expected != 0)
    values = np.sqrt(terms.sum(axis=(1, 2)) / totals.sum())
    return np.quantile(values, [.025, .975])


def effect_size_plot(welch, categorical, n, figures):
    fig, axes = plt.subplots(1, 2, figsize=(16, 14), layout="constrained")
    fig.suptitle(f"Region versus rest · clean train n={n:,} · 95% effect-size intervals")
    subjects = [
        (welch, "hedges_g", "Hedges g (Welch comparisons)", NUMERIC),
        (categorical, "cramers_v", "Cramér’s V (chi-square comparisons)", CATEGORICAL),
    ]
    for ax, (rows, effect, label, features) in zip(axes, subjects):
        data = rows.dropna(subset=[effect]).reset_index(drop=True)
        for index, feature in enumerate(features):
            group = data.loc[data.feature.eq(feature)]
            color = plt.get_cmap("Dark2")(index)
            ax.hlines(group.index, group.effect_ci_low, group.effect_ci_high, color=color, alpha=.6)
            ax.scatter(group[effect], group.index, color=color, s=12)
        ax.set_yticks(data.index, [f"{row.region} · {row.feature.replace('ASORT_', '')} · q={row.q_value_bh:.2g}"
                                  for row in data.itertuples()], fontsize=7)
        ax.invert_yaxis()
        ax.axvline(0, color="#8a8a8a", linewidth=.8)
        ax.set_xlabel(label)
    save_figure(fig, figures, "regional_effect_sizes_forest")


def feature_association_plot(train, output, figures):
    category_matrix = pd.DataFrame(np.eye(len(CATEGORICAL)), index=CATEGORICAL, columns=CATEGORICAL)
    counts = []
    for i, feature_a in enumerate(CATEGORICAL):
        for feature_b in CATEGORICAL[i + 1:]:
            valid = train[feature_a].ne("") & train[feature_b].ne("")
            data = pd.crosstab(train.loc[valid, feature_a], train.loc[valid, feature_b])
            minimum_dimension = min(data.shape) - 1
            statistic = stats.chi2_contingency(data, correction=False).statistic if minimum_dimension > 0 else np.nan
            value = np.sqrt(statistic / (valid.sum() * minimum_dimension)) if minimum_dimension > 0 else np.nan
            category_matrix.loc[feature_a, feature_b] = category_matrix.loc[feature_b, feature_a] = value
            counts.append({"feature_a": feature_a, "feature_b": feature_b, "n_pairwise_nonmissing": valid.sum(),
                           "cramers_v": value})
    pd.DataFrame(counts).to_csv(output / "categorical_pair_associations.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    fig.suptitle(f"Clean train feature associations · n={len(train):,} before missing exclusions")
    panels = [(train[NUMERIC].corr(method=method), method.title()) for method in ["pearson", "spearman"]]
    for ax, (matrix, method) in zip(axes, [*panels, (category_matrix, "Cramér’s V")]):
        ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(np.arange(len(matrix)), matrix.columns, fontsize=8, rotation=35, ha="right")
        ax.set_yticks(np.arange(len(matrix)), matrix.index, fontsize=8)
        ax.set_title(method)
        for y in range(len(matrix)):
            for x in range(len(matrix)):
                ax.text(x, y, f"{matrix.iloc[y, x]:.3f}", ha="center", va="center", fontsize=8)
    save_figure(fig, figures, "feature_association_heatmaps")


def pearson_rows(x, y):
    centered_x = x - x.mean(axis=-1, keepdims=True)
    centered_y = y - y.mean(axis=-1, keepdims=True)
    scale = np.sqrt((centered_x**2).sum(axis=-1) * (centered_y**2).sum(axis=-1))
    return np.divide((centered_x * centered_y).sum(axis=-1), scale,
                     out=np.full(np.shape(scale), np.nan), where=scale > 0)


def validation_cca_uncertainty(x, y, config, rng):
    observed = float(pearson_rows(x, y))
    n = len(x)
    if n < 3 or not np.isfinite(observed):
        return {"correlation": observed, "status": "DEGENERATE"}
    trials = []
    for start in range(0, config["permutations"], 64):
        size = min(64, config["permutations"] - start)
        indices = np.stack([rng.permutation(n) for _ in range(size)])
        trials.extend(pearson_rows(x, y[indices]))
    pvalue = (1 + (np.abs(trials) >= abs(observed)).sum()) / (config["permutations"] + 1)
    draws = []
    for start in range(0, config["bootstrap_replicates"], 64):
        size = min(64, config["bootstrap_replicates"] - start)
        indices = rng.integers(n, size=(size, n))
        draws.extend(pearson_rows(x[indices], y[indices]))
    valid = np.asarray(draws)[np.isfinite(draws)]
    low, high = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
    return {"correlation": observed, "p_value": pvalue, "ci_low": low, "ci_high": high,
            "permutations": config["permutations"], "bootstrap_requested": config["bootstrap_replicates"],
            "bootstrap_valid": len(valid), "status": "OK" if len(valid) else "DEGENERATE"}


def association(train, validation, config, output, figures):
    numeric_tests, categorical_tests, correlations = [], [], []
    rng = np.random.default_rng(config["seed"])
    for region in REGIONS:
        mask = train.region.eq(region)
        for feature in NUMERIC:
            a, b = train.loc[mask, feature].dropna(), train.loc[~mask, feature].dropna()
            numeric_tests.append({"region": region, "feature": feature, "split": "train",
                                  "n_region": len(a), "n_rest": len(b), **welch_values(a, b)})
        for feature in CATEGORICAL:
            valid = train[feature].ne("")
            table = pd.crosstab(mask[valid], train.loc[valid, feature]).reindex(index=[False, True], fill_value=0)
            table.to_csv(output / ("chi2_counts_" + region + "_" + feature + ".csv"))
            if table.shape[1] < 2 or table.sum(axis=1).eq(0).any():
                categorical_tests.append({"region": region, "feature": feature, "split": "train",
                                          "p_value": np.nan, "status": "DEGENERATE"})
                continue
            statistic, pvalue, dof, expected = stats.chi2_contingency(table, correction=False)
            fraction_small = float((expected < 5).mean())
            interval = cramers_v_bootstrap(table.to_numpy(), rng, config["bootstrap_replicates"])
            categorical_tests.append({"region": region, "feature": feature, "split": "train",
                "chi_square": statistic, "p_value": pvalue, "degrees_of_freedom": dof,
                "n_region_nonmissing": int((mask & valid).sum()), "n_rest_nonmissing": int((~mask & valid).sum()),
                "n_missing_excluded": int((~valid).sum()), "effect_ci_low": interval[0], "effect_ci_high": interval[1],
                "effect_ci_method": "stratified percentile bootstrap in region and rest",
                "cramers_v": np.sqrt(statistic / (table.to_numpy().sum() * min(table.shape[0]-1, table.shape[1]-1))),
                "min_expected_count": expected.min(), "fraction_expected_below_5": fraction_small,
                "status": "SPARSE_ASYMPTOTIC_EXPLORATORY" if expected.min() < 1 or fraction_small > .2 else "OK"})
    welch = adjust_pvalues(pd.DataFrame(numeric_tests))
    categorical = adjust_pvalues(pd.DataFrame(categorical_tests))
    welch.to_csv(output / "welch_region_vs_rest.csv", index=False)
    categorical.to_csv(output / "chi2_region_vs_rest.csv", index=False)
    effect_size_plot(welch, categorical, len(train), figures)
    feature_association_plot(train, output, figures)
    for split, part in [("train", train), ("validation", validation)]:
        pair = part[NUMERIC].dropna()
        for method in ["pearson", "spearman"]:
            function = stats.pearsonr if method == "pearson" else stats.spearmanr
            result = function(pair.X_COORD, pair.Y_COORD)
            correlations.append({"split": split, "method": method, "feature_a": NUMERIC[0],
                "feature_b": NUMERIC[1], "n": len(pair), "correlation": result.statistic,
                "p_value": result.pvalue})
    pd.DataFrame(correlations).to_csv(output / "coordinate_correlations.csv", index=False)
    # CCA uses train-only numerical imputation and category SVD rank reduction.
    transform = preprocessor(NUMERIC)
    x_train = dense(transform.fit_transform(train))
    x_validation = dense(transform.transform(validation))
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    c_train = encoder.fit_transform(declare_category_missing(train[CATEGORICAL]))
    c_validation = encoder.transform(declare_category_missing(validation[CATEGORICAL]))
    center = c_train.mean(axis=0)
    _, singular, right = np.linalg.svd(c_train-center, full_matrices=False)
    tolerance = max(c_train.shape)*np.finfo(float).eps*singular.max()
    rank = int((singular > tolerance).sum())
    components = min(2, rank, np.linalg.matrix_rank(x_train))
    if components < 1:
        write_json(output / "cca_status.json", {"status": "DEGENERATE", "categorical_rank": rank})
        return {"welch_rows": len(numeric_tests), "chi2_rows": len(categorical_tests),
                "coordinate_correlation_rows": len(correlations), "cca_rows": 0}
    basis = right[:rank].T
    y_train = (c_train-center) @ basis
    y_validation = (c_validation-center) @ basis
    model = CCA(n_components=components, max_iter=2000, tol=1e-7)
    model.fit(x_train, y_train)
    rows = []
    inference = []
    loading_rows = []
    for split, x, y, part in [("train", x_train, y_train, train),
                               ("validation", x_validation, y_validation, validation)]:
        xs, ys = model.transform(x, y)
        for index in range(components):
            correlation = np.corrcoef(xs[:, index], ys[:, index])[0, 1]
            rows.append({"split": split, "component": index+1, "correlation": correlation,
                         "n": len(x), "category_train_rank": rank})
            for region in ["Overall"] + REGIONS:
                include = np.ones(len(part), dtype=bool) if region == "Overall" else part.region.eq(region).to_numpy()
                selected_x, selected_y = xs[include, index], ys[include, index]
                if split == "validation":
                    result = validation_cca_uncertainty(selected_x, selected_y, config, rng)
                else:
                    result = {"correlation": float(pearson_rows(selected_x, selected_y)),
                              "status": "TRAIN_DESCRIPTIVE_FITTED_PROJECTIONS"}
                    for names, features, scores, block in [
                            (NUMERIC, x_train, xs[:, index], "coordinate"),
                            (encoder.get_feature_names_out(), c_train, ys[:, index], "category_onehot")]:
                        if region == "Overall":
                            values = pearson_rows(features.T, scores)
                            loading_rows.extend({"block": block, "feature": name, "component": index + 1,
                                                 "train_correlational_loading": value}
                                                for name, value in zip(names, values))
                inference.append({"split": split, "region": region, "component": index + 1,
                                  "n": int(include.sum()), **result})
        scores = pd.DataFrame({"POI_ID": part.POI_ID.to_numpy(), "region": part.region.to_numpy()})
        for index in range(components):
            scores["x_component_" + str(index+1)] = xs[:, index]
            scores["category_component_" + str(index+1)] = ys[:, index]
        scores.to_csv(output / ("cca_scores_" + split + ".csv"), index=False)
    pd.DataFrame(rows).to_csv(output / "cca_correlations.csv", index=False)
    adjust_pvalues(pd.DataFrame(inference)).to_csv(output / "cca_inference_by_region.csv", index=False)
    pd.DataFrame(loading_rows).to_csv(output / "cca_feature_loadings.csv", index=False)
    pd.DataFrame(basis, index=encoder.get_feature_names_out()).to_csv(output / "cca_category_svd_basis.csv")
    pd.Series(center, index=encoder.get_feature_names_out(), name="train_center").to_csv(output / "cca_category_center.csv")
    pd.DataFrame(model.x_rotations_, index=NUMERIC).to_csv(output / "cca_coordinate_rotations.csv")
    pd.DataFrame(model.y_rotations_).to_csv(output / "cca_category_rotations.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    for split, group in pd.DataFrame(rows).groupby("split"):
        ax.plot(group.component, group.correlation, "o-", label=split)
    ax.set_xlabel("Canonical component")
    ax.set_ylabel("Canonical correlation")
    ax.set_title(f"Clean CCA · train n={len(train):,}, validation n={len(validation):,}")
    ax.legend()
    save_figure(fig, figures, "cca_correlations")
    return {"welch_rows": len(numeric_tests), "chi2_rows": len(categorical_tests),
            "coordinate_correlation_rows": len(correlations), "cca_rows": len(rows),
            "cca_inference_rows": len(inference), "cca_loading_rows": len(loading_rows)}


def ward_clades(tree):
    leaves = {index: {region} for index, region in enumerate(REGIONS)}
    clades = []
    for index, node in enumerate(tree):
        regions = leaves[int(node[0])] | leaves[int(node[1])]
        leaves[index + len(REGIONS)] = regions
        clades.append(frozenset(regions))
    return clades


def centroid_bootstrap(x_train, train, reference, replicates, seed):
    rng = np.random.default_rng(seed)
    centroids = []
    for region in REGIONS:
        part = x_train[train.region.eq(region)]
        n = len(part)
        weights = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(replicates)])
        centroids.append((weights @ part) / n)
    counts = dict.fromkeys(reference, 0)
    for sample in np.stack(centroids, axis=1):
        clades = set(ward_clades(linkage(sample, method="ward", metric="euclidean")))
        for node in reference:
            counts[node] += node in clades
    return pd.DataFrame([{"clade_index": index + len(REGIONS), "regions": "|".join(sorted(node)),
                          "n_regions": len(node), "replicates": replicates, "matched": counts[node],
                          "support": counts[node] / replicates, "seed": seed}
                         for index, node in enumerate(reference)])


def embeddings(train, validation, config, output, figures):
    import umap
    transform = preprocessor(FEATURES)
    x_train = dense(transform.fit_transform(train))
    x_validation = dense(transform.transform(validation))
    selected = []
    rng = np.random.default_rng(config["seed"])
    for region in REGIONS:
        available = np.flatnonzero(train.region.eq(region))
        selected.extend(rng.choice(available, min(config["per_region"], len(available)), replace=False))
    selected = np.array(sorted(selected))
    sample = train.iloc[selected].copy()
    x_sample = x_train[selected]
    pd.DataFrame(x_sample, index=sample.POI_ID).to_csv(output / "embedding_transformed_train_sample.csv")
    pca_features = min(50, x_sample.shape[0] - 1, x_sample.shape[1])
    pca = PCA(n_components=pca_features, svd_solver="randomized", random_state=config["seed"])
    pca_values = pca.fit_transform(x_sample)
    perplexity = min(30, (len(sample)-1)/3)
    tsne = TSNE(n_components=2, random_state=config["seed"], learning_rate="auto",
                perplexity=perplexity, max_iter=config["tsne_iterations"], init="pca")
    reduced = tsne.fit_transform(pca_values)
    neighbors = min(config["umap_neighbors"], len(sample)-1)
    mapper = umap.UMAP(n_neighbors=neighbors, min_dist=.1, metric="euclidean",
                       random_state=config["seed"], transform_seed=config["seed"], n_jobs=1)
    umap_train = mapper.fit_transform(x_sample)
    umap_validation = mapper.transform(x_validation)
    for name, coordinates, part in [("tsne_train", reduced, sample),
                                    ("umap_train", umap_train, sample),
                                    ("umap_validation", umap_validation, validation)]:
        table = part[["POI_ID", "region", "split"]].reset_index(drop=True)
        table[["component_1", "component_2"]] = coordinates
        table.to_csv(output / (name + ".csv"), index=False)
        fig, ax = plt.subplots(figsize=(9, 7))
        for index, region in enumerate(REGIONS):
            group = table.loc[table.region.eq(region)]
            ax.scatter(group.component_1, group.component_2, s=5, label=region, color=plt.get_cmap("tab20")(index))
        ax.set_title(f"{name.replace('_', ' ')} · n={len(table):,}, seed={config['seed']}")
        ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1, 1))
        save_figure(fig, figures, name)
    fig, axes = plt.subplots(5, 4, figsize=(13, 12), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"UMAP by region · train n={len(sample):,} · validation n={len(validation):,} · seed={config['seed']}")
    for region, ax in zip(REGIONS, axes.flat):
        train_rows = umap_train[sample.region.eq(region)]
        val_rows = umap_validation[validation.region.eq(region)]
        ax.scatter(*train_rows.T, s=5, color="#254f76", alpha=.6, label="Train")
        ax.scatter(*val_rows.T, s=5, color="#f08e47", alpha=.6, label="Validation")
        ax.set_title(region, fontsize=9)
    for ax in list(axes.flat)[len(REGIONS):]:
        ax.set_axis_off()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[len(REGIONS)].legend(handles, labels, loc="center")
    fig.supxlabel("UMAP component 1")
    fig.supylabel("UMAP component 2")
    save_figure(fig, figures, "umap_regions")
    evaluation_ids = np.sort(rng.choice(len(sample), min(1000, len(sample)), replace=False))
    quality_rows = []
    neighbor_eval = min(15, (len(evaluation_ids) - 1) // 2)
    for name, coordinates in [("tsne", reduced), ("umap", umap_train)]:
        quality_rows.append({"embedding": name, "split": "train", "n": len(evaluation_ids),
                             "neighbors": neighbor_eval, "trustworthiness": trustworthiness(
                                 x_sample[evaluation_ids], coordinates[evaluation_ids], n_neighbors=neighbor_eval),
                             "silhouette_by_region": silhouette_score(
                                 coordinates[evaluation_ids], sample.region.iloc[evaluation_ids]),
                             "seed": config["seed"]})
    pd.DataFrame(quality_rows).to_csv(output / "embedding_quality.csv", index=False)
    sample[["POI_ID", "region"]].iloc[evaluation_ids].to_csv(output / "embedding_quality_ids.csv", index=False)
    centroids = np.array([x_train[train.region.eq(region)].mean(axis=0) for region in REGIONS])
    tree = linkage(centroids, method="ward", metric="euclidean")
    pd.DataFrame(centroids, index=REGIONS).to_csv(output / "region_centroids.csv")
    pd.DataFrame(tree, columns=["cluster_a", "cluster_b", "distance", "n_leaves"]).to_csv(output / "dendrogram_linkage.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    dendrogram(tree, labels=REGIONS, ax=ax, leaf_rotation=70)
    ax.set_ylabel("Ward distance in train-fitted feature space")
    ax.set_title(f"Train region centroids · n={len(train):,} · seed={config['seed'] + 1} for clade bootstrap")
    save_figure(fig, figures, "region_dendrogram")
    support = centroid_bootstrap(x_train, train, ward_clades(tree),
                                 config["dendrogram_bootstrap"], config["seed"] + 1)
    support.to_csv(output / "dendrogram_clade_bootstrap.csv", index=False)
    write_json(output / "embedding_parameters.json", {
        "random_seed": config["seed"], "train_fitted_preprocessing": True, "train_sample_rows": len(sample),
        "tsne": {"pca_features": pca_features, "pca_solver": "randomized", "perplexity": perplexity,
                 "learning_rate": tsne.learning_rate_, "learning_rate_rule": "auto", "max_iter": config["tsne_iterations"],
                 "init": "pca", "metric": tsne.metric},
        "umap": {"neighbors": neighbors, "min_dist": .1, "metric": "euclidean", "n_jobs": 1,
                 "transform_seed": config["seed"]},
        "dendrogram": {"metric": "euclidean", "linkage": "ward", "train_centroid_count": len(REGIONS),
                       "bootstrap_replicates": config["dendrogram_bootstrap"], "bootstrap_seed": config["seed"] + 1},
    })
    return {"tsne_train_rows": len(sample), "umap_train_rows": len(sample),
            "umap_validation_rows": len(validation), "dendrogram_leaves": len(centroids)}


def run(contract_path, config_path, output, stage):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tables, figures = output / "tables", output / "figures"
    tables.mkdir()
    figures.mkdir()
    train, validation, hashes = load_inputs(contract_path)
    config = read_config(config_path)
    contract = read_config(contract_path)
    counts = {}
    if stage in ["all", "tableone"]:
        counts = table_one(train, validation, tables)
        allocation = pd.DataFrame({"source_available": contract["source_counts_by_region"],
                                   "sample_rows": contract["sample_rows_by_region"],
                                   **contract["split_rows_by_region"]})
        allocation.insert(1, "target_sample_rows", contract["rows_per_region"])
        allocation.to_csv(tables / "regional_sample_allocation.csv", index_label="region")
        counts.update(descriptive_figures(train, validation, allocation, tables, figures))
    if stage in ["all", "distribution"]:
        counts.update(distribution(train, validation, tables, figures))
    if stage in ["all", "statistics"]:
        counts.update(association(train, validation, config["statistics"], tables, figures))
    if stage in ["all", "embedding"]:
        counts.update(embeddings(train, validation, config["embedding"], tables, figures))
    write_json(output / "metadata.json", provenance({"stage": stage, "input_sha256": hashes,
                "config_sha256": digest(config_path), "data_contract_sha256": digest(contract_path),
                "counts": counts, "table_count": len(list(tables.iterdir())),
                "figure_count": len(list(figures.glob("*.png")))}))
    write_json(output / "metrics.json", counts)
    write_config_snapshot(output, config)
    descriptions = {
        "tableone": "정상 train·validation 및 두 split 합계의 전체·17지역 수치와 업종 분포를 집계했다. "
                    "결측은 원천 빈 문자열이며 업종 비율은 전체와 비결측 분모를 함께 제시한다. "
                    "표본 SD는 ddof=1이다. 표본 전체가 한 건인 경우 TableOne 표시 0과 구분해 대조표에 남겼다.",
        "distribution": "같은 축 범위와 histogram bin으로 train·validation의 X/Y를 비교했다.",
        "embedding": "전처리는 train 전체, t-SNE와 UMAP은 같은 train 표본에서 적합했다. "
                     "Validation은 UMAP에서 transform했고 dendrogram은 17개 train 지역 중심의 Ward linkage를 사용했다.",
        "statistics": "Train 지역 대 나머지 검정은 Welch 및 Pearson chi-square 검정을 사용했다. "
                      "업종 결측은 해당 교차표에서 제외했고 BH-FDR은 수치와 업종 검정에 각각 적용했다. "
                      "희소 셀의 chi-square p-value는 탐색적이다. "
                      "Hedges g는 정규 근사 구간, Cramér’s V는 OvR 두 집단 안에서 각각 재표집한 구간을 제시한다. "
                      "CCA 적합은 train에서 수행했다. Validation 전체·지역별 고정 투영 점수에 permutation 검정, "
                      "POI 짝 bootstrap 구간, 해당 family BH-FDR을 적용했다.",
    }
    methods = "\n\n".join(value for name, value in descriptions.items() if stage in ("all", name))
    capped = [f"{region} {available:,}건" for region, available in contract["source_counts_by_region"].items()
              if available < contract["rows_per_region"]]
    if stage in ("all", "tableone") and capped:
        methods += (f"\n\n지역당 목표 {contract['rows_per_region']:,}건보다 원천 수가 적었던 지역은 "
                    f"{', '.join(capped)}이다. 해당 지역은 가용 표본을 비복원으로 사용했고, "
                    "부족분은 가용 지역에 최대한 균등하게 배분했다. 실제 지역·분할별 수는 "
                    "tables/regional_sample_allocation.csv에 있다.")
    counts_text = "\n".join(f"- {name} = {count:,}" for name, count in sorted(counts.items()))
    (output / "report.md").write_text("# 정상 기술분석 생성 결과\n\n상태는 독립 검수 대기다.\n\n"
        + methods + "\n\n" + counts_text + "\n\n공식 CRS 및 의미적 결측 체계는 검증되지 않았다. "
        "과거 원천 모집단과 중복될 수 있다.\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-contract", required=True)
    parser.add_argument("--config", default=str(BASE / "config.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", choices=["all", "tableone", "distribution", "statistics", "embedding"], default="all")
    parser.add_argument("--cleanup-cleared", action="store_true", required=True)
    args = parser.parse_args()
    run(args.data_contract, args.config, args.output, args.stage)


if __name__ == "__main__":
    main()
