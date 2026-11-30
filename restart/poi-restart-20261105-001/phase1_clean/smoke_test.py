# 과거 데이터와 산출물 없이 합성 POI로 새 정상 분석 파이프라인을 재현 검사한다.
"""Exercise the clean producer and safe failure paths on generated POI records."""
import argparse
import csv
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd

from benchmark import run as run_fits, tabular_transform, validation_threshold
from audit import run as run_audit
from common import BASE, CATEGORICAL, FEATURES, REGIONS, digest, load_inputs, read_config, write_json
from descriptive import run as run_descriptive
from prepare import SOURCE_COLUMNS, prepare
from summarize import ranking_table, run as run_summary


def generate_source(output):
    rng = np.random.default_rng(314)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        for index, region in enumerate(REGIONS):
            for number in range(19 if region == "Sejong" else 30):
                row = dict.fromkeys(SOURCE_COLUMNS, "synthetic")
                row.update(POI_ID=f"{index:03d}-{number:03d}", region=region,
                           X_COORD="" if number % 8 == 0 else str(index * 40 + rng.normal()),
                           Y_COORD="" if index == 4 and number > 0 else str(index * 20 + rng.normal()),
                           ASORT_LCLASDC=["", "None", "03"][number % 3],
                           ASORT_MLSFCDC=f"{index % 5:02d}",
                           ASORT_SDASDC=f"{(index + number ** 2) % 13:04d}")
                writer.writerow(row)


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source = output / "synthetic_source.csv"
    prepare_path = output / "prepared"
    generate_source(source)
    contract = prepare(source, prepare_path, per_region=20)
    contract_path = prepare_path / "data_contract.json"
    if contract["source_sha256"] != digest(source) or (prepare_path / "test.csv").exists():
        raise AssertionError("Source provenance or test-feature isolation differs")
    train, validation, _ = load_inputs(contract_path)
    assert len(train) == 238 and len(validation) == 34
    quotas = contract["sample_rows_by_region"]
    assert quotas["Sejong"] == 19 and quotas["Busan"] == 21 and sum(quotas.values()) == 340
    manifest = pd.read_csv(prepare_path / "split_manifest.csv", dtype=str)
    assert manifest.groupby("split").size().to_dict() == {"train": 238, "validation": 34, "test": 68}
    feature = CATEGORICAL[0]
    altered = validation.copy()
    altered.loc[altered.index[0], feature] = "NEW_CATEGORY"
    _, matrix, indices, vocabularies = tabular_transform(train, altered, FEATURES)
    assert indices == [2, 3, 4] and matrix[0, 2] == -1
    assert "NEW_CATEGORY" not in vocabularies[feature] and "03" in vocabularies[feature]
    assert "" not in vocabularies[feature]
    assert np.isnan(matrix[altered[feature].eq("").to_numpy(), 2]).all()
    config = read_config(BASE / "config.json")
    assert validation_threshold([1, 0], [.30, .10], config["validation_thresholds"]) == .30
    ranking_inputs = pd.DataFrame([
        {"model": name, "f1": value, "predict_seconds": seconds, "average_precision": .8, "roc_auc": .8,
         "accuracy": .8, "precision": .8, "recall": .8}
        for name, value, seconds in [("fast_outside", .894, .01), ("fast_inside", .896, .02), ("max_f1", .900, .20)]
    ])
    assert ranking_table(ranking_inputs, config).model.iloc[0] == "fast_inside"
    for name, key in [("catboost", "iterations"), ("xgboost", "n_estimators"),
                      ("lightgbm", "n_estimators"), ("random_forest", "n_estimators")]:
        config["models"][name][key] = 4
    config["embedding"].update({"per_region": 6, "tsne_iterations": 350, "umap_neighbors": 10})
    config["bootstrap_replicates"] = 2000
    config["tabpfn"].update({"device": "cpu", "n_estimators": 1})
    for checkpoint in config["tabpfn"]["checkpoints"].values():
        checkpoint["path"] = str(BASE / checkpoint["path"])
    config_path = output / "synthetic_config.json"
    write_json(config_path, config)
    for stage in ["tableone", "distribution", "embedding", "statistics"]:
        run_descriptive(contract_path, config_path, output / stage, stage)
    jobs = output / "jobs_store"
    models = list(config["models"])
    run_fits(config_path, contract_path, jobs, models)
    run_fits(config_path, contract_path, jobs, models[:1])
    run_summary(config_path, contract_path, jobs, output / "baseline", "baseline")
    metrics = read_config(output / "baseline" / "metrics.json")
    assert metrics["status"] == "PARTIAL" and metrics["metric_rows"] == 255
    assert metrics["prediction_rows"] == 255 * len(validation) and len(metrics["missing_jobs"]) == 9
    assert not (output / "baseline" / "selection.json").exists()
    args = SimpleNamespace(synthetic=True, config=config_path, data_contract=contract_path,
                           tableone=output / "tableone", distribution=output / "distribution",
                           embedding=output / "embedding", statistics=output / "statistics",
                           jobs=jobs, baseline=output / "baseline", ablation=None,
                           output=output / "audit_tree_baseline.json")
    assert not run_audit(args)
    verdicts = {row["requirement"]: row["verdict"] for row in read_config(args.output)["verdicts"]}
    assert verdicts == {"split": "PASS", "02_tableone": "PASS", "03_distribution": "PASS",
                        "04_embedding": "PASS", "05_statistics": "PASS", "06_baseline": "PARTIAL",
                        "07_ablation": "NOT_RUN"}, verdicts
    contaminated = output / "tampered"
    shutil.copytree(prepare_path, contaminated)
    with (contaminated / "validation.csv").open("a") as stream:
        stream.write("\n")
    try:
        load_inputs(contaminated / "data_contract.json")
    except ValueError as error:
        assert "Unapproved input identity" in str(error)
    else:
        raise AssertionError("A changed input passed the data contract")
    manifest_tampered = output / "manifest_tampered"
    shutil.copytree(prepare_path, manifest_tampered)
    with (manifest_tampered / "split_manifest.csv").open("a") as stream:
        stream.write("\n")
    try:
        load_inputs(manifest_tampered / "data_contract.json")
    except ValueError as error:
        assert "Unapproved split manifest identity" in str(error)
    else:
        raise AssertionError("A changed manifest passed the data contract")
    print("Synthetic descriptive stages and five tree baselines verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    run(parser.parse_args().output)
