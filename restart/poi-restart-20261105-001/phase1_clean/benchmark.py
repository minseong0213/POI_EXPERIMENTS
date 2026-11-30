# 정상 지역분류의 모델별 학습·예측과 선택 후 피처 제거 실험을 fit 단위로 저장한다.
"""Run clean-only OvR jobs with immutable identities and per-job checkpoints."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd

from common import (ABLATIONS, BASE, CATEGORICAL, FEATURES, REGIONS, digest,
                    load_inputs, preprocessor, provenance, read_config, write_config_snapshot, write_json)
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

TABPFN_MODELS = ["tabpfn_v2_5", "tabpfn_v2_6", "tabpfn_v3"]


def estimator(name, params, seed):
    if name == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=seed, **params)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=seed, **params)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=seed, **params)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, verbosity=-1, **params)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_state=seed, verbose=False, allow_writing_files=False, **params)
    raise ValueError("Unknown tree model " + name)


def binary_metrics(truth, score, threshold):
    predicted = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    return {"precision": precision_score(truth, predicted, zero_division=0),
            "recall": recall_score(truth, predicted, zero_division=0),
            "f1": f1_score(truth, predicted, zero_division=0),
            "accuracy": accuracy_score(truth, predicted),
            "roc_auc": roc_auc_score(truth, score),
            "average_precision": average_precision_score(truth, score),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def validation_threshold(truth, score, grid):
    predicted = np.asarray(score)[:, None] >= np.asarray(grid)
    true_positives = (predicted & np.asarray(truth, dtype=bool)[:, None]).sum(axis=0)
    f1 = 2 * true_positives / (predicted.sum(axis=0) + np.count_nonzero(truth))
    best = min(np.flatnonzero(f1 == f1.max()), key=lambda index: (round(abs(grid[index] - .5), 10), grid[index]))
    return grid[best]


def tabular_transform(train, validation, features):
    """Fit categorical IDs on train only; reserve -1 for unseen validation codes."""
    train_values = np.empty((len(train), len(features)), dtype=np.float32)
    validation_values = np.empty((len(validation), len(features)), dtype=np.float32)
    categories = []
    maps = {}
    for index, column in enumerate(features):
        if column in CATEGORICAL:
            vocabulary = {value: code for code, value in enumerate(sorted(train.loc[train[column].ne(""), column].unique()))}
            maps[column] = vocabulary
            categories.append(index)
            train_values[:, index] = train[column].map(vocabulary).to_numpy()
            validation_codes = validation[column].map(vocabulary).fillna(-1)
            validation_values[:, index] = validation_codes.where(validation[column].ne("")).to_numpy()
        else:
            train_values[:, index] = train[column].to_numpy()
            validation_values[:, index] = validation[column].to_numpy()
    return train_values, validation_values, categories, maps


def validate_job(directory, identity, expected_ids):
    stored = json.loads((directory / "metadata.json").read_text())
    if stored["identity"] != identity:
        raise ValueError("Job identity differs " + str(directory))
    for name, expected in stored["artifacts_sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError("Job artifact hash differs " + str(directory / name))
    predictions = pd.read_parquet(directory / "predictions.parquet")
    if predictions.POI_ID.tolist() != expected_ids * len(REGIONS):
        raise ValueError("Job validation ID order differs")
    return stored


def fit_job(directory, identity, train, validation, model_name, seed, variant, config, frozen_thresholds):
    features = ABLATIONS[variant]
    if directory.exists():
        return validate_job(directory, identity, validation.POI_ID.tolist())
    temporary = directory.with_name(directory.name + ".partial")
    temporary.mkdir(parents=True, exist_ok=True)
    staging_identity = temporary / "identity.json"
    if staging_identity.exists() and json.loads(staging_identity.read_text()) != identity:
        raise ValueError("Incomplete job has a different experiment identity " + str(temporary))
    write_json(staging_identity, identity)
    torch = None
    categorical_maps = None
    model_metadata = {}
    tick = time.perf_counter()
    if model_name in TABPFN_MODELS:
        import torch
        from tabpfn import TabPFNClassifier
        if not torch.cuda.is_available() and config["tabpfn"]["device"] == "cuda":
            raise RuntimeError("CUDA unavailable for requested TabPFN execution")
        checkpoint = config["tabpfn"]["checkpoints"].get(model_name)
        if not checkpoint or not Path(checkpoint["path"]).is_file():
            raise ValueError("Explicit official checkpoint path is required for " + model_name)
        if digest(checkpoint["path"]) != checkpoint["sha256"]:
            raise ValueError("Checkpoint hash differs")
        x_train, x_validation, categorical_indices, categorical_maps = tabular_transform(
            train, validation, features)
        if importlib.metadata.version("tabpfn") != config["tabpfn"]["api_version"]:
            raise ValueError("TabPFN API version differs from the frozen config")
        model = TabPFNClassifier(
            model_path=checkpoint["path"], device=config["tabpfn"]["device"],
            n_estimators=config["tabpfn"]["n_estimators"], random_state=seed,
            categorical_features_indices=categorical_indices,
            ignore_pretraining_limits=False,
            balance_probabilities=config["tabpfn"]["balance_probabilities"],
        )
        model_metadata = {"checkpoint": checkpoint, "tabpfn": importlib.metadata.version("tabpfn"),
                          "torch": torch.__version__, "cuda": torch.version.cuda,
                          "device": config["tabpfn"]["device"], "n_estimators": config["tabpfn"]["n_estimators"],
                          "categorical_indices": categorical_indices, "ignore_pretraining_limits": False,
                          "balance_probabilities": config["tabpfn"]["balance_probabilities"],
                          "weight_strategy": "train class-frequency correction of probability (fit has no sample_weight)"}
        if torch.cuda.is_available():
            model_metadata["gpu"] = torch.cuda.get_device_name()
            model_metadata["instance_id"] = os.getenv("POI_GPU_INSTANCE_ID") or os.getenv("CONTAINER_ID")
    else:
        transform = preprocessor(features)
        x_train = transform.fit_transform(train[features])
        x_validation = transform.transform(validation[features])
        model = estimator(model_name, config["models"][model_name], seed)
        model_metadata = {"weight_strategy": "inverse train-only class frequency in model.fit(sample_weight)",
                          "parameters": config["models"][model_name]}
    preprocessing_seconds = time.perf_counter() - tick
    records = []
    predictions = []
    resume = temporary / "fits"
    resume.mkdir(exist_ok=True)
    for region in REGIONS:
        truth = validation.region.eq(region).to_numpy(dtype=np.int64)
        fit_predictions = resume / (region + ".parquet")
        fit_metrics = resume / (region + ".json")
        if fit_metrics.exists():
            saved = json.loads(fit_metrics.read_text())
            if digest(fit_predictions) != saved["prediction_sha256"]:
                raise ValueError("Fit checkpoint hash differs " + region)
            restored = pd.read_parquet(fit_predictions)
            if restored.POI_ID.tolist() != validation.POI_ID.tolist() or not np.array_equal(restored.y_true, truth):
                raise ValueError("Fit checkpoint validation rows differ " + region)
            records.append(saved["metrics"])
            predictions.append(restored)
            continue
        truth_train = train.region.eq(region).to_numpy(dtype=np.int64)
        if len(np.unique(truth_train)) != 2 or len(np.unique(truth)) != 2:
            raise ValueError("Region has one-class split " + region)
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        counts = np.bincount(truth_train, minlength=2)
        weights = len(truth_train) / (2 * counts)
        if model_name in TABPFN_MODELS:
            model.fit(x_train, truth_train)
        else:
            model.fit(x_train, truth_train, sample_weight=weights[truth_train])
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        fit_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        positive_index = list(model.classes_).index(1)
        score = model.predict_proba(x_validation)[:, positive_index]
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        predict_seconds = time.perf_counter() - tick
        if not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
            raise ValueError("Invalid positive probability")
        threshold = (frozen_thresholds[str(seed)][region] if variant != "full"
                     else validation_threshold(truth, score, config["validation_thresholds"]))
        values = binary_metrics(truth, score, threshold)
        record = {"model": model_name, "seed": seed, "region": region,
                        "variant": variant, "condition": "clean", "split": "validation",
                        "threshold": threshold, "train_negative": int(counts[0]), "train_positive": int(counts[1]),
                        "train_negative_inverse_frequency": float(weights[0]),
                        "train_positive_inverse_frequency": float(weights[1]),
                        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                        "preprocessing_seconds": preprocessing_seconds,
                        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated())
                        if torch is not None and torch.cuda.is_available() else 0,
                        **{key: float(value) for key, value in values.items()}}
        prediction = pd.DataFrame({
            "POI_ID": validation.POI_ID.to_numpy(), "target_region": region,
            "model": model_name, "seed": seed, "variant": variant,
            "condition": "clean", "split": "validation", "y_true": truth, "threshold": threshold,
            "y_score": score, "y_pred": (score >= threshold).astype(int),
        })
        prediction.to_parquet(fit_predictions, index=False)
        write_json(fit_metrics, {"metrics": record, "prediction_sha256": digest(fit_predictions)})
        records.append(record)
        predictions.append(prediction)
        print("fit", model_name, seed, variant, region, flush=True)
    pd.DataFrame(records).to_csv(temporary / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(temporary / "predictions.parquet", index=False)
    if categorical_maps is not None:
        write_json(temporary / "categorical_maps.json", categorical_maps)
    artifacts = {p.name: digest(p) for p in temporary.iterdir() if p.is_file()}
    result = {"identity": identity, "features": features, "region_count": len(REGIONS),
              "metric_rows": len(records), "prediction_rows": len(validation) * len(REGIONS),
              "model_metadata": model_metadata, "environment": provenance(),
              "artifacts_sha256": artifacts}
    write_json(temporary / "metadata.json", result)
    temporary.rename(directory)
    return result


def run(config_path, contract_path, output, models, mode="baseline", selection_path=None):
    config = read_config(config_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Loading happens only after the caller has explicitly cleared cleanup.
        train, validation, hashes = load_inputs(contract_path)
        source_files = [BASE / name for name in ("benchmark.py", "common.py")]
        identity = {"config_sha256": digest(config_path), "input_sha256": hashes,
                    "data_contract_sha256": digest(contract_path),
                    "source_sha256": {p.name: digest(p) for p in source_files}}
        identity_path = output / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError("Cannot resume with different config, source or inputs")
        write_json(identity_path, identity)
        frozen_thresholds = None
        if mode == "ablation":
            from summarize import verify_selection
            selection = json.loads(Path(selection_path).read_text())
            verify_selection(selection, output, config, train, validation)
            models = [selection["selected_model"]]
            frozen_thresholds = selection["thresholds"]
            variants = list(ABLATIONS)
        else:
            variants = ["full"]
        unknown = set(models) - set(config["models"]) - set(TABPFN_MODELS)
        if unknown:
            raise ValueError("Unknown models " + str(unknown))
        # Keep relative paths in the frozen config so it can run from a different host.
        write_config_snapshot(output, config)
        for checkpoint in config["tabpfn"]["checkpoints"].values():
            relative = checkpoint["path"]
            checkpoint["configured_path"] = relative
            checkpoint["path"] = str((Path(config_path).resolve().parent / relative).resolve())
        for name in models:
            for variant in variants:
                for seed in config["seeds"]:
                    directory = output / "jobs" / name / variant / str(seed)
                    fit_job(directory, identity, train, validation, name, seed, variant, config, frozen_thresholds)
        write_json(output / ("metadata_" + mode + ".json"), provenance({"run_identity": identity,
                   "requested_models": models, "mode": mode, "seeds": config["seeds"],
                   "validation_thresholds": config["validation_thresholds"]}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "config.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-contract", required=True)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--mode", choices=["baseline", "ablation"], default="baseline")
    parser.add_argument("--selection")
    parser.add_argument("--cleanup-cleared", action="store_true", required=True)
    args = parser.parse_args()
    models = args.models or list(read_config(args.config)["models"])
    if args.mode == "ablation" and not args.selection:
        parser.error("--selection is required for ablation")
    run(args.config, args.data_contract, args.output, models, args.mode, args.selection)


if __name__ == "__main__":
    main()
