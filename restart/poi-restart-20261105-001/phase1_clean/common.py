# 정상 POI 재실험의 승인 입력 검증, train 전처리와 공통 산출물 저장을 담당한다.
"""Shared clean-only data contract and reproducible artifact helpers."""
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent
NUMERIC = ["X_COORD", "Y_COORD"]
CATEGORICAL = ["ASORT_LCLASDC", "ASORT_MLSFCDC", "ASORT_SDASDC"]
FEATURES = NUMERIC + CATEGORICAL
REGIONS = sorted(["Busan", "Chungbuk", "Chungnam", "Daegu", "Daejeon", "Gangwon",
                  "Gwangju", "Gyeongbuk", "Gyeonggi", "Gyeongnam", "Incheon", "Jeju",
                  "Jeonbuk", "Jeonnam", "Sejong", "Seoul", "Ulsan"])
ABLATIONS = {
    "full": FEATURES,
    "drop_x": [f for f in FEATURES if f != "X_COORD"],
    "drop_y": [f for f in FEATURES if f != "Y_COORD"],
    "drop_large": [f for f in FEATURES if f != "ASORT_LCLASDC"],
    "drop_middle": [f for f in FEATURES if f != "ASORT_MLSFCDC"],
    "drop_small": [f for f in FEATURES if f != "ASORT_SDASDC"],
    "coordinates_only": NUMERIC,
    "categories_only": CATEGORICAL,
}
METRICS = ["precision", "recall", "f1", "accuracy", "roc_auc", "average_precision"]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_config(path):
    return json.loads(Path(path).read_text())


def load_inputs(contract_path):
    contract_path = Path(contract_path).resolve()
    contract = read_config(contract_path)
    if contract["features"] != FEATURES or sorted(contract["regions"]) != REGIONS:
        raise ValueError("Contract feature or region schema differs")
    frames = {}
    hashes = {}
    paths = []
    if set(contract["inputs"]) != {"train", "validation"} or contract["test"]["features_exported"] is not False:
        raise ValueError("Contract must expose only train and validation features")
    manifest_path = contract_path.parent / "split_manifest.csv"
    if digest(manifest_path) != contract["split_manifest_sha256"]:
        raise ValueError("Unapproved split manifest identity")
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    if (list(manifest.columns) != ["POI_ID", "region", "split"] or manifest.POI_ID.duplicated().any()
            or manifest.POI_ID.eq("").any() or set(manifest.split) != {"train", "validation", "test"}):
        raise ValueError("Split manifest is not an ID-only disjoint three-way allocation")
    for split, counts in contract["split_rows_by_region"].items():
        observed = manifest.loc[manifest.split.eq(split)].groupby("region").size().to_dict()
        if observed != counts:
            raise ValueError("Unapproved regional split manifest counts " + split)
    for split in ["train", "validation"]:
        spec = contract["inputs"][split]
        path = (contract_path.parent / spec["path"]).resolve()
        if path != contract_path.parent / (split + ".csv"):
            raise ValueError("Contract points outside its physical analysis inputs")
        paths.append(path)
        raw = path.read_bytes()
        actual_hash = hashlib.sha256(raw).hexdigest()
        if actual_hash != spec["sha256"]:
            raise ValueError("Unapproved input identity " + str(path))
        frame = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
        expected_columns = ["POI_ID", "region", "split"] + FEATURES
        if list(frame.columns) != expected_columns or len(frame) != spec["rows"]:
            raise ValueError("Input columns or cardinality differ " + split)
        if not frame["split"].eq(split).all() or sorted(frame.region.unique()) != REGIONS:
            raise ValueError("Input split or region mismatch " + split)
        expected_region_rows = contract["split_rows_by_region"][split]
        if frame.groupby("region").size().to_dict() != expected_region_rows:
            raise ValueError("Region allocation differs " + split)
        if frame.POI_ID.eq("").any() or frame.POI_ID.duplicated().any():
            raise ValueError("Empty or duplicate POI_ID " + split)
        approved = manifest.loc[manifest.split.eq(split)].sort_values("POI_ID").reset_index(drop=True)
        observed = frame[["POI_ID", "region", "split"]].sort_values("POI_ID").reset_index(drop=True)
        if not observed.equals(approved):
            raise ValueError("Input POI IDs or regions differ from their manifest membership " + split)
        for column in NUMERIC:
            frame[column] = pd.to_numeric(frame[column].replace("", np.nan), errors="raise")
            if np.isinf(frame[column]).any():
                raise ValueError("Infinite numeric input")
        hashes[split] = actual_hash
        frames[split] = frame
    if paths[0] == paths[1] or set(frames["train"].POI_ID) & set(frames["validation"].POI_ID):
        raise ValueError("POI_ID overlap across train and validation")
    return frames["train"], frames["validation"], hashes


def preprocessor(features):
    numerical = [name for name in NUMERIC if name in features]
    categorical = [name for name in CATEGORICAL if name in features]
    transformers = []
    if numerical:
        transformers.append(("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numerical))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("missing", FunctionTransformer(declare_category_missing, feature_names_out="one-to-one")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    return ColumnTransformer(transformers, sparse_threshold=0.3)


def declare_category_missing(values):
    return values.replace("", np.nan)


def dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def provenance(extra=None):
    packages = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "umap-learn",
                "xgboost", "lightgbm", "catboost", "pyarrow", "tableone", "statsmodels", "openpyxl",
                "torch", "tabpfn", "PyYAML"]
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    result = {
        "status": "PENDING_FRESH_INDEPENDENT_REVIEW",
        "python": platform.python_version(), "packages": versions,
        "python_executable": sys.executable, "argv": sys.argv,
        "source_sha256": {p.name: digest(p) for p in BASE.glob("*.py")},
        "features": FEATURES, "region_count": 17,
        "limitations": ["CRS_NOT_PROVEN", "MISSING_SEMANTICS_PARTIAL",
                        "HISTORIC_TEST_EXPOSURE_FAIL_NOT_RESTORED", "PREVIOUS_SOURCE_POPULATION_MAY_OVERLAP"],
    }
    queries = {"git_commit": ["rev-parse", "HEAD"], "git_dirty": ["status", "--porcelain"]}
    for key, command in queries.items():
        try:
            observed = subprocess.check_output(["git", "-C", str(ROOT), *command], text=True, stderr=subprocess.DEVNULL).strip()
            result[key] = bool(observed) if key == "git_dirty" else observed
        except (OSError, subprocess.CalledProcessError):
            result[key] = None
    if extra:
        result.update(extra)
    return result


def write_config_snapshot(directory, config):
    import yaml
    write_json(Path(directory) / "config.json", config)
    (Path(directory) / "config.yaml").write_text(
        "# 이 단계 실행에 고정한 설정과 의존성을 기록한다.\n"
        + yaml.safe_dump(config, allow_unicode=True, sort_keys=False))


def save_figure(figure, output, name):
    import matplotlib.pyplot as plt
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / (name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)
