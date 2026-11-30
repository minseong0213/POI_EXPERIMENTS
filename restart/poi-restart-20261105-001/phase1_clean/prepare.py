# 원천 CSV에서 새 지역 균형 표본과 분할을 만들고 train·validation 피처만 내보낸다.
"""Fresh reservoir sampling without consulting previous samples or results."""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

from common import FEATURES, REGIONS, digest, provenance, write_config_snapshot, write_json

SOURCE_COLUMNS = ["POI_ID", "POI_NM", "BRNO", "SGG_CD", "ROAD_NM_ADDR", "LOTNO_ADDR",
                  "ASORT_LCLASDC", "ASORT_MLSFCDC", "ASORT_SDASDC", "X_COORD", "Y_COORD",
                  "ROAD_NM_CD", "LOTNO_CD", "SGG_CD_PREFIX", "region"]


class HashingReader(io.RawIOBase):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.hasher = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        size = self.source.readinto(buffer)
        if size:
            self.hasher.update(memoryview(buffer)[:size])
        return size


def source_rows(path):
    source = Path(path).open("rb", buffering=0)
    wrapped = HashingReader(source)
    text = io.TextIOWrapper(io.BufferedReader(wrapped), encoding="utf-8-sig", newline="")
    reader = csv.DictReader(text)
    if reader.fieldnames != SOURCE_COLUMNS:
        text.close()
        source.close()
        raise ValueError("Source schema differs from the inspected header")
    return source, text, wrapped, reader


def regional_panel_sizes(source_counts, target):
    """Use available region records and water-fill the shortfall one POI at a time."""
    allocation = {region: min(target, source_counts[region]) for region in REGIONS}
    deficit = target * len(REGIONS) - sum(allocation.values())
    if sum(source_counts.values()) < target * len(REGIONS) or any(source_counts[r] < 10 for r in REGIONS):
        raise ValueError("Source cannot supply the panel size or every region in all three splits")
    for _ in range(deficit):
        eligible = (region for region in REGIONS if allocation[region] < source_counts[region])
        recipient = min(eligible, key=lambda region: (allocation[region], region))
        allocation[recipient] += 1
    return allocation


def largest_remainder(region_sizes, numerator, denominator, target):
    rounded = {region: size * numerator // denominator for region, size in region_sizes.items()}
    by_fraction = sorted(REGIONS, key=lambda region: (-(region_sizes[region] * numerator % denominator), region))
    for region in by_fraction[:target - sum(rounded.values())]:
        rounded[region] += 1
    if sum(rounded.values()) != target:
        raise ValueError("Largest-remainder allocation cannot meet the requested split total")
    return rounded


def split_sizes(panel_sizes):
    panel_total = sum(panel_sizes.values())
    training = largest_remainder(panel_sizes, 7, 10, panel_total * 7 // 10)
    remaining = {region: panel_sizes[region] - training[region] for region in REGIONS}
    validation = largest_remainder(remaining, 1, 3, panel_total // 10)
    splits = {"train": training, "validation": validation,
              "test": {region: remaining[region] - validation[region] for region in REGIONS}}
    if any(not all(counts.values()) for counts in splits.values()):
        raise ValueError("Every split must contain every region")
    return splits


def prepare(source_path, output, sample_seed=20261126, split_seed=20261127, per_region=2000):
    output = Path(output)
    if per_region < 10 or per_region % 10:
        raise ValueError("per_region must be divisible by 10 for exact 70/10/20 splits")
    output.mkdir(parents=True, exist_ok=False)
    sequences = np.random.SeedSequence(sample_seed).spawn(len(REGIONS))
    generators = {region: np.random.default_rng(sequence) for region, sequence in zip(REGIONS, sequences)}
    selected = {region: [] for region in REGIONS}
    counts = {region: 0 for region in REGIONS}
    reservoir_cap = per_region * len(REGIONS)
    seen = set()
    source, text, wrapped, reader = source_rows(source_path)
    try:
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed CSV record")
            identifier, region = row["POI_ID"], row["region"]
            if not identifier or identifier in seen:
                raise ValueError("Empty or duplicate source POI_ID")
            if region not in selected:
                raise ValueError("Unknown or empty region label")
            seen.add(identifier)
            counts[region] += 1
            if len(selected[region]) < reservoir_cap:
                selected[region].append(identifier)
            else:
                position = int(generators[region].integers(counts[region]))
                if position < reservoir_cap:
                    selected[region][position] = identifier
        source_hash = wrapped.hasher.hexdigest()
    finally:
        text.close()
        source.close()
    panel_sizes = regional_panel_sizes(counts, per_region)
    split_allocation = split_sizes(panel_sizes)
    membership = {}
    rng = np.random.default_rng(split_seed)
    manifest_path = output / "split_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["POI_ID", "region", "split"])
        for region in REGIONS:
            reservoir = selected[region]
            positions = generators[region].choice(len(reservoir), panel_sizes[region], replace=False)
            identifiers = np.array(sorted(reservoir[position] for position in positions), dtype=object)
            rng.shuffle(identifiers)
            n_train = split_allocation["train"][region]
            n_validation = split_allocation["validation"][region]
            for index, identifier in enumerate(identifiers):
                split = "train" if index < n_train else "validation" if index < n_train+n_validation else "test"
                membership[identifier] = (region, split)
                writer.writerow([identifier, region, split])
    # The second scan accesses feature fields only for train and validation IDs.
    handles = {split: (output / (split + ".csv")).open("w", encoding="utf-8", newline="")
               for split in ["train", "validation"]}
    writers = {split: csv.writer(handle) for split, handle in handles.items()}
    for writer in writers.values():
        writer.writerow(["POI_ID", "region", "split"] + FEATURES)
    exported = {"train": 0, "validation": 0}
    source, text, wrapped, reader = source_rows(source_path)
    try:
        for row in reader:
            selected_row = membership.get(row["POI_ID"])
            if selected_row is None or selected_row[1] == "test":
                continue
            region, split = selected_row
            if row["region"] != region:
                raise ValueError("Source label changed between scans")
            writers[split].writerow([row["POI_ID"], region, split] + [row[column] for column in FEATURES])
            exported[split] += 1
        second_hash = wrapped.hasher.hexdigest()
    finally:
        text.close()
        source.close()
        for handle in handles.values():
            handle.close()
    if second_hash != source_hash:
        raise ValueError("Source changed between sampling and export scans")
    expected = {split: sum(split_allocation[split].values()) for split in ["train", "validation"]}
    if exported != expected:
        raise ValueError("Exported split cardinality differs")
    contract = {"features": FEATURES, "regions": REGIONS, "sample_seed": sample_seed,
                "split_seed": split_seed, "rows_per_region": per_region,
                "sample_rows_by_region": panel_sizes, "split_rows_by_region": split_allocation,
                "source_sha256": source_hash, "source_rows": sum(counts.values()),
                "source_counts_by_region": counts,
                "split_manifest_sha256": digest(manifest_path),
                "inputs": {split: {"path": split + ".csv", "rows": count,
                                   "sha256": digest(output / (split + ".csv"))}
                           for split, count in exported.items()},
                "test": {"rows": sum(split_allocation["test"].values()), "features_exported": False,
                         "independent_unexposed_status": "NOT_PROVEN"},
                "sampling": "uniform reservoir then uniform subsampling without replacement within each source region",
                "regional_allocation": "cap at availability then one row at a time to the least allocated eligible region; lexicographic ties",
                "split_allocation": "Hamilton apportionment for regional train using 7/10, then validation using 1/3 of remaining; test is remaining; lexicographic ties",
                "missing_policy": "Only exact-empty strings are declared missing; labels and IDs must be nonempty",
                "selection_feature_policy": "Sampling and splitting use only POI_ID, region and fixed seeds",
                "source_scan_disclosure": "Both scans CSV-decode all raw records; only train/validation feature fields are exported. No previous sample or result is consulted."}
    write_json(output / "data_contract.json", contract)
    write_json(output / "metadata.json", provenance({"stage": "fresh_sample_and_split", "contract": contract}))
    write_config_snapshot(output, {"sample_seed": sample_seed, "split_seed": split_seed,
                                  "target_rows_per_region": per_region, "split_ratios": [.7, .1, .2],
                                  "sample_rows_by_region": panel_sizes, "split_rows_by_region": split_allocation})
    return contract


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-seed", type=int, default=20261126)
    parser.add_argument("--split-seed", type=int, default=20261127)
    parser.add_argument("--per-region", type=int, default=2000)
    parser.add_argument("--cleanup-cleared", action="store_true", required=True)
    args = parser.parse_args()
    prepare(args.source, args.output, args.sample_seed, args.split_seed, args.per_region)


if __name__ == "__main__":
    main()
