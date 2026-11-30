# 과거 POI 작업 파일과 기존 R2 결과를 legacy로 백업하고 삭제 전 일치 여부를 검증한다.
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "legacy" / "staging_20261126"
RECEIPTS = ROOT / "restart" / "archive_receipts_20261126"
BUCKET = "r2:ml-experiments/"
DEST = BUCKET + "legacy/poi/2026-11-26/"
RCLONE = ["rclone", "--config", "/home/mlops/gpu-orchestrator/secrets/rclone.conf",
          "--contimeout", "10s", "--timeout", "90s", "--retries", "2"]
REMOTE_SOURCES = {
    "r2_results": "results/poi/",
    "r2_generated_subset": "datasets/poi/subsets/poi_34k_seed42_v1/",
    "r2_representative_archive": "archive/poi-restart-20261105/",
}
OLD_TOP_LEVEL = ("new", "reports", "configs", "src", "scripts", "tests", "vendor",
                 "experiments", "graphify-system", "artifacts", "build", ".pytest_cache",
                 "requirements.txt", "requirements.lock", "pyproject.toml", ".gitmodules", "README.md")
RESTART = Path("restart/poi-restart-20261105-001")
KEEP_DOCS = {"2026-09-15_full_robustness_experiment_plan.md", "independent_review_protocol.md"}
KEEP_DOCS.update(f"{num:02d}_{name}.md" for num, name in enumerate((
    "protocol", "attack_generation", "descriptive", "distribution", "embedding_clustering",
    "statistics", "region_models", "backbone_ablation", "proposed_model", "attack_detection",
    "filtered_region_classification", "full_coverage_robustness", "ensemble", "explainability",
    "robustness_analysis", "locked_test")))


def save(name, obj):
    path = RECEIPTS / name
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def run(args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def rc(args, **kwargs):
    return run(RCLONE + args, **kwargs)


def list_remote(remote):
    result = rc(["lsjson", remote, "--recursive", "--files-only", "--fast-list",
                 "--no-modtime", "--no-mimetype", "--hash-type", "MD5"], capture_output=True)
    rows = json.loads(result.stdout)
    listing = {row["Path"]: {"size": row["Size"], "md5": row.get("Hashes", {}).get("md5")} for row in rows}
    if len(listing) != len(rows) or any(not row["md5"] for row in listing.values()):
        raise RuntimeError(f"Missing hash or duplicate listing for {remote}")
    return listing


def stage_local():
    if (RECEIPTS / "local_move_plan.json").exists():
        raise RuntimeError("An existing move plan must be resumed by inspecting the retained paths")
    plan = {"unified": [Path("new")], "reviews": [Path("reports")], "workspace": []}
    plan["workspace"].extend(Path(name) for name in OLD_TOP_LEVEL if name not in {"new", "reports"})
    plan["workspace"].extend((Path("data/poi_34k_seed42"), Path("data/source/poi_adversarial_data_final.csv")))
    plan["workspace"].extend(path.relative_to(ROOT) for path in (ROOT / "restart").iterdir()
                            if path.name in {"inventory_20261105", "research_restart_20261105.md",
                                             "opus_literature_request_20261105.md", "opus_literature_result_20261105.json"})
    plan["workspace"].extend(path.relative_to(ROOT) for path in (ROOT / RESTART).iterdir() if path.name != "phase1_clean")
    plan["workspace"].extend(path.relative_to(ROOT) for path in (ROOT / "docs").iterdir() if path.name != "experiments")
    plan["workspace"].extend(path.relative_to(ROOT) for path in (ROOT / "docs" / "experiments").iterdir()
                            if path.name not in KEEP_DOCS)
    plan["previous_legacy"] = [path.relative_to(ROOT) for path in (ROOT / "legacy").iterdir() if path != STAGING]
    existing = {group: [str(path) for path in paths if os.path.lexists(ROOT / path)] for group, paths in plan.items()}
    if not existing["unified"] or not existing["workspace"] or not existing["previous_legacy"]:
        raise RuntimeError("Unexpected source directory state")
    save("local_move_plan.json", existing)
    for group, paths in existing.items():
        for path in paths:
            target = STAGING / group / path
            target.parent.mkdir(parents=True, exist_ok=True)
            (ROOT / path).rename(target)
    (ROOT / "reports" / "99_independent_review").mkdir(parents=True, exist_ok=True)
    return existing


def stage_reference_assets():
    plan = json.loads((RECEIPTS / "local_move_plan.json").read_text())
    if "reference_assets" in plan:
        raise RuntimeError("Reference assets are already in the move plan")
    source = ROOT / "resources"
    target = STAGING / "reference_assets" / "resources"
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)
    plan["reference_assets"] = ["resources"]
    save("local_move_plan.json", plan)


def hashfile(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def remote_checksum(remote):
    result = rc(["hashsum", "SHA256", remote, "--download"], capture_output=True, text=True)
    records = [line for line in result.stdout.splitlines() if line.strip()]
    if len(records) != 1:
        raise RuntimeError("Expected exactly one remote file hash")
    return records[0].split()[0].lower()


def package_local(group):
    stage = STAGING / group
    archive = STAGING / f"{group}.tar.gz"
    prefix = DEST + "local_workspace/"
    with (RECEIPTS / f"local_{group}.log").open("a", buffering=1) as log:
        if not archive.exists():
            pending = archive.with_suffix(".partial")
            run(["tar", "-I", "pigz -1 -p 2", "-cf", str(pending), "-C", str(stage), "."], stderr=log)
            pending.rename(archive)
        run(["tar", "-I", "pigz -p 2", "-df", str(archive), "-C", str(stage)], stdout=log, stderr=log)
        sha = hashfile(archive)
        remote = prefix + archive.name
        rc(["copyto", str(archive), remote, "--checksum", "--s3-upload-concurrency", "4"], stdout=log, stderr=log)
        if remote_checksum(remote) != sha:
            raise RuntimeError(f"Downloaded archive hash differs for {group}")
        files = sum(len(names) for _, _, names in os.walk(stage, followlinks=False))
        save(f"local_{group}_verified.json", {"archive": str(archive.relative_to(ROOT)), "remote": remote,
             "sha256": sha, "bytes": archive.stat().st_size, "files_and_symlinks": files})


def backup_remote(group):
    source = BUCKET + REMOTE_SOURCES[group]
    target = DEST + group + "/"
    source_rows = list_remote(source)
    if not source_rows:
        raise RuntimeError(f"No remote objects found in {source}")
    save(f"{group}_before.json", source_rows)
    with (RECEIPTS / f"{group}.log").open("a", buffering=1) as log:
        rc(["copy", source, target, "--checksum", "--fast-list", "--transfers", "24", "--checkers", "32"],
           stdout=log, stderr=log)
    if list_remote(target) != source_rows or list_remote(source) != source_rows:
        raise RuntimeError(f"Source or archive inventory changed: {group}")
    save(f"{group}_verified.json", {"source": source, "archive": target, "count": len(source_rows),
         "bytes": sum(row["size"] for row in source_rows.values()), "method": "key, size and MD5"})


def remove_local(group):
    record = json.loads((RECEIPTS / f"local_{group}_verified.json").read_text())
    stage = STAGING / group
    archive = ROOT / record["archive"]
    if hashfile(archive) != record["sha256"]:
        raise RuntimeError(f"Archive changed: {group}")
    # 패키징 뒤의 tar 비교를 재사용하되, 검증된 tar 이후 변경된 파일·디렉터리가 있으면 중단한다.
    cutoff = archive.stat().st_mtime_ns
    pending = [stage]
    while pending:
        directory = pending.pop()
        if directory.lstat().st_ctime_ns > cutoff:
            raise RuntimeError(f"Staged directory changed after archival: {directory}")
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.stat(follow_symlinks=False).st_ctime_ns > cutoff:
                    raise RuntimeError(f"Staged entry changed after archival: {entry.path}")
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
    shutil.rmtree(stage)
    archive.unlink()
    save(f"local_{group}_removed.json", {"removed": str(stage.relative_to(ROOT)), "backup": record["remote"],
         "guard": "verified archive sha256 and unchanged staged tree since packaging"})


def remove_remote(group):
    verified = json.loads((RECEIPTS / f"{group}_verified.json").read_text())
    expected = json.loads((RECEIPTS / f"{group}_before.json").read_text())
    src, target = verified["source"], verified["archive"]
    source_rows = list_remote(src)
    if list_remote(target) != expected or any(expected.get(key) != row for key, row in source_rows.items()):
        raise RuntimeError("Remote source or archive has changed since verification")
    names = RECEIPTS / f"{group}_delete_allowlist.txt"
    if any("\n" in key or "\r" in key for key in source_rows):
        raise RuntimeError("Unsupported archive path")
    names.write_text("".join(key + "\n" for key in sorted(source_rows)))
    if source_rows:
        with (RECEIPTS / f"{group}_delete.log").open("a") as log:
            rc(["delete", src, "--files-from-raw", str(names), "--fast-list", "--checkers", "32"], stdout=log, stderr=log)
    if list_remote(src) or list_remote(target) != expected:
        raise RuntimeError("Post-deletion archive or source failed verification")
    save(f"{group}_removed.json", {"remaining_source_objects": 0, "backup_objects": len(expected)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stage", "stage-reference-assets", "upload-local", "backup-remote",
                                          "remove-local", "remove-remote"))
    parser.add_argument("group", nargs="?")
    args = parser.parse_args()
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    STAGING.mkdir(parents=True, exist_ok=True)
    if args.action == "stage":
        stage_local()
    elif args.action == "stage-reference-assets":
        stage_reference_assets()
    else:
        actions = {"upload-local": package_local, "backup-remote": backup_remote,
                   "remove-local": remove_local, "remove-remote": remove_remote}
        local_groups = {"workspace", "unified", "reviews", "previous_legacy", "reference_assets"}
        if args.group not in (local_groups if args.action.endswith("local") else REMOTE_SOURCES):
            parser.error("unknown archive group")
        actions[args.action](args.group)


if __name__ == "__main__":
    main()
