"""Download only pinned, publicly available, reviewed original image files.

No user login, private token, search-result relabelling, or ZIP export is needed
for this release's curated public-source snapshot. A changed image is deferred.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import hashlib
import os
from pathlib import Path
import shutil
import threading
import urllib.error
import urllib.parse
import urllib.request

from overnight_utils import Budget, DeadlineReached, inside, read_json, save_json, sha256_file, utc_now

MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
ALLOWED_HOSTS = {"source.roboflow.com", "storage.googleapis.com"}
POSE_MODEL_SHA256 = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"
POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"


class PublicRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
            raise ValueError("Unexpected public-image redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check_url(url):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "source.roboflow.com" or parsed.query or parsed.username:
        raise ValueError("Source must be the reviewed public image URL without credentials")


def _item(row, source_id):
    result = {k: row.get(k) for k in ("exercise", "original_id", "filename", "source_group",
                                     "source_label", "classes", "annotation_count", "bbox_xyxy_normalized")}
    result["source_id"] = row.get("source_id", source_id)
    return result


def download_reviewed_snapshot(snapshot_path, registry_path, raw_dir, report_path, deadline_utc,
                               *, max_workers=4, only_exercises=None):
    raw_dir = Path(raw_dir).resolve()
    if inside(raw_dir, "/content/drive") or inside(raw_dir, Path(report_path).parent):
        raise ValueError("Raw media cannot be saved in persistent output")
    raw_dir.mkdir(parents=True, exist_ok=True)
    snapshot = read_json(snapshot_path)
    registry = read_json(registry_path)
    from overnight_controller import CANONICAL
    if any(r.get("exercise") not in CANONICAL for r in snapshot.get("items", [])):
        raise ValueError("Snapshot exercise is outside the original26")
    source_id = snapshot["source_id"]
    approvals = {(a["source_id"], a["exercise"]): a for a in registry["approvals"]
                 if all(a.get(k) == "APPROVED" for k in ("approval", "equipment_review", "label_review"))}
    budget = Budget(deadline_utc)
    stop_access = threading.Event()
    lock = threading.Lock()
    transferred = [0]
    rows = [r for r in snapshot["items"] if only_exercises is None or r.get("exercise") in only_exercises]
    if len(rows) > 20000:
        raise ValueError("Snapshot exceeds this release's media budget")
    # A source original occurs once: no silent duplicate sample inflation.
    identities = [(r.get("source_id", source_id), r["exercise"], r["original_id"]) for r in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Snapshot contains duplicate source originals")

    def one(row):
        result = _item(row, source_id)
        if stop_access.is_set():
            return {**result, "status": "DEFERRED_AFTER_ACCESS_OR_RATE_LIMIT"}
        try:
            budget.check(2)
            approval = approvals.get((result["source_id"], row["exercise"]))
            if not approval or row["source_group"] not in approval.get("allowed_source_groups", []):
                return {**result, "status": "UNREVIEWED_SOURCE_GROUP"}
            if row.get("source_label") not in approval["label_map"]:
                return {**result, "status": "UNREVIEWED_SOURCE_LABEL"}
            expected = row.get("media_sha256")
            if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
                return {**result, "status": "UNPINNED_SOURCE_MEDIA"}
            url = row.get("media_url", row.get("public_image_url", row.get("url", "")))
            _check_url(url)
            destination = raw_dir / (expected + ".jpg")
            result.update(media_path=str(destination), media_sha256=expected)
            if destination.is_file() and sha256_file(destination) == expected:
                return {**result, "status": "CACHE_REUSED", "bytes": destination.stat().st_size}
            # Public-source snapshots are finite. Do not repeatedly download on auth/429 failures.
            if shutil.disk_usage(raw_dir).free < MAX_IMAGE_BYTES + 512 * 1024 * 1024:
                return {**result, "status": "INSUFFICIENT_TEMP_DISK"}
            with lock:
                if transferred[0] >= MAX_TOTAL_BYTES:
                    return {**result, "status": "DOWNLOAD_BYTE_BUDGET_REACHED"}
            request = urllib.request.Request(url, headers={"User-Agent": "Exercise26-Research-Runner/1.0"})
            temporary = destination.with_name(destination.name + "." + str(threading.get_ident()) + ".part")
            opener = urllib.request.build_opener(PublicRedirects())
            try:
                digest = hashlib.sha256()
                total = 0
                with opener.open(request, timeout=budget.request_timeout(25)) as response, temporary.open("wb") as stream:
                    if response.status != 200 or not response.headers.get("Content-Type", "").lower().startswith("image/"):
                        raise ValueError("Public response is not an image")
                    length = response.headers.get("Content-Length")
                    if length and int(length) > MAX_IMAGE_BYTES:
                        raise ValueError("Image exceeds size limit")
                    while True:
                        budget.check(1)
                        block = response.read(128 * 1024)
                        if not block:
                            break
                        total += len(block)
                        if total > MAX_IMAGE_BYTES:
                            raise ValueError("Image exceeds size limit")
                        with lock:
                            transferred[0] += len(block)
                            if transferred[0] > MAX_TOTAL_BYTES:
                                raise ValueError("Total download byte budget exceeded")
                        digest.update(block)
                        stream.write(block)
                if digest.hexdigest() != expected:
                    return {**result, "status": "SOURCE_CONTENT_CHANGED_REVIEW_REQUIRED", "bytes": total}
                os.replace(temporary, destination)
                return {**result, "status": "DOWNLOADED", "bytes": total}
            finally:
                temporary.unlink(missing_ok=True)
        except DeadlineReached:
            return {**result, "status": "BUDGET_EXPIRED"}
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 429):
                stop_access.set()
            return {**result, "status": "ACCESS_NEEDED" if exc.code in (401, 403) else "RATE_LIMITED" if exc.code == 429 else "DOWNLOAD_HTTP_ERROR", "http_status": exc.code}
        except Exception as exc:
            # Public item ID plus error type are enough; no private env/auth is logged.
            return {**result, "status": "DOWNLOAD_FAILED", "error_type": type(exc).__name__}

    results = []
    with ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), 4))) as pool:
        pending = {pool.submit(one, row): row for row in rows}
        for future in as_completed(pending):
            results.append(future.result())
            if len(results) % 50 == 0:
                ok = sum(r["status"] in ("DOWNLOADED", "CACHE_REUSED") for r in results)
                print(f"[수집] 검토된 공개 원본 {len(results)}/{len(rows)} · 확보 {ok}", flush=True)
    results.sort(key=lambda r: (r["exercise"], r.get("source_group", ""), r["original_id"]))
    local_manifest = {"schema": "overnight26_downloaded_media_v1", "source_id": source_id,
                      "snapshot_sha256": sha256_file(snapshot_path), "items": results,
                      "counts": dict(Counter(r["status"] for r in results)), "finished_utc": utc_now()}
    manifest_path = raw_dir.parent / "downloaded_media.json"
    save_json(manifest_path, local_manifest)
    # Media paths are temporary; the small audit contains IDs/hashes/counts, no media bytes.
    audit = {k: v for k, v in local_manifest.items() if k != "items"}
    audit.update(transferred_bytes=transferred[0], expected_media=len(rows),
                 successfully_available_media=sum(r["status"] in ("DOWNLOADED", "CACHE_REUSED") for r in results),
                 independent_quality_validation=False, raw_media_saved_to_drive=False,
                 exclusions=[{k: r.get(k) for k in ("exercise", "original_id", "status", "error_type", "http_status")}
                             for r in results if r["status"] not in ("DOWNLOADED", "CACHE_REUSED")])
    save_json(report_path, audit)
    return manifest_path, audit


def download_pose_model(destination, budget):
    destination = Path(destination)
    if destination.is_file() and sha256_file(destination) == POSE_MODEL_SHA256:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    # This function is normally invoked in the dependency subprocess. Its import
    # above also verifies the selected MediaPipe environment before use.
    request = urllib.request.Request(POSE_MODEL_URL, headers={"User-Agent": "Exercise26-Research-Runner/1.0"})
    temporary = destination.with_suffix(".partial")
    try:
        with urllib.request.urlopen(request, timeout=budget.request_timeout(30)) as response, temporary.open("wb") as stream:
            total = 0
            while True:
                budget.check(1)
                block = response.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > 32 * 1024 * 1024:
                    raise ValueError("Pose asset exceeds size limit")
                stream.write(block)
        if sha256_file(temporary) != POSE_MODEL_SHA256:
            raise ValueError("Official pose asset SHA mismatch")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot")
    parser.add_argument("--registry")
    parser.add_argument("--raw-dir")
    parser.add_argument("--report")
    parser.add_argument("--pose-model")
    parser.add_argument("--deadline-utc", required=True)
    parser.add_argument("--exercises", default="")
    args = parser.parse_args()
    if args.pose_model:
        download_pose_model(args.pose_model, Budget(args.deadline_utc))
        print("[포즈] 공식 Full 모델 해시 확인 완료", flush=True)
    if args.snapshot:
        path, report = download_reviewed_snapshot(args.snapshot, args.registry, args.raw_dir,
                                                 args.report, args.deadline_utc,
                                                 only_exercises=args.exercises.split(",") if args.exercises else None)
        print("[수집] 공개 원본 확보 " + str(report["successfully_available_media"]) + "/" + str(report["expected_media"]), flush=True)


if __name__ == "__main__":
    main()
