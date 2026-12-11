"""Extract one-frame RGB pose features from a reviewed, downloaded manifest.

Raw images, landmark arrays, feature CSVs and their cache stay in --work-dir.
Only counts, exclusions and provenance hashes go in --report-dir.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

import head_features as features
from overnight_utils import Budget, DeadlineReached, inside, object_sha, read_json, save_json, sha256_file, utc_now

POSE_MODEL_SHA256 = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"
POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
DETECTOR_OPTIONS = {"running_mode": "IMAGE", "num_poses": 2,
                    "min_pose_detection_confidence": 0.5,
                    "min_pose_presence_confidence": 0.5}


def decode(path):
    data = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if data is None or data.ndim != 3 or data.shape[0] < 32 or data.shape[1] < 32:
        raise ValueError("invalid_image")
    if int(data.shape[0]) * int(data.shape[1]) > 30_000_000:
        raise ValueError("image_pixel_limit")
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def extract(manifest_path, registry_path, exercise, pose_model, work, report_dir, deadline_utc):
    budget = Budget(deadline_utc)
    work, report_dir = Path(work).resolve(), Path(report_dir).resolve()
    if inside(work, report_dir) or inside(report_dir, work) or inside(work, "/content/drive"):
        raise ValueError("Raw feature work and persistent reports must be disjoint; raw work cannot be Drive")
    if exercise not in features.CRITICAL:
        raise ValueError("Exercise is outside the original26")
    if mp.__version__ != "0.10.32":
        raise ValueError("This extractor requires MediaPipe Tasks 0.10.32")
    if sha256_file(pose_model) != POSE_MODEL_SHA256:
        raise ValueError("Official pose model SHA mismatch")
    manifest = read_json(manifest_path)
    registry = read_json(registry_path)
    approvals = {a["source_id"]: a for a in registry["approvals"]
                 if a.get("exercise") == exercise and all(a.get(k) == "APPROVED"
                     for k in ("approval", "equipment_review", "label_review"))}
    if not approvals:
        raise ValueError("No reviewed source mapping for this exercise")
    rows = [r for r in manifest["items"] if r.get("exercise") == exercise]
    if not rows:
        raise ValueError("No downloaded rows for this exercise")
    work.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    cache = work / "pose_cache"
    cache.mkdir(exist_ok=True)
    feature_sha = sha256_file(features.__file__)
    extraction_contract = {"schema": features.SCHEMA, "feature_module_sha256": feature_sha,
                           "body_feature_dependency_sha256": sha256_file(Path(__file__).with_name("overnight_features.py")),
                           "extraction_module_sha256": sha256_file(__file__),
                           "pose_asset_sha256": POSE_MODEL_SHA256, "detector_options": DETECTOR_OPTIONS,
                           "mediapipe": mp.__version__, "opencv": cv2.__version__, "numpy": np.__version__,
                           "person_association": "exactly one eligible pose in source box; if no source box, exactly one detected pose",
                           "numerical_pose_filter_is_expert_form_verification": False,
                           "exercise": exercise}
    extraction_sha = object_sha(extraction_contract)
    counts = Counter()
    before = Counter()
    valid_labels = Counter()
    group_counts = defaultdict(Counter)
    exclusions = []
    valid_media = []
    csv_path = work / (exercise + "_features.csv")
    fieldnames = ["sample_id", "source_id", "source_label", "source_group", "original_id", "media_sha256", "person_id", "exercise"] + [f"f{i}" for i in range(features.DIMENSION)]
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=2, min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5)
    complete = True
    processed = 0
    started = time.monotonic()
    with csv_path.open("w", newline="", encoding="utf-8") as stream, mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(sorted(rows, key=lambda r: (r["source_group"], r["original_id"]))):
            try:
                budget.check(3)
            except DeadlineReached:
                complete = False
                break
            processed += 1
            source_id = row.get("source_id", manifest.get("source_id"))
            approval = approvals.get(source_id)
            raw_label = row.get("source_label")
            reason, feature = None, None
            quality = approval["label_map"].get(raw_label) if approval else None
            if quality in ("GOOD", "BAD"):
                before[quality] += 1
            if not approval:
                reason = "source_not_approved_for_exercise"
            elif raw_label not in approval["label_map"] or quality not in ("GOOD", "BAD"):
                reason = "unreviewed_or_deferred_source_label"
            elif row.get("source_group") not in approval.get("allowed_source_groups", []):
                reason = "unreviewed_source_recording_group"
            elif row.get("annotation_count") != 1 or row.get("classes") != [raw_label]:
                reason = "ambiguous_or_multiple_source_annotations"
            elif row.get("status") not in ("DOWNLOADED", "CACHE_REUSED"):
                reason = "source_media_unavailable"
            else:
                media = Path(row["media_path"])
                if not media.is_file():
                    reason = "source_media_missing"
                elif sha256_file(media) != row.get("media_sha256"):
                    reason = "source_media_sha_mismatch"
                else:
                    cache_key = object_sha({"image": row["media_sha256"], "contract": extraction_sha,
                                            "bbox": row.get("bbox_xyxy_normalized")})
                    cp = cache / (cache_key + ".json")
                    cached = read_json(cp) if cp.is_file() else None
                    if cached is not None and cached.get("cache_key") == cache_key:
                        feature = cached.get("feature")
                        reason = cached.get("reason")
                    else:
                        try:
                            rgb = decode(media)
                            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                            points = [features.landmark_objects_to_array(p) for p in result.pose_landmarks]
                            bbox = row.get("bbox_xyxy_normalized")
                            if bbox is None:
                                eligible = points if len(points) == 1 else []
                            else:
                                eligible = [p for p in points if features.associated_with_bbox(p, bbox, exercise)]
                            if len(eligible) != 1:
                                reason = "no_unique_source_person_pose"
                            else:
                                value, reason = features.frame_feature(eligible[0], exercise, rgb.shape[1], rgb.shape[0])
                                feature = value.tolist() if value is not None else None
                        except Exception as exc:
                            reason = "pose_or_decode_error_" + type(exc).__name__
                        save_json(cp, {"cache_key": cache_key, "feature": feature, "reason": reason})
            if reason is None and feature is not None:
                values = np.asarray(feature, np.float32)
                if values.shape != (features.DIMENSION,) or not np.isfinite(values).all():
                    reason = "invalid_cached_feature"
                else:
                    record = {"sample_id": str(source_id) + ":" + row["original_id"], "source_id": source_id,
                              "source_label": raw_label, "source_group": row["source_group"],
                              "original_id": row["original_id"], "media_sha256": row["media_sha256"],
                              "person_id": "", "exercise": exercise}
                    record.update({f"f{i}": format(float(v), ".9g") for i, v in enumerate(values)})
                    writer.writerow(record)
                    valid_labels[quality] += 1
                    group_counts[row["source_group"]][quality] += 1
                    valid_media.append({"original_id": row["original_id"], "media_sha256": row["media_sha256"],
                                        "source_label": raw_label, "source_group": row["source_group"]})
            counts[reason or "VALID_FEATURE"] += 1
            if reason:
                exclusions.append({"original_id": row.get("original_id"), "source_group": row.get("source_group"),
                                   "source_label": raw_label, "reason": reason})
            if processed % 50 == 0:
                stream.flush()
                print(f"[{exercise}] 관절 추출 {processed}/{len(rows)} · 유효 {sum(valid_labels.values())}", flush=True)
    # Counts from the FULL reviewed source, not just the successfully decoded subset.
    source_counts = Counter()
    for row in rows:
        a = approvals.get(row.get("source_id", manifest.get("source_id")))
        if a:
            q = a["label_map"].get(row.get("source_label"))
            if q in ("GOOD", "BAD"):
                source_counts[q] += 1
    report = {"schema": "overnight26_extraction_report_v1", "exercise": exercise,
              "status": "FEATURES_READY" if complete else "PARTIAL_FEATURES_BUDGET_EXPIRED",
              "finished_utc": utc_now(), "source_id": manifest.get("source_id"),
              "source_quality_counts_before_extraction": dict(source_counts),
              "processed_media": processed, "available_reviewed_media": len(rows),
              "valid_pose_rows": sum(valid_labels.values()), "valid_quality_counts": dict(valid_labels),
              "group_counts": {k: dict(v) for k, v in group_counts.items()}, "pose_status_counts": dict(counts),
              "manifest_sha256": sha256_file(csv_path), "temporary_manifest_path": str(csv_path),
              "feature_schema": features.SCHEMA, "feature_dimension": features.DIMENSION,
              "extractor_sha256": feature_sha, "extraction_contract": extraction_contract,
              "extraction_contract_sha256": extraction_sha,
              "elapsed_seconds": round(time.monotonic() - started, 3),
              "raw_media_landmarks_or_features_saved_to_drive": False,
              "provider_label_semantics_are_not_expert_accuracy_validation": True}
    save_json(report_dir / "extraction_report.json", report)
    save_json(report_dir / "extraction_exclusions.json", exclusions)
    save_json(report_dir / "used_media_provenance.json", valid_media)
    print(f"[{exercise}] {report['status']} · GOOD {valid_labels['GOOD']} / BAD {valid_labels['BAD']}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("manifest", "registry", "exercise", "pose-model", "work-dir", "report-dir", "deadline-utc"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    result = extract(args.manifest, args.registry, args.exercise, args.pose_model,
                     args.work_dir, args.report_dir, args.deadline_utc)
    if result["status"] != "FEATURES_READY":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
