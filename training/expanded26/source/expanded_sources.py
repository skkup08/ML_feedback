"""Reproduce reviewed paired-photo and native-pose sources in temporary space.

Only public, byte-pinned sources are read. Published GOOD/BAD annotations are
preserved. Download success, pose success, and classifier fitting are separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import urllib.request
from urllib.parse import urlparse

from overnight_utils import Budget, DeadlineReached, inside, read_json, save_json, sha256_file

MPED = {
    "flat_bench_press": {
        "file": "benchpress_coords.csv",
        "sha256": "187b3c93ec17767091cc97d4b1416cc1e790b1178bc63b6503504a7c5f8d2b6f",
        "labels": {"b_correct_up": "GOOD", "b_correct_down": "GOOD",
                   "b_excessive_arch_up": "BAD", "b_excessive_arch_down": "BAD",
                   "b_arms_spread_up": "BAD", "b_arms_spread_down": "BAD"}},
    "power_rack_squat": {
        "file": "squat_coords.csv",
        "sha256": "caa32232d4cb5c3655cd90041fb32c8cc838eab50b0e0a19f6780a107284f668",
        "labels": {"s_correct_up": "GOOD", "s_correct_down": "GOOD",
                   "s_spine_neutral_up": "BAD", "s_spine_neutral_down": "BAD",
                   "s_feet_spread_up": "BAD", "s_feet_spread_down": "BAD",
                   "s_caved_in_knees_up": "BAD", "s_caved_in_knees_down": "BAD"}},
}


def public_download(url, destination, expected, budget, max_bytes=32_000_000):
    destination = Path(destination)
    if destination.is_file() and sha256_file(destination) == expected:
        return "CACHE_REUSED"
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.username or parsed.password:
        raise ValueError("Source must be an HTTPS public URL without credentials")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Exercise26Research/2.0"})
    try:
        with urllib.request.urlopen(request, timeout=budget.request_timeout(25)) as response:
            if response.status != 200:
                raise ValueError("Unexpected source response")
            if urlparse(response.url).scheme != "https":
                raise ValueError("Public source redirected outside HTTPS")
            count = 0
            with temporary.open("wb") as out:
                while True:
                    budget.check(1)
                    block = response.read(128 * 1024)
                    if not block:
                        break
                    count += len(block)
                    if count > max_bytes:
                        raise ValueError("Public source exceeded declared size limit")
                    out.write(block)
        if sha256_file(temporary) != expected:
            raise ValueError("Source content changed; fresh source review required")
        os.replace(temporary, destination)
        return "DOWNLOADED"
    finally:
        temporary.unlink(missing_ok=True)


def source_failure(row, error):
    return {**row, "status": "SOURCE_UNAVAILABLE", "error_type": type(error).__name__,
            "error": str(error)[:240], "classes": [row["source_label"]], "annotation_count": 1}


def photo_sources(package, work, exercises, deadline):
    import fitz
    from PIL import Image
    import io
    budget = Budget(deadline)
    descriptor = read_json(package / "circle_source.json")
    rows = [r for r in descriptor["items"] if r["exercise"] in exercises]
    pdf = work / "originals" / "CircleGym-Trainingsanleitung.pdf"
    try:
        public_download(descriptor["source_url"], pdf, descriptor["source_pdf_sha256"], budget, 2_000_000)
        document = fitz.open(pdf)
    except DeadlineReached:
        raise
    except Exception as error:
        return [source_failure(r, error) for r in rows]
    items = []
    with document:
        for row in rows:
            try:
                budget.check(1)
                extracted = document.extract_image(row["pdf_image_xref"])
                im = Image.open(io.BytesIO(extracted["image"])).convert("RGB")
                if im.size != (row["image_width"], row["image_height"]) or hashlib.sha256(im.tobytes()).hexdigest() != row["rgb_sha256"]:
                    raise ValueError("Reviewed PDF photograph pixels changed")
                target = work / "photos" / (row["exercise"] + "_" + row["quality"] + ".png")
                target.parent.mkdir(parents=True, exist_ok=True)
                im.save(target)
                items.append({**row, "media_path": str(target), "media_sha256": sha256_file(target),
                              "classes": [row["source_label"]], "annotation_count": 1,
                              "status": "DOWNLOADED", "bbox_xyxy_normalized": None,
                              "media_domain": "real_human_instruction_photo"})
            except DeadlineReached:
                raise
            except Exception as error:
                items.append(source_failure(row, error))
    return items


def illustration_sources(package, work, exercises, deadline):
    """Only exact reviewed panels; a failed asset does not discard other sources."""
    from PIL import Image
    budget = Budget(deadline)
    descriptor_path = package / "instructional_images.json"
    if not descriptor_path.is_file():
        return []
    descriptor = read_json(descriptor_path)
    items, failed_assets = [], {}
    for row in descriptor.get("items", []):
        if row["exercise"] not in exercises:
            continue
        original = work / "originals" / (row["asset_sha256"] + ".img")
        try:
            if row["asset_sha256"] in failed_assets:
                items.append(source_failure(row, failed_assets[row["asset_sha256"]]))
                continue
            try:
                public_download(row["asset_url"], original, row["asset_sha256"], budget, 12_000_000)
            except DeadlineReached:
                raise
            except Exception as error:
                failed_assets[row["asset_sha256"]] = error
                raise
            with Image.open(original) as image:
                if "gif_frame_index" in row:
                    image.seek(row["gif_frame_index"])
                rgb = image.convert("RGB")
                if list(rgb.size) != row["asset_size"]:
                    raise ValueError("Instructional image geometry changed")
                crop = rgb.crop(tuple(row["crop_xyxy"]))
                if hashlib.sha256(crop.tobytes()).hexdigest() != row["crop_rgb_sha256"]:
                    raise ValueError("Instructional panel pixels changed")
                target = work / "illustrations" / (hashlib.sha256(row["original_id"].encode()).hexdigest() + ".png")
                target.parent.mkdir(parents=True, exist_ok=True)
                crop.save(target)
            items.append({**row, "media_path": str(target), "media_sha256": sha256_file(target),
                          "classes": [row["source_label"]], "annotation_count": 1,
                          "status": "DOWNLOADED", "bbox_xyxy_normalized": None})
        except DeadlineReached:
            raise
        except Exception as error:
            items.append(source_failure(row, error))
    return items


def feature_writer(path, dimension):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("w", newline="", encoding="utf-8")
    fields = ["sample_id", "source_id", "source_label", "source_group", "original_id",
              "media_sha256", "person_id", "exercise"] + [f"f{i}" for i in range(dimension)]
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    return stream, writer


def native_mped(exercise, package, work, deadline):
    import numpy as np
    import mped_features
    budget = Budget(deadline)
    spec = MPED[exercise]
    url = "https://raw.githubusercontent.com/PSLeon24/AI_Exercise_Pose_Feedback/main/Afterprocessing/" + spec["file"]
    original = work / "originals" / spec["file"]
    public_download(url, original, spec["sha256"], budget, 4_000_000)
    source_id = "mped_original_pose_csv_" + exercise
    path = work / (exercise + "_native_features.csv")
    stream, writer = feature_writer(path, 24)
    raw_counts, valid_counts, exclusions = Counter(), Counter(), Counter()
    with stream, original.open(newline="", encoding="utf-8-sig") as inp:
        reader = csv.DictReader(inp)
        expected = ["class"] + [f"{c}{i}" for i in range(1, 34) for c in ("x", "y", "z", "v")]
        if reader.fieldnames != expected:
            raise ValueError("MPED original columns changed")
        for index, row in enumerate(reader):
            if index % 100 == 0:
                budget.check(1)
            label = row["class"]
            if label not in spec["labels"]:
                raise ValueError("MPED source contains an unreviewed label")
            quality = spec["labels"][label]
            raw_counts[quality] += 1
            points = np.asarray([float(row[k]) for k in expected[1:]], np.float32).reshape(33, 4)
            feature, reason = mped_features.frame_feature(points, exercise)
            if feature is None:
                exclusions[reason] += 1
                continue
            raw_sha = hashlib.sha256(points.tobytes()).hexdigest()
            record = {"sample_id": source_id + ":" + str(index), "source_id": source_id,
                      "source_label": label, "source_group": "unidentified_original_recordings",
                      "original_id": spec["sha256"] + ":row:" + str(index), "media_sha256": raw_sha,
                      "person_id": "", "exercise": exercise}
            record.update({f"f{i}": format(float(v), ".9g") for i, v in enumerate(feature)})
            writer.writerow(record)
            valid_counts[quality] += 1
    return {"status": "FEATURES_READY", "exercise": exercise, "feature_manifest_path": str(path),
            "feature_manifest_sha256": sha256_file(path), "feature_schema": mped_features.SCHEMA,
            "feature_dimension": 24, "extractor_sha256": sha256_file(package / "mped_features.py"),
            "source_ids": [source_id], "source_quality_counts_before_extraction": dict(raw_counts),
            "valid_quality_counts": dict(valid_counts), "exclusions": dict(exclusions),
            "input_contract": "MediaPipe original normalized 33x(x,y,z,visibility), exact mped_features.frame_feature; no image aspect correction",
            "input_unit": "one original pose frame; new RGB detector equivalence is not validated",
            "source_csv_sha256": spec["sha256"], "test_previously_inspected": True}


def native_hsipu(package, work, deadline):
    import hsipu_prepare
    import hsipu_native
    budget = Budget(deadline)
    archive = work / "originals" / "HSiPu2.zip"
    public_download(hsipu_prepare.URL, archive, hsipu_prepare.EXPECTED_SHA256, budget)
    result = hsipu_prepare.prepare(archive, work / "native_hsipu")
    records = read_json(result["manifest"])
    source_id = "hsipu2_original_situp_native_csv"
    path = work / "sit_up_native_features.csv"
    stream, writer = feature_writer(path, hsipu_native.FEATURE_DIM)
    raw_counts, valid_counts, exclusions = Counter(), Counter(), Counter()
    with stream:
        for index, item in enumerate(records):
            if index % 100 == 0:
                budget.check(1)
            raw_counts[item["label"]] += 1
            native, _ = hsipu_native.load_native_csv(item["local_path"])
            try:
                features, fraction = hsipu_native.native_to_features(native)
            except ValueError as error:
                if "NO_OBSERVED_POSE" not in str(error):
                    raise
                exclusions["NO_OBSERVED_POSE"] += 1
                continue
            record = {"sample_id": item["original_zip_member"], "source_id": source_id,
                      "source_label": item["source_label"],
                      "source_group": item["candidate_recording_group"],
                      "original_id": item["original_zip_member"],
                      "media_sha256": item["numeric_window_sha256"], "person_id": "", "exercise": "sit_up"}
            record.update({f"f{i}": format(float(v), ".9g") for i, v in enumerate(features)})
            writer.writerow(record)
            valid_counts[item["label"]] += 1
    return {"status": "FEATURES_READY", "exercise": "sit_up", "feature_manifest_path": str(path),
            "feature_manifest_sha256": sha256_file(path), "feature_schema": hsipu_native.SCHEMA,
            "feature_dimension": hsipu_native.FEATURE_DIM, "extractor_sha256": sha256_file(package / "hsipu_native.py"),
            "source_ids": [source_id], "source_quality_counts_before_extraction": dict(raw_counts),
            "valid_quality_counts": dict(valid_counts), "exclusions": dict(exclusions),
            "input_contract": "HSiPu2 original 10x17x(ID,x,y,score) CSV only, opaque slot order; RGB and MediaPipe cannot be substituted",
            "input_unit": "one original 10-frame native CSV window", "test_previously_inspected": True,
            "rgb_adapter_supported": False, "actual_subject_or_video_identity_verified": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["photos", "illustrations", "mped", "hsipu"], required=True)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--exercise")
    ap.add_argument("--exercises", default="")
    ap.add_argument("--deadline-utc", required=True)
    args = ap.parse_args()
    package, work, report = args.package.resolve(), args.work_dir.resolve(), args.report.resolve()
    if inside(work, "/content/drive") or inside(work, report.parent) or inside(report, work):
        raise ValueError("Raw source work and persistent reports must be disjoint")
    work.mkdir(parents=True, exist_ok=True)
    if args.kind in ("photos", "illustrations"):
        exercises = args.exercises.split(",")
        fn = photo_sources if args.kind == "photos" else illustration_sources
        items = fn(package, work, exercises, args.deadline_utc)
        manifest = work / "downloaded_media.json"
        save_json(manifest, {"source_id": "reviewed_instructional_media", "items": items})
        result = {"status": "MEDIA_READY", "media_manifest_path": str(manifest),
                  "items": len(items), "counts": dict(Counter(r["exercise"] for r in items)),
                  "raw_saved_to_drive": False}
    elif args.kind == "mped":
        result = native_mped(args.exercise, package, work, args.deadline_utc)
    else:
        result = native_hsipu(package, work, args.deadline_utc)
    save_json(report, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
