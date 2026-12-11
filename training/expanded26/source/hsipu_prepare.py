"""Prepare only genuine HSiPu2 sit-up CSVs from the official source archive.

Writes raw data to the selected local directory, not Google Drive. No fitting.
Keeps source frame identifiers and constructs overlap components without
inventing subject identities, recording identities, RGB clips or BAD labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

URL = "https://raw.githubusercontent.com/mindayao/HSiPu2/main/HSiPu2.zip"
EXPECTED_SHA256 = "d47371520bf442c512a5f5f9989b4b258b46855b7eb9848d3e02ab99546b493d"
VIEWS = {"ywqc": "side", "ywqzz": "front"}
LABELS = {"standard": "GOOD", "not_standard": "BAD"}


def prepare(archive, output):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("Source archive checksum differs from the audited public archive")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            parts = item.filename.split("/")
            if len(parts) != 5 or parts[2] not in LABELS or parts[3] not in VIEWS or not parts[4].endswith(".csv"):
                continue
            raw = z.read(item)
            rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
            if len(rows) != 11 or any(len(row) != 69 for row in rows):
                raise ValueError(f"Unexpected source shape: {item.filename}")
            frame_ids = [row[0] for row in rows[1:]]
            matches = [re.fullmatch(r"(.+)-(\d+)", name) for name in frame_ids]
            if not all(matches):
                raise ValueError("Unparsed original frame identifier")
            prefixes = {match.group(1) for match in matches}
            numbers = [int(match.group(2)) for match in matches]
            if len(prefixes) != 1 or any(b-a != 1 for a, b in zip(numbers, numbers[1:])):
                raise ValueError("Window is not ten consecutive frames of one source-index family")
            values = [[float(v) for v in row[1:]] for row in rows[1:]]
            if any(row[0::4] != list(range(17)) for row in values):
                raise ValueError("Native slot ID order changed")
            fraction = sum(row[4*j+3] > 0 for row in values for j in range(17)) / 170
            label, view = LABELS[parts[2]], VIEWS[parts[3]]
            destination = output / "sit_up" / label / view / parts[4]
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
            records.append({
                "original_zip_member": item.filename, "local_path": str(destination),
                "label": label, "view": view, "source_label": parts[2],
                "exercise": "sit_up", "variant": "floor_mat_sit_up",
                "candidate_recording_group": next(iter(prefixes)), "frame_numbers": numbers,
                "first_frame_id": frame_ids[0], "last_frame_id": frame_ids[-1],
                "file_sha256": hashlib.sha256(raw).hexdigest(),
                "numeric_window_sha256": hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest(),
                "nonzero_keypoint_fraction": fraction,
                "exclude_from_training": fraction == 0,
                "exclude_reason": "all_zero_pose_window_no_observed_landmarks" if fraction == 0 else None,
            })
    parents = list(range(len(records)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, record in enumerate(records):
        if record["exclude_from_training"]:
            continue
        for frame in record["frame_numbers"]:
            key = (record["candidate_recording_group"], frame)
            if key in seen:
                a, b = find(i), find(seen[key])
                if a != b:
                    parents[b] = a
            else:
                seen[key] = i
    components = defaultdict(list)
    for i, record in enumerate(records):
        if not record["exclude_from_training"]:
            components[find(i)].append(i)
    for j, (_, indices) in enumerate(sorted(components.items())):
        for i in indices:
            records[i]["frame_overlap_component"] = f"frame_overlap_component_{j:03d}"
    path = output / "sit_up_manifest.json"
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    return {"manifest": str(path), "raw_windows": len(records),
            "usable_counts": dict(Counter(r["label"] for r in records if not r["exclude_from_training"])),
            "excluded": sum(r["exclude_from_training"] for r in records), "overlap_components": len(components),
            "groups_are_subjects": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download the official20MB archive if absent")
    args = parser.parse_args()
    if not args.archive.exists():
        if not args.download:
            parser.error("Source archive absent; supply the original archive or use --download")
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=45) as response:
            data = response.read(30_000_001)
        if len(data) > 30_000_000:
            raise ValueError("Unexpected source download over30MB")
        args.archive.write_bytes(data)
    print(json.dumps(prepare(args.archive, args.output), ensure_ascii=False, indent=2))
