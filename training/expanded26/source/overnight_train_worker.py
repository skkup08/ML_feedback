"""Train one reviewed original26 candidate; inputs remain in temporary storage.

This worker consumes numeric feature rows, not web pages or guessed labels.
The controller must pin the review registry and extractor in its package.
Hashes here provide integrity/provenance, not a cryptographic reviewer signature.
No existing model is loaded, replaced, or used to manufacture GOOD/BAD labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


JOB_SCHEMA = "overnight26_training_job_v1"
REGISTRY_SCHEMA = "overnight26_reviewed_registry_v1"
EXPECTED_SKLEARN = "1.6.1"
CANONICAL_EXERCISES = (
    "treadmill_walk", "recumbent_cycling", "upright_cycling", "elliptical_training",
    "seated_chest_press", "pec_deck_fly", "high_fly", "machine_shoulder_press",
    "seated_cable_row", "machine_biceps_curl", "abdominal_crunch", "chin_up",
    "rotary_torso", "leg_extension", "leg_curl", "seated_leg_press", "cable_crossover",
    "smith_squat", "mega_max_lat_pulldown", "dip_station_dip", "power_leg_press",
    "power_rack_squat", "sit_up", "double_twist", "hyperextension", "flat_bench_press",
)
SHA_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
MAX_MANIFEST_BYTES = 1024 * 1024 * 1024
MAX_ROWS = 1_000_000
MAX_REGISTRY_BYTES = 10 * 1024 * 1024
DENIED_MODEL_SHAS = frozenset({
    "e8db877381c2da3dc2a7961a1a40b9439c1e50fc30f9b88006563adf3c84242c",
    "7f208eb173cc65995f13cf212f7bfa5b1ee5f103a369c2c28100c24c86a04d74",
})
DEFAULT_RF_CONFIGS = (
    {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5},
    {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 5},
    {"n_estimators": 300, "max_depth": 16, "min_samples_leaf": 3},
)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def resolved_input(value, base):
    if not isinstance(value, str) or not value:
        raise ValueError("INPUT_PATH_REQUIRED")
    path = Path(value)
    return (path if path.is_absolute() else Path(base) / path).resolve()


def check_sha(value, name):
    if not isinstance(value, str) or not SHA_PATTERN.fullmatch(value):
        raise ValueError(f"INVALID_SHA256: {name}")
    return value


def inside(path, directory):
    return path == directory or directory in path.parents


def is_drive_path(path):
    p = Path(path).resolve()
    return any(inside(p, root) for root in (Path("/content/drive"), Path("/content/gdrive")))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Budget:
    def __init__(self, job, started=None):
        self.started = time.monotonic() if started is None else started
        limit = float(job.get("max_seconds", 8 * 60 * 60))
        if not math.isfinite(limit) or limit <= 0 or limit > 8 * 60 * 60:
            raise ValueError("max_seconds must be in (0, 28800]")
        self.limit = limit
        self.deadline = None
        if job.get("deadline_utc"):
            parsed = datetime.fromisoformat(str(job["deadline_utc"]).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("deadline_utc must include a timezone")
            self.deadline = parsed.astimezone(timezone.utc)

    def expired(self):
        return time.monotonic() - self.started >= self.limit or (
            self.deadline is not None and datetime.now(timezone.utc) >= self.deadline)


class UnionFind:
    def __init__(self):
        self.parents = {}

    def root(self, item):
        self.parents.setdefault(item, item)
        parent = self.parents[item]
        if parent != item:
            self.parents[item] = self.root(parent)
        return self.parents[item]

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def load_contract(job_path):
    path = Path(job_path).resolve()
    job = json.loads(path.read_text(encoding="utf-8"))
    if job.get("schema") != JOB_SCHEMA:
        raise ValueError("UNSUPPORTED_JOB_SCHEMA")
    exercise = job.get("exercise")
    if exercise not in CANONICAL_EXERCISES:
        raise ValueError("EXERCISE_OUTSIDE_ORIGINAL26")
    feature_schema = job.get("feature_schema")
    dimension = job.get("feature_dimension")
    if not isinstance(feature_schema, str) or not feature_schema:
        raise ValueError("FEATURE_SCHEMA_REQUIRED")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or not 1 <= dimension <= 4096:
        raise ValueError("INVALID_FEATURE_DIMENSION")
    check_sha(job.get("extractor_sha256"), "extractor_sha256")
    if job.get("input_model_sha256") in DENIED_MODEL_SHAS:
        raise ValueError("HOLD_MODEL_SHA")
    registry_path = resolved_input(job.get("reviewed_registry_path"), path.parent)
    check_sha(job.get("reviewed_registry_sha256"), "reviewed_registry_sha256")
    if not registry_path.is_file() or registry_path.stat().st_size > MAX_REGISTRY_BYTES:
        raise ValueError("REVIEW_REGISTRY_MISSING_OR_OVERSIZED")
    if file_sha(registry_path) != job["reviewed_registry_sha256"]:
        raise ValueError("REVIEW_REGISTRY_SHA_MISMATCH")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("schema") != REGISTRY_SCHEMA or not isinstance(registry.get("approvals"), list):
        raise ValueError("UNSUPPORTED_REVIEW_REGISTRY")
    source_ids = job.get("source_ids")
    if not isinstance(source_ids, list) or not source_ids or any(not isinstance(s, str) or not s for s in source_ids):
        raise ValueError("EXPLICIT_SOURCE_IDS_REQUIRED")
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("DUPLICATE_SOURCE_ID")
    approvals = {}
    for item in registry["approvals"]:
        if not isinstance(item, dict):
            raise ValueError("MALFORMED_REVIEW_APPROVAL")
        source_id = item.get("source_id")
        if source_id not in source_ids or item.get("exercise") != exercise:
            continue
        if source_id in approvals:
            raise ValueError("AMBIGUOUS_REVIEW_APPROVAL")
        for field in ("approval", "equipment_review", "label_review"):
            if item.get(field) != "APPROVED":
                raise ValueError(f"UNAPPROVED_SOURCE_MAPPING: {source_id}/{field}")
        if not item.get("review_id") or not item.get("source_context") or not item.get("source_url"):
            raise ValueError("SOURCE_REVIEW_EVIDENCE_REQUIRED")
        if item.get("feature_schema") != feature_schema or item.get("feature_dimension") != dimension:
            raise ValueError("REVIEWED_FEATURE_CONTRACT_MISMATCH")
        if item.get("extractor_sha256") and item["extractor_sha256"] != job["extractor_sha256"]:
            raise ValueError("REVIEWED_EXTRACTOR_SHA_MISMATCH")
        mapping = item.get("label_map")
        if not isinstance(mapping, dict) or not mapping or any(
            not isinstance(k, str) or not k or v not in {"GOOD", "BAD", "DEFER", "UNKNOWN"}
            for k, v in mapping.items()
        ):
            raise ValueError("EXACT_SOURCE_LABEL_MAP_REQUIRED")
        if item.get("group_semantics", "unknown") not in {"source_recording", "subject", "unknown"}:
            raise ValueError("UNSUPPORTED_GROUP_SEMANTICS")
        if item.get("group_ids_reviewed") is True and (
            item.get("group_semantics") == "unknown" or not item.get("group_evidence")
        ):
            raise ValueError("VERIFIED_GROUP_EVIDENCE_REQUIRED")
        if item.get("person_ids_reviewed") is True and not item.get("person_evidence"):
            raise ValueError("VERIFIED_PERSON_EVIDENCE_REQUIRED")
        if "allowed_source_groups" in item:
            approved_groups = item["allowed_source_groups"]
            if (not isinstance(approved_groups, list) or not approved_groups
                    or any(not isinstance(group, str) or not group.strip() or group != group.strip()
                           for group in approved_groups)):
                raise ValueError("INVALID_ALLOWED_SOURCE_GROUPS: require a nonempty list of exact nonblank group IDs")
            if len(set(approved_groups)) != len(approved_groups):
                raise ValueError("DUPLICATE_ALLOWED_SOURCE_GROUP")
        is_reviewed_rf4 = False
        for key in ("source_id", "source_url"):
            identity = unquote(str(item.get(key, ""))).lower().rstrip("/")
            parsed = urlparse(identity)
            is_reviewed_rf4 = is_reviewed_rf4 or identity == "roboflow:fitness-training/fitness_merged/4"
            is_reviewed_rf4 = is_reviewed_rf4 or (
                parsed.hostname in {"universe.roboflow.com", "api.roboflow.com"} and re.fullmatch(
                    r"/fitness-training/fitness_merged/(?:dataset/)?4(?:/yolov8)?", parsed.path.rstrip("/")) is not None)
        if is_reviewed_rf4:
            if exercise in {"flat_bench_press", "power_rack_squat"}:
                raise ValueError("HOLD_SOURCE_MAPPING: RF4 bench/squat equipment mismatch")
        approvals[source_id] = item
    if set(approvals) != set(source_ids):
        raise ValueError("SOURCE_EXERCISE_NOT_IN_REVIEWED_ALLOWLIST")
    manifest_path = resolved_input(job.get("manifest_path"), path.parent)
    check_sha(job.get("manifest_sha256"), "manifest_sha256")
    if not manifest_path.is_file() or manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
        raise ValueError("MANIFEST_MISSING_OR_OVERSIZED")
    if file_sha(manifest_path) != job["manifest_sha256"]:
        raise ValueError("MANIFEST_SHA_MISMATCH")
    if is_drive_path(manifest_path):
        raise ValueError("RAW_FEATURE_MANIFEST_MUST_BE_TEMPORARY_NOT_DRIVE")
    max_candidates = job.get("max_candidates", 3)
    if isinstance(max_candidates, bool) or max_candidates not in (1, 2, 3):
        raise ValueError("max_candidates must be 1, 2, or 3")
    tiny = job.get("tiny_source_experiment", False)
    if not isinstance(tiny, bool):
        raise ValueError("tiny_source_experiment must be boolean")
    if tiny and not all(a.get("tiny_source_experiment_reviewed") is True for a in approvals.values()):
        raise ValueError("TINY_EXPERIMENT_SOURCE_NOT_REVIEWED")
    minimums = job.get("minimums", {})
    if not isinstance(minimums, dict):
        raise ValueError("INVALID_MINIMUMS")
    for key, default in (("train_rows_per_class", 1 if tiny else 10), ("holdout_rows_per_class", 5), ("good_only_rows", 20)):
        value = minimums.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or not default <= value <= 100000:
            raise ValueError(f"minimums.{key} must be an integer >= {default}")
    job = dict(job)
    job["minimums"] = {"train_rows_per_class": minimums.get("train_rows_per_class", 1 if tiny else 10),
                       "holdout_rows_per_class": minimums.get("holdout_rows_per_class", 5),
                       "good_only_rows": minimums.get("good_only_rows", 20)}
    seed = job.get("seed", 20261124)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("INVALID_SEED")
    job["seed"] = seed
    job["max_candidates"] = max_candidates
    if not isinstance(job.get("allow_good_only", False), bool):
        raise ValueError("allow_good_only must be boolean")
    return job, approvals, manifest_path


def compute_training_fingerprint(job, approvals):
    recipe = {"schema": "overnight26_training_recipe_v1", "exercise": job["exercise"],
              "manifest_sha256": job["manifest_sha256"],
              "approvals": {key: approvals[key] for key in sorted(approvals)},
              "feature_schema": job["feature_schema"], "feature_dimension": job["feature_dimension"],
              "extractor_sha256": job["extractor_sha256"], "seed": job.get("seed", 20261124),
              "max_candidates": job.get("max_candidates", 3), "minimums": job.get("minimums", {}),
              "allow_good_only": job.get("allow_good_only", False),
              "tiny_source_experiment": job.get("tiny_source_experiment", False),
              "rf_configs": list(DEFAULT_RF_CONFIGS), "sklearn": EXPECTED_SKLEARN,
              "source_quality_counts_before_extraction": job.get("source_quality_counts_before_extraction"),
              "test_previously_inspected": job.get("test_previously_inspected", False),
              "worker_sha256": file_sha(__file__)}
    return object_sha(recipe), recipe


def _true(value):
    return str(value).strip().lower() in {"1", "true", "yes"}


def read_manifest(job, approvals, manifest_path):
    dimension = job["feature_dimension"]
    required = {"sample_id", "source_id", "source_label", "source_group", "original_id", "media_sha256"}
    feature_columns = [f"f{i}" for i in range(dimension)]
    rows = []
    raw_labels, mapped_labels, rejected = Counter(), Counter(), Counter()
    groups = UnionFind()
    families = UnionFind()
    first_token = {}
    source_group_tokens = defaultdict(set)
    incomplete_group_sources = set()
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.union(feature_columns).issubset(reader.fieldnames):
            raise ValueError("FEATURE_MANIFEST_HEADER_MISMATCH")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("DUPLICATE_MANIFEST_COLUMN")
        for index, row in enumerate(reader):
            if index >= MAX_ROWS:
                raise ValueError("MANIFEST_ROW_LIMIT")
            if None in row or any(row.get(key) is None for key in required):
                raise ValueError(f"MALFORMED_MANIFEST_ROW:{index}")
            source_id = row["source_id"]
            if source_id not in approvals:
                raise ValueError("MANIFEST_SOURCE_NOT_APPROVED")
            if row.get("exercise") and row["exercise"] != job["exercise"]:
                raise ValueError("CROSS_EXERCISE_MANIFEST_ROW")
            approval = approvals[source_id]
            label = row["source_label"]
            quality = approval["label_map"].get(label, "UNKNOWN")
            raw_labels[(source_id, label)] += 1
            mapped_labels[quality] += 1
            group_value = row["source_group"].strip()
            if group_value and "allowed_source_groups" in approval and group_value not in approval["allowed_source_groups"]:
                raise ValueError(f"UNAPPROVED_SOURCE_GROUP: {source_id}/{group_value}")
            group_verified = approval.get("group_ids_reviewed") is True and bool(group_value)
            group_token = (source_id + "::group::" + group_value) if group_verified else (source_id + "::unknown_source_context")
            if not group_verified:
                incomplete_group_sources.add(source_id)
            source_group_tokens[source_id].add(group_token)
            groups.root(group_token)
            families.root(index)
            person_id = row.get("person_id", "").strip()
            person_verified = approval.get("person_ids_reviewed") is True and bool(person_id)
            if person_verified:
                namespace = str(approval.get("person_namespace") or source_id)
                groups.join(group_token, namespace + "::person::" + person_id)
            item = {"sample_id": row["sample_id"].strip(), "source_id": source_id, "source_label": label,
                    "quality": quality, "group_token": group_token, "original_id": row["original_id"].strip(),
                    "media_sha256": row["media_sha256"].strip().lower(), "x": None, "feature_hash": None,
                    "person_id": person_id, "person_verified": person_verified,
                    "group_verified": group_verified, "ambiguous": _true(row.get("ambiguous", "false")),
                    "invalid_reason": None, "source_row_index": index}
            if not item["sample_id"]:
                raise ValueError("EMPTY_SAMPLE_ID")
            if item["media_sha256"] and not SHA_PATTERN.fullmatch(item["media_sha256"]):
                raise ValueError("INVALID_MEDIA_SHA256")
            try:
                vector = np.asarray([float(row[key]) for key in feature_columns], dtype=np.float32)
                if vector.shape != (dimension,) or not np.isfinite(vector).all():
                    item["invalid_reason"] = "nonfinite_features"
                else:
                    item["x"] = vector
                    item["feature_hash"] = hashlib.sha256(vector.tobytes()).hexdigest()
            except (TypeError, ValueError, OverflowError):
                item["invalid_reason"] = "nonnumeric_features"
            if item["invalid_reason"]:
                rejected[item["invalid_reason"]] += 1
            tokens = [("sample", source_id, item["sample_id"])]
            if item["original_id"]:
                tokens.append(("original", source_id, item["original_id"]))
            if item["media_sha256"]:
                tokens.append(("media", item["media_sha256"]))
            if item["feature_hash"]:
                tokens.append(("feature", item["feature_hash"]))
            for token in tokens:
                if token in first_token:
                    other = first_token[token]
                    families.join(index, other)
                    groups.join(group_token, rows[other]["group_token"])
                else:
                    first_token[token] = index
            rows.append(item)
    # A recording ID missing on even one row can refer to any recording from
    # that source. Conservatively keep the whole source on the same side.
    for source_id in incomplete_group_sources:
        tokens = sorted(source_group_tokens[source_id])
        for token in tokens[1:]:
            groups.join(tokens[0], token)
    family_rows = defaultdict(list)
    for index, item in enumerate(rows):
        family_rows[families.root(index)].append(item)
    clean = []
    conflict_families = unknown_families = ambiguous_families = invalid_families = duplicates_removed = 0
    for members in family_rows.values():
        qualities = {item["quality"] for item in members}
        if {"GOOD", "BAD"}.issubset(qualities):
            conflict_families += 1
            continue
        if any(item["ambiguous"] for item in members):
            ambiguous_families += 1
            continue
        if not qualities <= {"GOOD", "BAD"}:
            unknown_families += 1
            continue
        valid = [item for item in members if item["x"] is not None]
        if not valid:
            invalid_families += 1
            continue
        # One deterministic representative per original/augmentation family.
        # It is chosen without model performance or split membership.
        chosen = min(valid, key=lambda r: (r["source_id"], r["sample_id"], r["feature_hash"]))
        chosen = dict(chosen)
        chosen["group"] = groups.root(chosen["group_token"])
        chosen["y"] = 0 if chosen["quality"] == "GOOD" else 1
        chosen["family_size"] = len(members)
        chosen["all_person_ids_verified"] = all(r["person_verified"] for r in members)
        chosen["all_recording_ids_verified"] = all(r["group_verified"] for r in members)
        clean.append(chosen)
        duplicates_removed += len(members) - 1
    clean.sort(key=lambda r: (r["group"], r["source_id"], r["sample_id"]))
    audit = {"manifest_rows": len(rows), "mapped_before_filter_counts": dict(mapped_labels),
             "source_label_counts": [{"source_id": key[0], "source_label": key[1], "rows": count}
                                      for key, count in sorted(raw_labels.items())],
             "invalid_feature_counts": dict(rejected), "clean_unique_rows": len(clean),
             "clean_class_counts": class_counts([r["y"] for r in clean]),
             "connected_source_groups": len({r["group"] for r in clean}),
             "conflicting_GOOD_BAD_families_excluded": conflict_families,
             "unknown_or_deferred_families_excluded": unknown_families,
             "ambiguous_families_excluded": ambiguous_families,
             "no_valid_features_families_excluded": invalid_families,
             "duplicate_or_augmentation_rows_removed": duplicates_removed,
             "sources_collapsed_for_missing_or_unverified_groups": sorted(incomplete_group_sources),
             "deduplication": "Connected original IDs, exact media SHA256, and exact final float32 feature SHA256; one representative; conflicting family wholly excluded",
             "unknown_labels_forced_into_GOOD_or_BAD": False,
             "raw_media_or_features_written_to_output": False,
             "source_quality_counts_before_extraction": job.get("source_quality_counts_before_extraction")}
    return clean, audit


def class_counts(labels):
    values = Counter(int(y) for y in labels)
    return {"GOOD": values.get(0, 0), "BAD": values.get(1, 0)}


def arrays(records, dimension):
    if not records:
        return np.empty((0, dimension), np.float32), np.empty(0, np.int64)
    return np.asarray([r["x"] for r in records], np.float32), np.asarray([r["y"] for r in records], np.int64)


def _split_sizes(total, parts):
    target = max(1, round(total * 0.2))
    options = {1, 2, target, max(1, math.ceil(total * 0.25)), max(1, math.ceil(total / 3))}
    options.update({max(1, target - 1), target + 1})
    if parts == 2:
        return [(size,) for size in sorted(options, key=lambda n: (abs(n - total * 0.2), n)) if 0 < size < total]
    pairs = [(test, validation) for test in options for validation in options if test + validation < total]
    return sorted(pairs, key=lambda pair: (abs(pair[0] - total * 0.2) + abs(pair[1] - total * 0.2), pair))


def _find_group_assignment(records, parts, seed, minimum_train, minimum_holdout):
    by_group = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    for row in records:
        by_group[row["group"]][row["y"]] += 1
    identifiers = sorted(by_group)
    if any(sum(by_group[g][label] > 0 for g in identifiers) < parts for label in (0, 1)):
        return None, 0
    counts = np.asarray([by_group[g] for g in identifiers])
    generator = np.random.RandomState(seed)
    attempts = 0
    for sizes in _split_sizes(len(identifiers), parts):
        for _ in range(96):
            attempts += 1
            order = generator.permutation(len(identifiers))
            test_ids = order[:sizes[0]]
            if parts == 3:
                validation_ids = order[sizes[0]:sum(sizes)]
                train_ids = order[sum(sizes):]
            else:
                validation_ids = np.empty(0, dtype=np.int64)
                train_ids = order[sizes[0]:]
            if np.min(counts[train_ids].sum(axis=0)) < minimum_train:
                continue
            if np.min(counts[test_ids].sum(axis=0)) < minimum_holdout:
                continue
            if parts == 3 and np.min(counts[validation_ids].sum(axis=0)) < minimum_holdout:
                continue
            return {"train": {identifiers[i] for i in train_ids},
                    "validation": {identifiers[i] for i in validation_ids},
                    "test": {identifiers[i] for i in test_ids}}, attempts
    return None, attempts


def split_records(job, records):
    groups_by_class = {name: len({r["group"] for r in records if r["y"] == label})
                       for label, name in ((0, "GOOD"), (1, "BAD"))}
    all_groups = {r["group"] for r in records}
    mapping = None
    attempts = 0
    has_both = set(r["y"] for r in records) == {0, 1}
    if has_both and job.get("tiny_source_experiment"):
        mode = "FIT_ONLY_TINY_INSTRUCTIONAL_SOURCE_UNVALIDATED"
    elif has_both:
        minimums = job["minimums"]
        mapping, attempted = _find_group_assignment(records, 3, job["seed"],
                                                    minimums["train_rows_per_class"], minimums["holdout_rows_per_class"])
        attempts += attempted
        if mapping is not None:
            mode = "TRAIN_VALIDATION_TEST_SOURCE_GROUPS"
        else:
            mapping, attempted = _find_group_assignment(records, 2, job["seed"],
                                                        minimums["train_rows_per_class"], minimums["holdout_rows_per_class"])
            attempts += attempted
            mode = "FIXED_CONFIG_TRAIN_TEST_SOURCE_GROUPS" if mapping is not None else "FIT_ONLY_UNVALIDATED"
    else:
        mode = "FIT_ONLY_GOOD_REFERENCE_UNVALIDATED"
    if mapping is None:
        mapping = {"train": all_groups, "validation": set(), "test": set()}
    split = {side: [r for r in records if r["group"] in selected] for side, selected in mapping.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if mapping[a] & mapping[b]:
            raise AssertionError("GROUP_LEAKAGE")
        if {r["feature_hash"] for r in split[a]} & {r["feature_hash"] for r in split[b]}:
            raise AssertionError("EXACT_FEATURE_LEAKAGE")
    def membership(rows):
        return object_sha(sorted((r["source_id"], r["sample_id"], r["feature_hash"]) for r in rows))
    report = {"mode": mode, "group_count_by_class": groups_by_class,
              "counts": {side: class_counts([r["y"] for r in rows]) for side, rows in split.items()},
              "rows": {side: len(rows) for side, rows in split.items()},
              "groups": {side: sorted(values) for side, values in mapping.items()},
              "membership_sha256": {side: membership(rows) for side, rows in split.items()},
              "assignment_attempts_based_only_on_class_coverage": attempts,
              "random_frame_split_used": False, "original_frame_augmentations_split_across_sides": False,
              "test_used_for_parameter_or_threshold_selection": False,
              "test_used_for_final_refit": False, "train_only_feature_scaling": "no learned scaler is used",
              "person_independence_verified_from_supplied_ids": bool(split["test"]) and all(r["all_person_ids_verified"] for r in records),
              "all_recording_ids_verified_from_supplied_review": bool(records) and all(r["all_recording_ids_verified"] for r in records),
              "unknown_identity_is_not_independent_person_evidence": True,
              "test_previously_inspected": job.get("test_previously_inspected", False),
              "holdout_meaning": "A source/group diagnostic of provider labels; not independent RGB technique or injury-risk accuracy",
              "independent_RGB_quality_accuracy": None}
    return split, report


def metrics(y, predicted, scope):
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    totals = matrix.sum(axis=1)
    return {"scope": scope, "n": int(len(y)), "class_counts": class_counts(y),
            "accuracy": float(np.mean(np.asarray(y) == np.asarray(predicted))),
            "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, labels=[0, 1], average="macro", zero_division=0)),
            "confusion_matrix_GOOD_BAD": matrix.tolist(),
            "GOOD_recall": float(matrix[0, 0] / totals[0]) if totals[0] else None,
            "BAD_recall": float(matrix[1, 1] / totals[1]) if totals[1] else None,
            "independent_RGB_quality_accuracy": None}


def _atomic_model(path, bundle):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    joblib.dump(bundle, temporary, compress=3)
    os.replace(temporary, path)


def _checkpoint(out, fingerprint, state, **updates):
    state.update(updates)
    save_json(out / "worker_checkpoint.json", {"schema": "overnight26_worker_checkpoint_v1",
              "training_fingerprint": fingerprint, "updated_utc": utc_now(), **state})


def _blocked_result(out, exercise, status, fingerprint, **details):
    result = {"exercise": exercise, "status": status, "actually_fitted_models": 0,
              "actually_fitted": False, "fit_executed": False, "training_fingerprint": fingerprint,
              "model_path": None, "heldout_metrics": None, "independent_accuracy": None,
              "independent_RGB_quality_accuracy": None, "original_models_modified": False,
              "original26_validated_completion_increment": 0, **details}
    save_json(out / "training_result.json", result)
    return result


def _cached_result(out, fingerprint):
    path = out / "training_result.json"
    if not path.is_file():
        return None
    previous = json.loads(path.read_text(encoding="utf-8"))
    if previous.get("training_fingerprint") != fingerprint or previous.get("status") not in {
        "TRAINED_NEW_CANDIDATE", "CACHED_CANDIDATE_REUSED"
    }:
        return None
    model = out / "model.joblib"
    if not model.is_file() or file_sha(model) != previous.get("model_sha256"):
        raise ValueError("CACHED_CANDIDATE_HASH_MISMATCH")
    previous.update({"status": "CACHED_CANDIDATE_REUSED", "actually_fitted_models": 0,
                     "actually_fitted": False, "fit_executed": False, "cached_candidates_reused": 1,
                     "newly_trained_exercises": 0, "candidate_configs_fitted": 0, "test_prediction_calls": 0,
                     "heldout_metrics_reused_from_previous_artifact": True,
                     "model_artifact_previously_fitted": True, "legacy_model_pickle_loaded": False})
    save_json(path, previous)
    return previous


def train_job(job_path, output_dir, work_dir):
    started = time.monotonic()
    job, approvals, manifest_path = load_contract(job_path)
    if sklearn.__version__ != EXPECTED_SKLEARN:
        raise RuntimeError(f"Use scikit-learn {EXPECTED_SKLEARN}, found {sklearn.__version__}")
    out, work = Path(output_dir).resolve(), Path(work_dir).resolve()
    if inside(out, work) or inside(work, out):
        raise ValueError("PERSISTENT_OUTPUT_AND_TEMPORARY_WORK_MUST_BE_DISJOINT")
    if is_drive_path(work):
        raise ValueError("WORK_DIR_MUST_NOT_BE_IN_DRIVE")
    if inside(manifest_path, out):
        raise ValueError("RAW_FEATURES_MUST_NOT_BE_INSIDE_PERSISTENT_OUTPUT")
    fingerprint, recipe = compute_training_fingerprint(job, approvals)
    if out.exists() and any(out.iterdir()):
        cached = _cached_result(out, fingerprint)
        if cached is not None:
            print(json.dumps(cached, ensure_ascii=False, allow_nan=False), flush=True)
            return cached
        raise ValueError("OUTPUT_NOT_EMPTY: preserve partial results and use a new attempt directory")
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    budget = Budget(job, started=started)
    state = {"exercise": job["exercise"], "stage": "READING_REVIEWED_FEATURE_ROWS", "actually_fitted_models": 0,
             "fit_calls_started": 0, "test_prediction_calls": 0, "saved_candidate_available": False}
    _checkpoint(out, fingerprint, state)
    save_json(out / "training_recipe.json", recipe)
    if budget.expired():
        return _blocked_result(out, job["exercise"], "BUDGET_EXPIRED_BEFORE_TRAINING", fingerprint)
    print(f"[{job['exercise']}] Reading exact reviewed source labels and deduplicating original frames", flush=True)
    records, audit = read_manifest(job, approvals, manifest_path)
    save_json(out / "training_audit.json", audit)
    split, split_report = split_records(job, records)
    save_json(out / "split_report.json", split_report)
    raw_classes = audit["mapped_before_filter_counts"]
    clean_counts = audit["clean_class_counts"]
    available = {r["y"] for r in records}
    if not records or 0 not in available:
        return _blocked_result(out, job["exercise"], "BLOCKED_NO_CLEAN_GOOD_ROWS", fingerprint, audit=audit)
    good_only = available == {0}
    if good_only:
        bad_ever_present = raw_classes.get("BAD", 0) > 0 or any("BAD" in a["label_map"].values() for a in approvals.values())
        counts_before = job.get("source_quality_counts_before_extraction") or {}
        if isinstance(counts_before, dict):
            bad_ever_present = bad_ever_present or counts_before.get("BAD", 0) > 0
        if bad_ever_present:
            return _blocked_result(out, job["exercise"], "BLOCKED_MISSING_BAD_AFTER_FILTERING", fingerprint, audit=audit)
        if not job.get("allow_good_only", False) or not all(a.get("quality_availability") == "GOOD_ONLY" for a in approvals.values()):
            return _blocked_result(out, job["exercise"], "BLOCKED_GOOD_ONLY_NOT_REVIEWED_AND_ENABLED", fingerprint, audit=audit)
        if clean_counts["GOOD"] < job["minimums"]["good_only_rows"]:
            return _blocked_result(out, job["exercise"], "BLOCKED_TOO_FEW_GOOD_REFERENCE_ROWS", fingerprint, audit=audit)
    elif min(split_report["counts"]["train"].values()) < job["minimums"]["train_rows_per_class"]:
        return _blocked_result(out, job["exercise"], "BLOCKED_TOO_FEW_UNIQUE_TRAIN_ROWS_PER_CLASS", fingerprint, audit=audit)
    X_train, y_train = arrays(split["train"], job["feature_dimension"])
    X_val, y_val = arrays(split["validation"], job["feature_dimension"])
    X_test, y_test = arrays(split["test"], job["feature_dimension"])
    has_validation = len(y_val) > 0
    configs = list(DEFAULT_RF_CONFIGS[:job["max_candidates"]]) if has_validation else [DEFAULT_RF_CONFIGS[0]]
    tiny = bool(job.get("tiny_source_experiment"))
    if tiny and not good_only:
        configs = [{"n_estimators": 64, "max_depth": 3, "min_samples_leaf": 1, "bootstrap": False}]
    if good_only:
        configs = [{"n_estimators": 300, "max_samples": "auto", "contamination": "auto"}]
    group_sizes = Counter(r["group"] for r in split["train"])
    weights = np.asarray([len(X_train) / (len(group_sizes) * group_sizes[r["group"]]) for r in split["train"]], np.float64)
    mode = "GOOD_ONLY_ANOMALY" if good_only else "SUPERVISED_GOOD_BAD"
    _checkpoint(out, fingerprint, state, stage="FITTING", mode=mode, candidates_planned=len(configs))
    selected_model, selected_config, selected_index = None, None, None
    best_value = -float("inf")
    trials = []
    for index, config in enumerate(configs):
        if budget.expired():
            break
        if good_only:
            parameters = {**config, "random_state": job["seed"], "n_jobs": 2}
            model = IsolationForest(**parameters)
        else:
            parameters = {**config, "max_features": "sqrt", "class_weight": "balanced_subsample",
                          "random_state": job["seed"], "n_jobs": 2}
            model = RandomForestClassifier(**parameters)
        _checkpoint(out, fingerprint, state, current_candidate_index=index,
                    fit_calls_started=state["fit_calls_started"] + 1)
        print(f"[{job['exercise']}] Fitting candidate {index + 1}/{len(configs)} on {len(y_train)} train rows", flush=True)
        if good_only:
            model.fit(X_train)
        else:
            model.fit(X_train, y_train, sample_weight=weights)
        _checkpoint(out, fingerprint, state, actually_fitted_models=state["actually_fitted_models"] + 1,
                    stage="CANDIDATE_FITTED")
        validation = metrics(y_val, model.predict(X_val), "VALIDATION_SOURCE_GROUP_DIAGNOSTIC_FOR_SELECTION") if has_validation else None
        value = validation["balanced_accuracy"] if validation else 0.0
        trials.append({"index": index, "parameters": parameters, "validation_metrics": validation,
                       "fit_completed": True, "test_evaluated": False})
        if selected_model is None or value > best_value:
            selected_model, selected_config, selected_index = model, parameters, index
            best_value = value
            _atomic_model(out / "checkpoint_model.joblib", {
                "classifier": model, "schema": job["feature_schema"], "exercise": job["exercise"], "mode": mode,
                "metadata": {"status": "PARTIAL_TRAINING_CHECKPOINT", "training_fingerprint": fingerprint,
                             "candidate_index": index, "feature_size": job["feature_dimension"], "test_metrics": None}})
            _checkpoint(out, fingerprint, state, saved_candidate_available=True,
                        checkpoint_model_sha256=file_sha(out / "checkpoint_model.joblib"), selected_candidate_index=index)
        save_json(out / "candidate_selection.json", {"selection": "validation balanced accuracy; first config wins ties" if has_validation else "fixed first configuration; no tuning",
                                                     "trials": trials, "selected_candidate_index": selected_index})
    if selected_model is None:
        return _blocked_result(out, job["exercise"], "BUDGET_EXPIRED_BEFORE_FIRST_FIT", fingerprint)
    heldout = None
    majority = None
    budget_exhausted = budget.expired()
    if len(y_test) and not budget_exhausted and not good_only:
        # This call occurs after model selection. It cannot change that selection.
        prediction = selected_model.predict(X_test)
        heldout = metrics(y_test, prediction, "UNTOUCHED_IN_THIS_JOB_SOURCE_GROUP_TEST_DIAGNOSTIC")
        _checkpoint(out, fingerprint, state, stage="TEST_EVALUATED", test_prediction_calls=1)
        majority_label = int(np.argmax(np.bincount(y_train, minlength=2)))
        majority = metrics(y_test, np.full_like(y_test, majority_label), "TRAIN_MAJORITY_BASELINE_ON_SAME_GROUP_TEST")
    candidate_status = "TRAINED_SOURCE_GROUP_DIAGNOSTIC" if heldout is not None else "TRAINED_UNVALIDATED"
    if tiny:
        candidate_status = "TRAINED_TINY_INSTRUCTIONAL_DEMO_UNVALIDATED"
    if good_only:
        candidate_status = "TRAINED_GOOD_ONLY_REFERENCE_UNVALIDATED"
    if budget_exhausted:
        candidate_status += "_BUDGET_STOP"
    metadata = {"exercise": job["exercise"], "status": candidate_status, "mode": mode,
                "created_utc": utc_now(), "training_fingerprint": fingerprint,
                "feature_schema": job["feature_schema"], "schema": job["feature_schema"],
                "feature_size": job["feature_dimension"], "dtype": "float32",
                "extractor_sha256": job["extractor_sha256"],
                "input_contract": job.get("input_contract", "The exact feature schema and extractor SHA in the reviewed manifest"),
                "input_unit": job.get("input_unit", "one pose feature row"),
                "source_approvals": approvals, "source_manifest_sha256": job["manifest_sha256"],
                "class_map": {"0": "GOOD", "1": "BAD"} if not good_only else {"1": "GOOD_REFERENCE_LIKE", "-1": "OUTLIER_UNKNOWN_QUALITY"},
                "trained_with_any_BAD": not good_only, "outlier_means_proven_BAD": False,
                "synthetic_BAD_used": any(a.get("media_domain") == "author_rendered_instruction" for a in approvals.values()),
                "synthetic_BAD_generated_by_runner": False, "unknown_labels_forced_into_classes": False,
                "tiny_source_experiment": tiny,
                "source_media_domains": sorted({a.get("media_domain", "recorded_human_data") for a in approvals.values()}),
                "demonstration_only": tiny,
                "production_ready": False,
                "probabilities_calibrated": False, "bad_probability_threshold": 0.5 if not good_only else None,
                "decision_rule": "RandomForest predict argmax; tie chooses GOOD" if not good_only else "IsolationForest +1 reference-like; -1 unknown-quality outlier",
                "model_algorithm": type(selected_model).__name__, "hyperparameters": selected_config,
                "candidate_configurations_fitted": state["actually_fitted_models"],
                "candidate_configurations_planned": len(configs), "selected_candidate_index": selected_index,
                "selection_uses_test": False, "full_dataset_refit_performed": False,
                "validation_metrics": trials[selected_index]["validation_metrics"],
                "heldout_metrics": heldout, "train_majority_baseline": majority,
                "test_prediction_calls_for_selected_model": state["test_prediction_calls"],
                "training_fit_accuracy": None, "independent_accuracy": None,
                "independent_RGB_quality_accuracy": None,
                "deployment_status": "EXPERIMENTAL_CANDIDATE_NOT_AUTO_REPLACED",
                "original26_validated_completion_increment": 0,
                "training_audit": audit, "split": split_report,
                "fit_sample_weight_rule": "one total equal weight per connected source group before RF balanced_subsample" if not good_only else "unweighted GOOD-only reference fit",
                "original_models_modified": False, "legacy_models_loaded": False,
                "raw_features_or_media_saved_to_output": False,
                "budget_exhausted": budget_exhausted,
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "sklearn": sklearn.__version__, "joblib": joblib.__version__},
                "worker_sha256": file_sha(__file__)}
    model_path = out / "model.joblib"
    _atomic_model(model_path, {"classifier": selected_model, "metadata": metadata, "schema": job["feature_schema"],
                               "exercise": job["exercise"], "mode": mode})
    # Only this newly created, exact own artifact is loaded. Holdout rows are
    # not re-predicted during serialization checks.
    reloaded = joblib.load(model_path)
    roundtrip_X = X_train[:min(128, len(X_train))]
    labels_match = np.array_equal(selected_model.predict(roundtrip_X), reloaded["classifier"].predict(roundtrip_X))
    if good_only:
        before, after = selected_model.score_samples(roundtrip_X), reloaded["classifier"].score_samples(roundtrip_X)
    else:
        before, after = selected_model.predict_proba(roundtrip_X), reloaded["classifier"].predict_proba(roundtrip_X)
    scores_match = np.allclose(before, after, rtol=1e-12, atol=1e-12)
    if not labels_match or not scores_match:
        raise RuntimeError("OWN_ARTIFACT_ROUNDTRIP_FAILED")
    metadata["roundtrip"] = {"rows": len(roundtrip_X), "rows_origin": "training only",
                             "labels_equal": bool(labels_match), "scores_allclose": bool(scores_match),
                             "rtol": 1e-12, "atol": 1e-12, "max_score_difference": float(np.max(np.abs(before - after)))}
    metadata["model_sha256"] = file_sha(model_path)
    metadata["elapsed_seconds"] = time.monotonic() - started
    save_json(out / "metadata.json", metadata)
    shutil.copyfile(Path(__file__).resolve(), out / "overnight_train_worker.py")
    result = {"exercise": job["exercise"], "status": "TRAINED_NEW_CANDIDATE", "candidate_status": candidate_status,
              "mode": mode, "actually_fitted_models": state["actually_fitted_models"], "actually_fitted": True,
              "fit_executed": True, "newly_trained_exercises": 1, "candidate_configs_fitted": state["actually_fitted_models"],
              "total_fitted_candidates_in_artifact": state["actually_fitted_models"],
              "training_fingerprint": fingerprint, "model_path": str(model_path), "model_sha256": metadata["model_sha256"],
              "feature_schema": job["feature_schema"], "feature_size": job["feature_dimension"],
              "train_rows": len(y_train), "validation_rows": len(y_val), "heldout_rows": len(y_test),
              "clean_class_counts": clean_counts, "connected_source_groups": audit["connected_source_groups"],
              "heldout_metrics": heldout, "independent_accuracy": None, "independent_RGB_quality_accuracy": None,
              "original26_validated_completion_increment": 0, "test_prediction_calls": state["test_prediction_calls"],
              "roundtrip_verified": True, "budget_exhausted": budget_exhausted,
              "original_models_modified": False, "legacy_model_pickle_loaded": False,
              "elapsed_seconds": metadata["elapsed_seconds"]}
    save_json(out / "training_result.json", result)
    checkpoint = out / "checkpoint_model.joblib"
    if checkpoint.is_file():
        checkpoint.unlink()
    _checkpoint(out, fingerprint, state, stage="COMPLETE", result_status=result["status"],
                candidate_status=candidate_status, model_sha256=metadata["model_sha256"])
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-json", "--job", dest="job_json", type=Path, required=True)
    parser.add_argument("--output-dir", "--output", dest="output_dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = train_job(args.job_json, args.output_dir, args.work_dir)
        if result.get("status", "").startswith("BLOCKED_"):
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    except Exception as error:
        # A failed invocation never invents a completed training count. An
        # earlier stage checkpoint still records fits that really completed.
        print(f"WORKER_FAILED: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
