"""Export a new Overnight26 24D RF candidate without training or replacing it.

The outer process uses the standard library only. It starts one pinned
scikit-learn process to read our own hash-checked model and one separate
TensorFlow process to convert the neutral tree arrays. Feature/probe arrays
and even failed .tflite candidates stay in temporary work storage.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


SUPPORTED_SCHEMAS = {"expanded26_pose17_xy34_aspect_v1": 34, "overnight26_pose12_xy24_aspect_v1": 24, "mped_supervised_pose12_xy24_v1": 24, "hsipu2_opaque17_xy_rmscenter_score_mask_10frames_v1": 680}
EXPECTED_SKLEARN = "1.6.1"
EXPECTED_TENSORFLOW = "2.20.0"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def inside(path, root):
    return path == root or root in path.parents


def require_temp(path):
    if any(inside(path, root) for root in (Path("/content/drive"), Path("/content/gdrive"))):
        raise ValueError("EXPORT_FEATURE_ARRAYS_AND_PROBES_MUST_REMAIN_TEMPORARY")


def read_own_candidate(candidate_dir):
    directory = Path(candidate_dir).resolve()
    metadata_path, result_path, model_path = (directory / name for name in ("metadata.json", "training_result.json", "model.joblib"))
    if not all(path.is_file() for path in (metadata_path, result_path, model_path)):
        raise ValueError("OWN_CANDIDATE_FILES_MISSING")
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("status") not in {"TRAINED_NEW_CANDIDATE", "CACHED_CANDIDATE_REUSED"} or not result.get("roundtrip_verified"):
        raise ValueError("CANDIDATE_NOT_COMPLETED_AND_ROUNDTRIP_CHECKED")
    actual_sha = digest(model_path)
    if actual_sha != meta.get("model_sha256") or actual_sha != result.get("model_sha256"):
        raise ValueError("OWN_MODEL_SHA_MISMATCH")
    worker_path = Path(__file__).with_name("overnight_train_worker.py")
    if meta.get("worker_sha256") != digest(worker_path):
        raise ValueError("NOT_A_MODEL_FROM_THIS_VERIFIED_OVERNIGHT_WORKER")
    if meta.get("training_fingerprint") != result.get("training_fingerprint"):
        raise ValueError("MODEL_RECIPE_IDENTITY_MISMATCH")
    supported = (meta.get("model_algorithm") == "RandomForestClassifier"
                 and meta.get("mode") == "SUPERVISED_GOOD_BAD"
                 and SUPPORTED_SCHEMAS.get(meta.get("feature_schema")) == meta.get("feature_size"))
    return meta, result, model_path, supported


def _forest_arrays(model, np):
    dimension = int(model.n_features_in_)
    arrays = {"selected_feature_indices": np.arange(dimension, dtype=np.int32),
              "forest_to_selected_feature": np.arange(dimension, dtype=np.int32)}
    roots, lefts, rights, features, thresholds, values, depths, samples, node_counts = ([] for _ in range(9))
    offset = max_depth = 0
    for tree in model.estimators_:
        tr = tree.tree_
        n = int(tr.node_count)
        roots.append(offset)
        node_counts.append(n)
        internal = tr.children_left >= 0
        depth = np.zeros(n, dtype=np.int32)
        for node in range(n):
            if internal[node]:
                depth[tr.children_left[node]] = depth[node] + 1
                depth[tr.children_right[node]] = depth[node] + 1
        max_depth = max(max_depth, int(depth.max()))
        indices = np.arange(n, dtype=np.int32) + offset
        lefts.append(np.where(internal, tr.children_left + offset, indices).astype(np.int32))
        rights.append(np.where(internal, tr.children_right + offset, indices).astype(np.int32))
        features.append(np.where(internal, tr.feature, 0).astype(np.int32))
        thresholds.append(tr.threshold.astype(np.float64))
        value = np.asarray(tr.value[:, 0, :], dtype=np.float64)
        value = value / value.sum(axis=1, keepdims=True)
        if not np.isfinite(value).all():
            raise ValueError("NONFINITE_RF_LEAF_PROBABILITY")
        values.append(value)
        depths.append(depth)
        samples.append(tr.n_node_samples.astype(np.int32))
        offset += n
    arrays.update(tree_root_offsets=np.asarray(roots, dtype=np.int32),
                  tree_node_counts=np.asarray(node_counts, dtype=np.int32),
                  children_left=np.concatenate(lefts), children_right=np.concatenate(rights),
                  split_features=np.concatenate(features), split_thresholds=np.concatenate(thresholds),
                  leaf_values=np.concatenate(values), node_depths=np.concatenate(depths),
                  node_samples=np.concatenate(samples))
    return arrays, len(roots), offset, max_depth


def _write_probe_reference(directory, prefix, X, kinds, model, np):
    valid = np.isfinite(X).all(axis=1)
    scores = np.full(len(X), np.nan, dtype=np.float64)
    labels = np.full(len(X), 2, dtype=np.int32)
    if valid.any():
        probability = model.predict_proba(X[valid])
        scores[valid] = probability[:, 1]
        labels[valid] = model.predict(X[valid]).astype(np.int32)
    np.savez_compressed(directory / (prefix + "probe_inputs.npz"), raw_features=X,
                        probe_kinds=np.asarray(kinds, dtype="U48"))
    np.savez_compressed(directory / (prefix + "reference_predictions.npz"), scores=scores,
                        class_ids=labels, valid_rows=valid)


def extract_stage(request):
    import warnings
    import joblib
    import numpy as np
    import sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.exceptions import InconsistentVersionWarning

    if sklearn.__version__ != EXPECTED_SKLEARN:
        raise ValueError(f"EXPORT_REQUIRES_SKLEARN_{EXPECTED_SKLEARN}, found {sklearn.__version__}")
    meta, result, model_path, supported = read_own_candidate(request["candidate_dir"])
    if not supported:
        return {"status": "EXPORT_NOT_SUPPORTED", "reason": "This route exports only reviewed direct-RF schemas with a matching native feature contract", "fit_calls": 0}
    if meta.get("versions", {}).get("sklearn") != EXPECTED_SKLEARN:
        raise ValueError("SOURCE_MODEL_SKLEARN_VERSION_MISMATCH")
    # This exact own model SHA and its worker origin were checked before load.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or type(bundle.get("classifier")) is not RandomForestClassifier:
        raise ValueError("ONLY_OWN_DIRECT_RANDOM_FOREST_SUPPORTED_NO_PIPELINES")
    model = bundle["classifier"]
    dimension = int(meta["feature_size"])
    schema = meta["feature_schema"]
    if model.n_features_in_ != dimension or not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("SOURCE_RF_INPUT_OR_CLASS_ORDER_MISMATCH")
    for key in ("exercise", "feature_schema", "feature_size", "extractor_sha256", "training_fingerprint", "worker_sha256"):
        if bundle.get("metadata", {}).get(key) != meta.get(key):
            raise ValueError("MODEL_METADATA_CONTRACT_MISMATCH:" + key)
    if not meta.get("source_approvals") or meta.get("synthetic_BAD_generated_by_runner") is not False:
        raise ValueError("REVIEWED_SOURCE_PROVENANCE_REQUIRED")
    arrays, trees, nodes, max_depth = _forest_arrays(model, np)
    directory = Path(request["spec_dir"]).resolve()
    require_temp(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "arrays.npz", **arrays)
    rng = np.random.default_rng(20261125)
    probes = [np.zeros(dimension, np.float32), np.ones(dimension, np.float32), -np.ones(dimension, np.float32)]
    kinds = ["generated_zeros", "generated_ones", "generated_minus_ones"]
    for i in range(200):
        probes.append(rng.normal(0, (0.001, 0.05, 0.25, 1.0, 3.0, 10.0)[i % 6], dimension).astype(np.float32))
        kinds.append("generated_random_numeric_probe")
    internal = np.flatnonzero(arrays["children_left"] != np.arange(nodes))
    selected = internal[np.linspace(0, len(internal) - 1, min(128, len(internal)), dtype=int)] if len(internal) else []
    for node in selected:
        feature = int(arrays["split_features"][node])
        boundary = np.float32(arrays["split_thresholds"][node])
        for value in (np.nextafter(boundary, np.float32(-np.inf)), boundary,
                      np.nextafter(boundary, np.float32(np.inf))):
            probe = np.zeros(dimension, np.float32)
            probe[feature] = value
            probes.append(probe)
            kinds.append("source_split_boundary_numeric_probe")
    for feature in range(dimension):
        for value, label in ((np.nan, "nan"), (np.inf, "positive_inf"), (-np.inf, "negative_inf")):
            probe = np.zeros(dimension, np.float32)
            probe[feature] = value
            probes.append(probe)
            kinds.append("invalid_" + label)
    for sign in (1, -1):
        probes.append(np.full(dimension, sign * np.finfo(np.float32).max, dtype=np.float32))
        kinds.append("finite_float32_extreme")
    _write_probe_reference(directory, "", np.asarray(probes, np.float32), kinds, model, np)
    real_rows = 0
    if request.get("feature_manifest"):
        manifest = Path(request["feature_manifest"]).resolve()
        require_temp(manifest)
        expected_sha = request.get("feature_manifest_sha256")
        if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            raise ValueError("REAL_CONVERSION_PROBE_MANIFEST_SHA_REQUIRED")
        if digest(manifest) != expected_sha or expected_sha != meta.get("source_manifest_sha256"):
            raise ValueError("REAL_CONVERSION_PROBE_MANIFEST_IDENTITY_MISMATCH")
        real = []
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not set(f"f{i}" for i in range(dimension)).issubset(reader.fieldnames or []):
                raise ValueError("REAL_CONVERSION_PROBE_COLUMNS_MISSING")
            for row in reader:
                try:
                    feature_row = np.asarray([float(row[f"f{i}"]) for i in range(dimension)], dtype=np.float32)
                except (ValueError, TypeError, OverflowError):
                    continue
                real.append(feature_row)
                if len(real) >= 512:
                    break
        if real:
            real_rows = len(real)
            _write_probe_reference(directory, "real_", np.asarray(real, np.float32),
                                   ["source_feature_numeric_conversion_only"] * real_rows, model, np)
    model_id = meta["exercise"] + "_overnight_" + meta["model_sha256"][:12]
    spec = {
        "schema_version": "exercise_tflite_neutral_tree_spec_v1", "model_id": model_id,
        "exercise": meta["exercise"], "variant": "new_overnight_source_label_candidate",
        "role": "instructional_demonstration_candidate" if meta.get("demonstration_only") else "supervised_candidate",
        "demonstration_only": bool(meta.get("demonstration_only")),
        "tiny_source_experiment": bool(meta.get("tiny_source_experiment")),
        "source_media_domains": meta.get("source_media_domains", []),
        "production_ready": False,
        "family": "expanded26_reviewed_direct_rf", "algorithm": "RandomForestClassifier",
        "source_model_path": str(model_path), "source_model_sha256": meta["model_sha256"],
        "sklearn_version": sklearn.__version__, "raw_input_dim": dimension, "selected_feature_count": dimension,
        "forest_input_dim": dimension, "feature_schema": schema, "feature_extractor_sha256": meta["extractor_sha256"],
        "rgb_supported": False, "input_unit": "one already extracted and validated pose feature row, not RGB pixels",
        "input_dtype": "float32", "preprocessing": [], "mask_key": "selected_feature_indices",
        "arrays_file": "arrays.npz", "tree_count": trees, "total_nodes": nodes, "max_depth": max_depth,
        "split_feature_domain": "raw supplied schema-specific vector; no learned scaler", "split_threshold_dtype": "float64",
        "leaf_self_loop": True, "isolation_denominator": None, "threshold": 0.5,
        "threshold_source": "RandomForest predict argmax on classes [0,1]", "decision_rule": "BAD iff bad_score > threshold; tie is GOOD",
        "output_class_map": {"0": "GOOD", "1": "BAD", "2": "UNCERTAIN"}, "source_class_map": meta["class_map"],
        "auxiliary_only": False, "score_interpretation": "RandomForest BAD class vote probability; uncalibrated",
        "score_probability_calibrated": False, "finite_input_rule": "all feature values finite",
        "preprocessing_guard_scope": "Numeric validity only; caller checks pose visibility, equipment, exercise identity, and source feature schema",
        "video_aggregation_embedded": False, "probe_inputs_file": "probe_inputs.npz",
        "reference_predictions_file": "reference_predictions.npz", "probe_count": len(probes),
        "probe_semantics": "Generated numeric equivalence checks, not human posture labels or model training",
        "real_source_probe_rows": real_rows, "real_source_probe_semantics": "Numerical conversion only, no labels consumed, no model selection or independent accuracy test",
        "model_retrained": False, "fit_calls": 0, "independent_posture_accuracy": None,
        "default_selected": False, "rgb_extractor": {"schema": schema, "sha256": meta["extractor_sha256"]},
        "input_limitation": "Requires the exact saved feature schema and extractor; same dimension is not enough. HSiPu2 native input has no RGB adapter.",
        "original_runtime_contract": {"input_contract": meta.get("input_contract"), "input_unit": meta.get("input_unit"),
                                      "feature_schema": schema, "feature_size": dimension, "extractor_sha256": meta["extractor_sha256"],
                                      "training_fingerprint": meta["training_fingerprint"], "candidate_status": meta["status"],
                                      "source_approvals": meta["source_approvals"], "independent_RGB_quality_accuracy": None},
    }
    for filename_key, digest_key in (("arrays_file", "array_file_sha256"), ("probe_inputs_file", "probe_file_sha256"),
                                      ("reference_predictions_file", "reference_file_sha256")):
        spec[digest_key] = digest(directory / spec[filename_key])
    if real_rows:
        spec["real_probe_inputs_sha256"] = digest(directory / "real_probe_inputs.npz")
        spec["real_reference_predictions_sha256"] = digest(directory / "real_reference_predictions.npz")
    save_json(directory / "spec.json", spec)
    return {"status": "NEUTRAL_SPEC_READY", "spec_path": str(directory / "spec.json"), "model_id": model_id,
            "algorithm": "RandomForestClassifier", "source_model_sha256": meta["model_sha256"],
            "random_numeric_probes": 200, "boundary_probe_count": len(selected) * 3,
            "invalid_numeric_probe_count": dimension * 3, "probe_count": len(probes), "real_source_probe_rows": real_rows,
            "fit_calls": 0}


def convert_stage(request):
    import tensorflow as tf
    if tf.__version__ != EXPECTED_TENSORFLOW:
        raise ValueError(f"EXPORT_REQUIRES_TENSORFLOW_{EXPECTED_TENSORFLOW}, found {tf.__version__}")
    from overnight_tflite_backend import convert_one
    spec_path = Path(request["spec_dir"]) / "spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    for filename, key in (("real_probe_inputs.npz", "real_probe_inputs_sha256"),
                          ("real_reference_predictions.npz", "real_reference_predictions_sha256")):
        path = spec_path.parent / filename
        if path.is_file() and digest(path) != spec.get(key):
            raise ValueError("OPTIONAL_REAL_PROBE_SHA_MISMATCH")
    report = convert_one(spec_path, Path(request["converted_dir"]))
    # tf.Module tracks dictionaries attached to the model. Its DictWrapper can
    # reach output_class_map; normalize through the Python JSON encoder before
    # the stage result is printed by the accelerated encoder.
    return json.loads(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def _process(stage, request_path, deps, timeout, log_path):
    env = os.environ.copy()
    path_parts = [str(Path(__file__).parent.resolve())]
    if deps:
        path_parts.insert(0, str(Path(deps).resolve()))
    # Do not inherit a different stage's NumPy/TensorFlow target installation.
    env["PYTHONPATH"] = os.pathsep.join(path_parts)
    env.update({"PYTHONNOUSERSITE": "1", "TF_CPP_MIN_LOG_LEVEL": "2",
                "TF_NUM_INTRAOP_THREADS": "2", "TF_NUM_INTEROP_THREADS": "1", "OMP_NUM_THREADS": "2"})
    command = [sys.executable, str(Path(__file__).resolve()), "--stage", stage, "--request", str(request_path)]
    with Path(log_path).open("w", encoding="utf-8") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=max(1.0, timeout), check=False)
    if process.returncode:
        tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-6000:]
        raise RuntimeError(f"{stage} process failed ({process.returncode}):\n{tail}")


def export_candidate(candidate_dir, output_dir, work_dir, sklearn_deps=None, tf_deps=None,
                     feature_manifest=None, feature_manifest_sha256=None, timeout_seconds=1800,
                     deadline_utc=None):
    started = time.monotonic()
    out, work = Path(output_dir).resolve(), Path(work_dir).resolve()
    candidate = Path(candidate_dir).resolve()
    require_temp(work)
    if inside(work, out) or inside(out, work) or work == candidate or inside(candidate, work) or inside(work, candidate):
        raise ValueError("EXPORT_WORK_MUST_BE_DISJOINT_FROM_PERSISTENT_CANDIDATE_AND_OUTPUT")
    if out == candidate or inside(candidate, out):
        raise ValueError("EXPORT_OUTPUT_MUST_NOT_REPLACE_TRAINING_OUTPUT")
    if not math.isfinite(float(timeout_seconds)) or timeout_seconds <= 0 or timeout_seconds > 28800:
        raise ValueError("timeout_seconds must be in (0,28800]")
    deadline = datetime.fromisoformat(deadline_utc.replace("Z", "+00:00")) if deadline_utc else None
    if deadline and deadline.tzinfo is None:
        raise ValueError("deadline_utc requires a timezone")
    def remaining():
        value = timeout_seconds - (time.monotonic() - started)
        if deadline:
            value = min(value, (deadline.astimezone(timezone.utc) - datetime.now(timezone.utc)).total_seconds())
        return value
    out.mkdir(parents=True, exist_ok=True)
    result = {"status": "EXPORT_NOT_STARTED", "fit_calls": 0, "model_retrained": False,
              "training_result_modified": False, "independent_posture_accuracy": None,
              "raw_features_or_probes_saved_to_output": False}
    try:
        meta, training, model_path, supported = read_own_candidate(candidate)
        result.update({"exercise": meta["exercise"], "source_model_sha256": meta["model_sha256"],
                       "training_fingerprint": meta["training_fingerprint"],
                       "demonstration_only": bool(meta.get("demonstration_only")),
                       "tiny_source_experiment": bool(meta.get("tiny_source_experiment")),
                       "source_media_domains": meta.get("source_media_domains", []),
                       "production_ready": False})
        if not supported:
            result.update(status="EXPORT_NOT_SUPPORTED", reason="Only approved direct RandomForest schemas are supported; unsupported models remain unchanged")
            save_json(out / "export_result.json", result)
            return result
        source_code_hashes = {name: digest(Path(__file__).with_name(name)) for name in
                              ("overnight_export_tflite.py", "overnight_tflite_backend.py", "raw_split_folding.py")}
        cached_path = out / "export_result.json"
        if cached_path.is_file():
            cached = json.loads(cached_path.read_text(encoding="utf-8"))
            if (cached.get("status") in {"TFLITE_CONVERSION_VERIFIED", "TFLITE_CACHED_REUSED"}
                    and cached.get("source_model_sha256") == meta["model_sha256"]
                    and cached.get("export_code_sha256") == source_code_hashes
                    and (out / "model.tflite").is_file()
                    and digest(out / "model.tflite") == cached.get("tflite_sha256")):
                cached["status"] = "TFLITE_CACHED_REUSED"
                cached["fit_calls"] = 0
                save_json(cached_path, cached)
                return cached
        if remaining() <= 0:
            result["status"] = "EXPORT_BUDGET_EXPIRED"
            save_json(out / "export_result.json", result)
            return result
        work.mkdir(parents=True, exist_ok=True)
        if any(work.iterdir()):
            raise ValueError("EXPORT_WORK_NOT_EMPTY: use a fresh temporary export work directory")
        request = {"candidate_dir": str(candidate), "spec_dir": str(work / "neutral_spec"),
                   "converted_dir": str(work / "converted"), "feature_manifest": str(feature_manifest) if feature_manifest else None,
                   "feature_manifest_sha256": feature_manifest_sha256}
        request_path = work / "export_request.json"
        save_json(request_path, request)
        _process("extract", request_path, sklearn_deps, remaining(), work / "extract.log")
        extracted = json.loads((work / "extract_result.json").read_text(encoding="utf-8"))
        if extracted.get("status") != "NEUTRAL_SPEC_READY":
            result.update(extracted)
        elif remaining() <= 0:
            result["status"] = "EXPORT_BUDGET_EXPIRED_AFTER_NEUTRAL_EXTRACTION"
        else:
            _process("convert", request_path, tf_deps, remaining(), work / "convert.log")
            converted = json.loads((work / "convert_result.json").read_text(encoding="utf-8"))
            result.update(converted)
            temporary_output = work / "converted" / extracted["model_id"]
            # Persist only verified weights and small contracts/reports. Never
            # copy arrays.npz, generated probes, raw features, or failed models.
            if converted.get("status") == "TFLITE_CONVERSION_VERIFIED":
                for name in ("model.tflite", "conversion_report.json", "contract.json"):
                    shutil.copyfile(temporary_output / name, out / name)
                contract = json.loads((out / "contract.json").read_text(encoding="utf-8"))
                contract["input"]["preprocessing_already_embedded"] = []
                contract["scaler_handling"] = "No scaler was learned; caller supplies the exact saved feature schema without extra scaling"
                contract["source_feature_extractor_sha256"] = meta["extractor_sha256"]
                contract["source_feature_contract"] = meta.get("input_contract")
                contract.update(demonstration_only=bool(meta.get("demonstration_only")),
                                tiny_source_experiment=bool(meta.get("tiny_source_experiment")),
                                source_media_domains=meta.get("source_media_domains", []), production_ready=False)
                save_json(out / "contract.json", contract)
                result["model_path"] = str(out / "model.tflite")
            else:
                save_json(out / "conversion_report.json", converted)
                result["model_path"] = None
            result["neutral_extraction_summary"] = extracted
        result["export_code_sha256"] = source_code_hashes
    except subprocess.TimeoutExpired as error:
        result.update(status="EXPORT_TIMEOUT", reason=str(error), model_path=None)
    except Exception as error:
        reason = str(error)
        status = "EXPORT_DEPENDENCY_UNAVAILABLE" if "No module named" in reason else "EXPORT_FAILED"
        result.update(status=status, reason=f"{type(error).__name__}: {reason}", model_path=None)
    result["elapsed_seconds"] = time.monotonic() - started
    result["fit_calls"] = 0
    result["model_retrained"] = False
    result["training_result_modified"] = False
    save_json(out / "export_result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("extract", "convert"))
    parser.add_argument("--request", type=Path)
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--sklearn-deps", type=Path)
    parser.add_argument("--tf-deps", type=Path)
    parser.add_argument("--feature-manifest", type=Path)
    parser.add_argument("--feature-manifest-sha256")
    parser.add_argument("--timeout-seconds", type=float, default=1800)
    parser.add_argument("--deadline-utc")
    args = parser.parse_args()
    if args.stage:
        if not args.request:
            parser.error("--request is required for internal stages")
        request = json.loads(args.request.read_text(encoding="utf-8"))
        result = extract_stage(request) if args.stage == "extract" else convert_stage(request)
        save_json(args.request.parent / (args.stage + "_result.json"), result)
    else:
        if not all((args.candidate_dir, args.output_dir, args.work_dir)):
            parser.error("--candidate-dir, --output-dir and --work-dir are required")
        result = export_candidate(args.candidate_dir, args.output_dir, args.work_dir,
                                  sklearn_deps=args.sklearn_deps, tf_deps=args.tf_deps,
                                  feature_manifest=args.feature_manifest,
                                  feature_manifest_sha256=args.feature_manifest_sha256,
                                  timeout_seconds=args.timeout_seconds, deadline_utc=args.deadline_utc)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
