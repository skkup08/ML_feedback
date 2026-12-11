"""Export verified fitted tree specifications to built-in-only TensorFlow Lite.

No fit, dataset download, pickle loading, or training occurs in this program.
Input is a float32 feature vector, not RGB pixels or unordered landmarks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import tensorflow as tf

from raw_split_folding import fold_float32_splits


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def prepare_folded_arrays(spec, arrays):
    """Fold the saved monotone float32 preprocessing into raw-feature cuts.

    A binary search over *every finite float32 value*, not an affine
    approximation, preserves sklearn's subtract/writeback/divide/writeback.
    Median imputation remains a float32 raw-domain replacement.
    """
    raw_dim = int(spec["raw_input_dim"])
    selected = arrays["selected_feature_indices"].astype(np.int32)
    forest_to_selected = arrays["forest_to_selected_feature"].astype(np.int32)
    final_raw = selected[forest_to_selected]
    center = np.zeros(len(final_raw), np.float64)
    scale = np.ones(len(final_raw), np.float64)
    fills = np.zeros(raw_dim, np.float32)
    has_imputer = False
    scaler_count = 0
    for step in spec["preprocessing"]:
        if step["class"] == "SimpleImputer":
            if has_imputer or scaler_count or step.get("add_indicator"):
                raise ValueError("Unsupported imputer ordering or indicators")
            stats = arrays[step["statistics_key"]]
            if len(stats) != len(selected):
                raise ValueError("Imputer statistics do not match selected input")
            fills[selected] = stats.astype(np.float32)
            has_imputer = True
        elif step["class"] in ("StandardScaler", "RobustScaler"):
            scaler_count += 1
            if scaler_count != 1:
                raise ValueError("Only one saved scaler is supported")
            center = arrays[step["center_key"]].astype(np.float64)
            scale = arrays[step["scale_key"]].astype(np.float64)
            if step.get("param_cast_to_input_dtype", False):
                center = center.astype(np.float32).astype(np.float64)
                scale = scale.astype(np.float32).astype(np.float64)
            if len(center) != len(final_raw) or len(scale) != len(final_raw):
                raise ValueError("Scaler does not match forest feature domain")
        else:
            raise ValueError("Unreviewed preprocessing step: " + step["class"])
    n = len(arrays["children_left"])
    internal = arrays["children_left"] != np.arange(n)
    sf = arrays["split_features"].astype(np.int32)
    split_raw = np.zeros(n, np.int32)
    cuts = np.zeros(n, np.float32)
    split_raw[internal] = final_raw[sf[internal]]
    cuts[internal] = fold_float32_splits(
        arrays["split_thresholds"][internal],
        center[sf[internal]],
        scale[sf[internal]],
    )
    float_max = float(np.finfo(np.float32).max)
    finite_upper = fold_float32_splits(np.full(len(final_raw), float_max), center, scale)
    finite_lower_exclusive = fold_float32_splits(
        np.full(len(final_raw), np.nextafter(-np.float64(float_max), -np.inf)), center, scale
    )
    return {
        "selected": selected,
        "split_raw": split_raw,
        "raw_cuts": cuts,
        "imputer_fill": fills,
        "has_imputer": has_imputer,
        "final_raw": final_raw,
        "finite_upper": finite_upper,
        "finite_lower_exclusive": finite_lower_exclusive,
        "center": center,
        "scale": scale,
        "internal_nodes": int(internal.sum()),
        "folding": "exact_float32_domain_binary_search_v1",
    }


class TreeFeatureModel(tf.Module):
    def __init__(self, spec, arrays, folded):
        super().__init__()
        self.spec = spec
        self.roots = tf.constant(arrays["tree_root_offsets"], tf.int32)
        self.left = tf.constant(arrays["children_left"], tf.int32)
        self.right = tf.constant(arrays["children_right"], tf.int32)
        self.features = tf.constant(folded["split_raw"], tf.int32)
        self.cuts = tf.constant(folded["raw_cuts"], tf.float32)
        self.selected = tf.constant(folded["selected"], tf.int32)
        self.fill = tf.constant(folded["imputer_fill"], tf.float32)
        self.final_raw = tf.constant(folded["final_raw"], tf.int32)
        # Keep infinity sentinels out of the converted constant comparisons:
        # converter canonicalization can saturate an infinite comparison bound.
        self.upper_active = tf.constant(np.isfinite(folded["finite_upper"]), tf.bool)
        self.lower_active = tf.constant(np.isfinite(folded["finite_lower_exclusive"]), tf.bool)
        self.finite_upper = tf.constant(np.where(np.isfinite(folded["finite_upper"]), folded["finite_upper"], 0), tf.float32)
        self.finite_lower_exclusive = tf.constant(np.where(np.isfinite(folded["finite_lower_exclusive"]), folded["finite_lower_exclusive"], 0), tf.float32)
        self.has_imputer = folded["has_imputer"]
        self.values = tf.constant(arrays["leaf_values"].astype(np.float32), tf.float32)
        # High-precision fixed-point sums decide the class; display scores stay
        # float32. No quantization of splits or model training is performed.
        self.decision_scale = float(2**44)
        value_scaled = np.rint(arrays["leaf_values"] * self.decision_scale)
        worst_sum = float(np.abs(value_scaled).max()) * int(spec["tree_count"])
        if worst_sum >= np.iinfo(np.int64).max * 0.9:
            raise ValueError("Fixed-point accumulator could overflow")
        self.decision_values = tf.constant(value_scaled.astype(np.int64), tf.int64)
        if spec["algorithm"] == "IsolationForest" and spec["threshold"] is not None:
            threshold = float(spec["threshold"])
            denominator = float(spec["isolation_denominator"])
            cut = -denominator * math.log2(-threshold) if denominator else 0.0
            self.decision_cut = tf.constant(int(math.ceil(cut * self.decision_scale)), tf.int64)
        elif spec["algorithm"] == "RandomForestClassifier":
            cut = float(spec["threshold"]) * int(spec["tree_count"])
            self.decision_cut = tf.constant(int(round(cut * self.decision_scale)), tf.int64)
        self.serve = tf.function(
            self._serve,
            input_signature=[tf.TensorSpec([1, int(spec["raw_input_dim"])], tf.float32, name="features")],
            autograph=False,
        )

    def _serve(self, features):
        x = tf.reshape(features, [int(self.spec["raw_input_dim"])])
        chosen = tf.gather(x, self.selected)
        finite = tf.less_equal(tf.abs(chosen), tf.constant(np.finfo(np.float32).max, tf.float32))
        nan = tf.not_equal(chosen, chosen)
        if self.has_imputer:
            no_inf = tf.reduce_all(tf.logical_or(finite, nan))
            coverage = tf.reduce_mean(tf.cast(finite, tf.float32))
            valid = tf.logical_and(no_inf, coverage >= tf.constant(0.6, tf.float32))
            x = tf.where(tf.not_equal(x, x), self.fill, x)
        else:
            valid = tf.reduce_all(finite)
        # A raw value may be finite while the original saved scaler would
        # overflow. Such input is rejected instead of producing a posture label.
        final_x = tf.gather(x, self.final_raw)
        scaled_finite = tf.reduce_all(tf.logical_and(
            tf.logical_or(tf.logical_not(self.lower_active), final_x > self.finite_lower_exclusive),
            tf.logical_or(tf.logical_not(self.upper_active), final_x <= self.finite_upper)
        ))
        valid = tf.logical_and(valid, scaled_finite)
        nodes = self.roots
        # Leaves self-loop. All trees run in parallel, with static bounded depth.
        for _ in range(int(self.spec["max_depth"])):
            values = tf.gather(x, tf.gather(self.features, nodes))
            go_left = tf.less_equal(values, tf.gather(self.cuts, nodes))
            nodes = tf.where(go_left, tf.gather(self.left, nodes), tf.gather(self.right, nodes))
        leaves = tf.gather(self.values, nodes)
        precise_sum = tf.reduce_sum(tf.gather(self.decision_values, nodes), axis=0)
        if self.spec["algorithm"] == "IsolationForest":
            denominator = float(self.spec["isolation_denominator"])
            if denominator:
                score = -tf.pow(tf.constant(2.0, tf.float32), -tf.reduce_sum(leaves[:, 0]) / tf.constant(denominator, tf.float32))
            else:
                score = tf.constant(-0.5, tf.float32)
            if self.spec["auxiliary_only"]:
                label = tf.constant(2, tf.int32)
            elif denominator:
                label = tf.cast(precise_sum[0] < self.decision_cut, tf.int32)
            else:
                label = tf.cast(score < tf.constant(self.spec["threshold"], tf.float32), tf.int32)
        elif self.spec["algorithm"] == "RandomForestClassifier":
            score = tf.reduce_mean(leaves[:, 1])
            if ">=" in self.spec["decision_rule"]:
                label = tf.cast(precise_sum[1] >= self.decision_cut, tf.int32)
            else:
                label = tf.cast(precise_sum[1] > self.decision_cut, tf.int32)
        else:
            raise ValueError("Unsupported algorithm")
        label = tf.where(valid, label, tf.constant(2, tf.int32))
        score = tf.where(valid, score, tf.constant(float("nan"), tf.float32))
        return {
            "score": tf.reshape(score, [1]),
            "class_id": tf.reshape(label, [1]),
            "input_valid": tf.reshape(tf.cast(valid, tf.int32), [1]),
        }


def validate_tflite(blob, spec_dir, prefix=""):
    interpreter = tf.lite.Interpreter(model_content=blob, num_threads=1)
    interpreter.allocate_tensors()
    run = interpreter.get_signature_runner("serving_default")
    inp = np.load(spec_dir / (prefix + "probe_inputs.npz"), allow_pickle=False)
    ref = np.load(spec_dir / (prefix + "reference_predictions.npz"), allow_pickle=False)
    X = inp["raw_features"].astype(np.float32, copy=False)
    expected_scores, expected_class, valid = ref["scores"], ref["class_ids"], ref["valid_rows"]
    scores, labels, valid_got, times = [], [], [], []
    for row in X:
        started = time.perf_counter()
        r = run(features=row[None, :])
        times.append((time.perf_counter() - started) * 1000)
        scores.append(float(r["score"][0]))
        labels.append(int(r["class_id"][0]))
        valid_got.append(bool(r["input_valid"][0]))
    scores, labels, valid_got = np.array(scores), np.array(labels), np.array(valid_got)
    finite_score = valid & np.isfinite(expected_scores)
    error = np.abs(scores[finite_score] - expected_scores[finite_score])
    score_ok = bool(np.allclose(scores[finite_score], expected_scores[finite_score], atol=2e-6, rtol=2e-6))
    bad_classes = np.flatnonzero(labels != expected_class)
    bad_valid = np.flatnonzero(valid_got != valid)
    invalid_scores_are_nan = bool(np.isnan(scores[~valid]).all())
    result = {
        "samples": int(len(X)),
        "valid_samples": int(valid.sum()),
        "invalid_samples": int((~valid).sum()),
        "class_mismatch_count": int(len(bad_classes)),
        "input_validity_mismatch_count": int(len(bad_valid)),
        "score_max_abs_error": float(error.max()) if len(error) else None,
        "score_atol": 2e-6,
        "score_rtol": 2e-6,
        "score_tolerance_passed": score_ok,
        "invalid_scores_are_nan": invalid_scores_are_nan,
        "class_agreement": float(np.mean(labels == expected_class)),
        "median_inference_ms_this_cpu": float(np.median(times)),
        "max_inference_ms_this_cpu": float(np.max(times)),
        "passed": score_ok and not len(bad_classes) and not len(bad_valid) and invalid_scores_are_nan,
        "posture_accuracy_test": False,
    }
    if len(bad_classes):
        result["mismatches"] = [{"index": int(i), "expected_class": int(expected_class[i]), "actual_class": int(labels[i]), "expected_score": float(expected_scores[i]) if np.isfinite(expected_scores[i]) else None, "actual_score": float(scores[i]) if np.isfinite(scores[i]) else None} for i in bad_classes[:20]]
    return result


def flatbuffer_ops(blob):
    from tensorflow.lite.python import schema_py_generated as schema
    m = schema.Model.GetRootAsModel(blob, 0)
    op_names = {v: k for k, v in vars(schema.BuiltinOperator).items() if isinstance(v, int)}
    rows = []
    for i in range(m.OperatorCodesLength()):
        op = m.OperatorCodes(i)
        code = max(op.BuiltinCode(), op.DeprecatedBuiltinCode())
        custom = op.CustomCode()
        rows.append({"name": op_names.get(code, str(code)), "version": op.Version(), "custom": custom.decode() if custom else None})
    if any(x["custom"] or x["name"] == "CUSTOM" for x in rows):
        raise ValueError("Export contains a custom/Flex operator")
    return rows


def input_fingerprint(spec_path):
    from raw_split_folding import __file__ as folding_path
    paths = [spec_path, spec_path.parent / "arrays.npz", spec_path.parent / "probe_inputs.npz", spec_path.parent / "reference_predictions.npz", Path(__file__), Path(folding_path)]
    paths += [p for p in (spec_path.parent / "real_probe_inputs.npz", spec_path.parent / "real_reference_predictions.npz") if p.exists()]
    record = {p.name: sha256(p) for p in paths}
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def check_scaled_overflow_guard(blob, spec, folded):
    from raw_split_folding import transform_float32
    interpreter = tf.lite.Interpreter(model_content=blob, num_threads=1)
    interpreter.allocate_tensors()
    run = interpreter.get_signature_runner("serving_default")
    rows = []
    for value in (np.finfo(np.float32).max, -np.finfo(np.float32).max):
        x = np.full(int(spec["raw_input_dim"]), value, dtype=np.float32)
        expected_valid = bool(np.isfinite(transform_float32(x[folded["final_raw"]], folded["center"], folded["scale"])).all())
        result = run(features=x[None, :])
        observed_valid = bool(result["input_valid"][0])
        observed_class = int(result["class_id"][0])
        rows.append({"input": "positive_float32_max" if value > 0 else "negative_float32_max", "expected_numeric_valid": expected_valid, "actual_numeric_valid": observed_valid, "class_id": observed_class, "passed": expected_valid == observed_valid and (expected_valid or observed_class == 2)})
    return {"passed": all(r["passed"] for r in rows), "checks": rows, "posture_accuracy_test": False}


def convert_one(spec_path, output_root):
    spec_dir = spec_path.parent
    spec = json.loads(spec_path.read_text())
    for file_key, sha_key in [("arrays_file", "array_file_sha256"), ("probe_inputs_file", "probe_file_sha256"), ("reference_predictions_file", "reference_file_sha256")]:
        if sha256(spec_dir / spec[file_key]) != spec[sha_key]:
            raise ValueError("Specification input hash mismatch: " + file_key)
    arrays = dict(np.load(spec_dir / spec["arrays_file"], allow_pickle=False))
    folded = prepare_folded_arrays(spec, arrays)
    model = TreeFeatureModel(spec, arrays, folded)
    converter = tf.lite.TFLiteConverter.from_concrete_functions([model.serve.get_concrete_function()], model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.optimizations = []
    blob = converter.convert()
    if blob[4:8] != b"TFL3":
        raise ValueError("Not a TFLite flatbuffer")
    ops = flatbuffer_ops(blob)
    generated = validate_tflite(blob, spec_dir)
    real = validate_tflite(blob, spec_dir, "real_") if (spec_dir / "real_probe_inputs.npz").exists() else None
    overflow = check_scaled_overflow_guard(blob, spec, folded)
    passed = generated["passed"] and (real is None or real["passed"]) and overflow["passed"]
    report = {
        "model_id": spec["model_id"], "exercise": spec["exercise"],
        "status": "TFLITE_CONVERSION_VERIFIED" if passed else "CONVERSION_PARITY_FAILED",
        "source_model_sha256": spec["source_model_sha256"],
        "tflite_sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob),
        "tensorflow_version": tf.__version__, "builtin_only": True, "operators": ops,
        "raw_input_dim": spec["raw_input_dim"], "input_shape": [1, spec["raw_input_dim"]],
        "input_dtype": "float32", "output_classes": spec["output_class_map"],
        "generated_numeric_conversion_checks": generated, "existing_source_feature_conversion_checks": real,
        "model_retrained": False, "independent_posture_accuracy": None,
        "scaler_split_folding": folded["folding"],
        "invalid_input_class": 2, "invalid_input_score": None,
        "video_aggregation_embedded": False,
        "conversion_input_fingerprint": input_fingerprint(spec_path),
        "scaled_overflow_guard_checks": overflow,
        "class_id_authoritative": True,
        "score_is_display_only_for_thresholding": True,
        "universal_prediction_identity_proven": False,
    }
    dest = output_root / spec["model_id"]
    dest.mkdir(parents=True, exist_ok=True)
    dump_json(dest / "conversion_report.json", report)
    if not passed:
        (dest / "FAILED_CANDIDATE.tflite").write_bytes(blob)
        return report
    (dest / "model.tflite").write_bytes(blob)
    contract = dict(spec)
    for key in ("source_model_path", "arrays_file", "tree_arrays", "array_file_sha256", "probe_inputs_file", "reference_predictions_file", "probe_file_sha256", "reference_file_sha256"):
        contract.pop(key, None)
    for key in list(contract):
        if key.startswith("real_probe") and ("file" in key or "sha" in key):
            contract.pop(key)
    contract["preprocessing"] = [
        {k: v for k, v in step.items() if not k.endswith("_key")}
        for step in spec["preprocessing"]
    ]
    contract.update({"tflite_sha256": report["tflite_sha256"], "signature": "serving_default", "input": {"name": "features", "shape": [1, spec["raw_input_dim"]], "dtype": "float32", "preprocessing_already_embedded": ["feature_mask", "saved_imputation_if_present", "saved_scaler"], "caller_must_compute_pose_feature_schema": spec["feature_schema"]}, "outputs": {"class_id": {"shape": [1], "dtype": "int32", "map": spec["output_class_map"], "authoritative": True}, "score": {"shape": [1], "dtype": "float32", "meaning": spec["score_interpretation"], "calibrated_probability": False, "recreate_class_from_rounded_score": False}, "input_valid": {"shape": [1], "dtype": "int32", "meaning": "numeric_feature_guard_only_not_pose_or_exercise_verification"}}, "post_training_int8_quantization": False, "class_accumulation": "int64 sum of leaf values rounded at 2**44; conversion agreement tested, universal equality not claimed", "builtin_only": True, "conversion_verified": True, "independent_posture_accuracy_verified": False, "scaler_handling": "exact raw-float32 split folding; do not scale the input twice", "scaled_overflow_policy": "UNCERTAIN with input_valid=0 when saved scaler would produce nonfinite features", "class_id_authoritative": True})
    contract["outputs"]["score"]["invalid_numeric_value"] = "NaN; JSON examples serialize this as null"
    dump_json(dest / "contract.json", contract)
    # A small generated runtime example is useful for app integration; it is
    # explicitly not a photograph, a human motion, or an accuracy test.
    inp = np.load(spec_dir / "probe_inputs.npz", allow_pickle=False)
    ref = np.load(spec_dir / "reference_predictions.npz", allow_pickle=False)
    idx = int(np.flatnonzero(ref["valid_rows"])[0])
    dump_json(dest / "example_features.json", {"model_id": spec["model_id"], "feature_schema": spec["feature_schema"], "purpose": "generated_numeric_runtime_check_only", "features": inp["raw_features"][idx].astype(float).tolist(), "expected_class_id": int(ref["class_ids"][idx]), "expected_score": float(ref["scores"][idx])})
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", type=Path, default=Path(__file__).parent / "specs")
    ap.add_argument("--output", type=Path, default=Path(__file__).parent / "converted")
    ap.add_argument("--model-id")
    ap.add_argument("--skip-complete", action="store_true")
    args = ap.parse_args()
    reports = []
    paths = sorted(args.specs.glob("*/spec.json"))
    if args.model_id:
        paths = [p for p in paths if p.parent.name == args.model_id]
        if not paths:
            raise SystemExit("Unknown model id")
    for p in paths:
        cached = args.output / p.parent.name / "conversion_report.json"
        if args.skip_complete and cached.exists():
            r = json.loads(cached.read_text())
            model_path = cached.parent / "model.tflite"
            if r["status"] == "TFLITE_CONVERSION_VERIFIED" and model_path.is_file() and sha256(model_path) == r.get("tflite_sha256") and r.get("conversion_input_fingerprint") == input_fingerprint(p) and (cached.parent / "contract.json").is_file():
                reports.append(r)
                print(json.dumps({"model": p.parent.name, "status": "REUSED_VERIFIED_EXPORT"}), flush=True)
                continue
        try:
            r = convert_one(p, args.output)
        except Exception as e:
            import traceback
            r = {"model_id": p.parent.name, "status": "EXPORT_FAILED", "error": str(e), "traceback": traceback.format_exc()}
            dump_json(args.output / p.parent.name / "conversion_report.json", r)
        reports.append(r)
        print(json.dumps({k: r.get(k) for k in ["model_id", "status", "bytes", "generated_numeric_conversion_checks", "existing_source_feature_conversion_checks", "error"]}, ensure_ascii=False), flush=True)
    dump_json(args.output / "conversion_summary.json", {"models": reports, "success_count": sum(r["status"] == "TFLITE_CONVERSION_VERIFIED" for r in reports), "attempt_count": len(reports), "fit_calls": 0})


if __name__ == "__main__":
    main()
