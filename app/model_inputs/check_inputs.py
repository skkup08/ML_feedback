"""Run with Python and NumPy. Optional first argument: path to AI_Gym_22.tflite."""
from pathlib import Path
import json
import sys
import numpy as np
from preprocessing import head_features, hsipu2_native680_features, mped_features, overnight_features, side_geometry

ROOT = Path(__file__).resolve().parent

def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))

def prepare(exercise, data):
    """On failure, skip inference. Never substitute a zero feature vector."""
    key = exercise["signature_key"]
    profile = exercise["profile"]
    if profile == "native680":
        if "hsipu2_native" not in data:
            raise ValueError("requires_native_HSiPu2_10_frames")
        feat, _ = hsipu2_native680_features.native_to_features(data["hsipu2_native"])
    else:
        a = np.asarray(data["mediapipe"], dtype=np.float32)
        w, h = data["width"], data["height"]
        if a.shape != (33, 4) or not np.isfinite(a).all() or not (w > 0 and h > 0):
            raise ValueError("invalid_pose_or_dimensions")
        if profile == "side5":
            if data.get("side_view") is not True:
                raise ValueError("side_view_required")
            feat, reason = side_geometry.side_geometry(a, w, h), "unusable_side"
        elif profile == "mped24":
            feat, reason = mped_features.frame_feature(a, key)
        elif profile == "head34":
            feat, reason = head_features.frame_feature(a, key, w, h)
        elif profile == "body24":
            feat, reason = overnight_features.frame_feature(a, key, w, h)
        else:
            raise ValueError("unknown_profile")
        if feat is None:
            raise ValueError(reason)
    x = np.asarray(feat, np.float32).reshape(1, -1)
    if list(x.shape) != exercise["shape"] or not np.isfinite(x).all():
        raise ValueError("invalid_features")
    return x

def main():
    spec = read("input_spec.json")
    samples, expected = read("examples/raw.json"), read("examples/expected_features.json")
    keys = {e["signature_key"] for e in spec["exercises"]}
    assert len(keys) == 22
    model = None
    if len(sys.argv) > 1:
        from ai_edge_litert.interpreter import Interpreter
        model = Interpreter(model_path=sys.argv[1])
        assert set(model.get_signature_list()) == keys
    for e in spec["exercises"]:
        key, profile = e["signature_key"], e["profile"]
        assert len(spec["profiles"][profile]["feature_order"]) == e["shape"][1]
        x = prepare(e, samples)
        np.testing.assert_allclose(x, expected[profile], atol=1e-5, rtol=0)
        if model is not None:
            run = model.get_signature_runner(key)
            details = run.get_input_details()["features"]
            assert list(details["shape"]) == e["shape"] and details["dtype"] == np.float32
            out = run(features=x)
            assert set(out) == set(spec["outputs"])
            assert out["status"][0].decode("utf-8") == spec["class_id_map"][str(int(out["class_id"][0]))]
            assert out["feedback_ko"][0].decode("utf-8")
    print("22/22 preprocessing checks passed.")
    print("22/22 model interface checks passed." if model is not None else "TFLite was not run.")

if __name__ == "__main__":
    main()
