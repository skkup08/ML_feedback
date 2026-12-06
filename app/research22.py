"""Research inference only. Features must come from the selected model's pipeline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).resolve().parents[1]
BASE = {m["id"]: m for m in json.loads((ROOT/"models/index.json").read_text("utf8"))["models"]}
PROFILE = json.loads((ROOT/"models/research22.json").read_text("utf8"))


class ResearchModel:
    def __init__(self, exercise, assets=None, original=False):
        self.exercise = exercise
        base = BASE[exercise]
        self.route = "original" if original else PROFILE["routes"][exercise]
        if self.route == "original":
            path = ROOT / base["model_path"]
            self.spec = base["interface"]
            checksum = base["sha256"]
        else:
            if assets is None:
                raise ValueError("Provide --assets, or use --original with original features")
            self.spec = PROFILE["assets"][self.route]
            path = Path(assets) / self.spec["filename"]
            checksum = self.spec["sha256"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Model checksum mismatch: {path.name}")
        self.iv = Interpreter(model_content=data)
        self.iv.allocate_tensors()
        self.input = self.iv.get_input_details()[0]
        self.shape = tuple(self.spec["input_shape"])
        if tuple(self.input["shape"]) != self.shape or self.input["dtype"] != np.float32:
            raise ValueError("Unexpected input contract")

    def predict(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.shape == self.shape[1:]:
            x = x[None]
        if x.shape != self.shape:
            raise ValueError(f"Expected {self.shape}, got {x.shape}")
        result = dict(exercise=self.exercise, model=self.route, research_only=True,
                      status="UNCERTAIN")
        if not np.isfinite(x).all() or not np.any(x):
            return dict(result, reason="invalid_features")
        if self.route == "flow":
            counts = x[0,:,4]
            if (np.any(counts != counts.round()) or np.any(x[0,:,[2,4,5,6,7]] < 0)
                    or not np.any((counts > 0) & (x[0,:,2] > 0))):
                return dict(result, reason="invalid_motion")
        elif self.route != "original":
            pose = x.reshape(33,4)
            required = ([11,12,23,24,25,26,27,28] if self.route == "squat"
                        else [11,12,13,14,15,16,23,24])
            points = pose[required]
            if (np.any(points[:,3] < 0.5) or np.any(pose[:,3] > 1)
                    or np.any(pose[:,3] < 0) or np.any(points[:,:2] < 0)
                    or np.any(points[:,:2] > 1) or not np.any(np.ptp(points[:,:2],axis=0))):
                return dict(result, reason="unusable_pose")

        iv = self.iv
        if self.route == "original" and "signature" in self.spec:
            out = iv.get_signature_runner(self.spec["signature"])(features=x)
            if not out["input_valid"].item() or not np.isfinite(out["score"]).all():
                return dict(result, reason="invalid_features")
            return dict(result, status=self.spec["class_id_map"][str(int(out["class_id"].item()))])

        iv.set_tensor(self.input["index"],x)
        iv.invoke()
        out = [iv.get_tensor(t["index"]).flatten() for t in iv.get_output_details()]
        if any(not np.isfinite(p).all() for p in out):
            return dict(result, reason="invalid_output")
        if self.route == "original":
            return dict(result, status="BAD" if out[0].item()>0.5 else "GOOD")
        if any(np.count_nonzero(p==p.max())!=1 for p in out):
            return dict(result, reason="tied_output")
        if self.route == "flow":
            if out[0].argmax() != self.spec["exercise_indices"][self.exercise]:
                return dict(result, reason="exercise_mismatch")
            return dict(result, status=["BAD","GOOD"][out[1].argmax()])
        k = out[0].argmax()
        return dict(result, status=self.spec["status"][k], label=self.spec["labels"][k])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exercise", choices=BASE)
    p.add_argument("features",type=Path,help="JSON array, not a video")
    p.add_argument("--original",action="store_true")
    p.add_argument("--assets",type=Path)
    args = p.parse_args()
    model = ResearchModel(args.exercise,args.assets,args.original)
    print(json.dumps(model.predict(json.loads(args.features.read_text("utf8")))))
