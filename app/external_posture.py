"""Run a posture classifier from Exercise_9_TFLite.zip on extracted features."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

MODELS = {
    "squat": 132,
    "benchpress": 132,
    "deadlift": 132,
    "overhead_press": 10,
    "bicep_curl": 36,
}


def read_asset(archive, filename):
    matches = [entry for entry in archive.namelist() if Path(entry).name == filename]
    if len(matches) != 1:
        raise ValueError(f"Expected one {filename} in the model bundle")
    return archive.read(matches[0])


class PostureModel:
    def __init__(self, bundle, exercise):
        from ai_edge_litert.interpreter import Interpreter

        self.feature_count = MODELS[exercise]
        with ZipFile(bundle) as archive:
            content = read_asset(archive, exercise + ".tflite")
            metadata = json.loads(read_asset(archive, exercise + "_labels.json"))
        self.feature_names = tuple(metadata["input_features"])
        self.labels = tuple(metadata["output_labels"])
        if len(self.feature_names) != self.feature_count or len(set(self.feature_names)) != self.feature_count:
            raise ValueError("The model's feature list does not match its input contract")
        if not self.labels or [entry["index"] for entry in self.labels] != list(range(len(self.labels))):
            raise ValueError("Output labels must follow the model's score order")
        self.interpreter = Interpreter(model_content=content, num_threads=2)
        self.run = self.interpreter.get_signature_runner()

    def predict(self, features):
        if isinstance(features, dict):
            if set(features) != set(self.feature_names):
                raise ValueError("The feature names must match the model's labels JSON")
            features = [features[name] for name in self.feature_names]
        values = np.asarray(features, dtype=np.float32)
        if values.shape != (self.feature_count,) or not np.isfinite(values).all():
            raise ValueError(f"Expected {self.feature_count} finite features")
        scores = self.run(landmarks=values[None, :])["probabilities"]
        if scores.shape != (1, len(self.labels)) or not np.isfinite(scores).all():
            raise ValueError("Unexpected model output")
        index = int(scores[0].argmax())
        return {**self.labels[index], "probability": float(scores[0, index])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--exercise", required=True, choices=MODELS)
    parser.add_argument("--features", required=True, type=Path)
    args = parser.parse_args()
    model = PostureModel(args.bundle, args.exercise)
    features = json.loads(args.features.read_text(encoding="utf-8"))
    print(json.dumps(model.predict(features), ensure_ascii=False))


if __name__ == "__main__":
    main()
