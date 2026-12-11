"""Compare CPU probabilities to the GRU equations on the upstream feature rows."""
import argparse
from pathlib import Path
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from tools.export_flow import scaler, weights


def reference(clips, w, mean, scale):
    seq = (clips - mean) / scale
    h = np.zeros((len(clips),64), np.float32)
    sigmoid = lambda x: 1 / (1 + np.exp(-x))
    for t in range(60):
        a,b,c = np.split(seq[:,t] @ w[0] + w[2][0], 3, axis=1)
        d,e,f = np.split(h @ w[1] + w[2][1], 3, axis=1)
        z = sigmoid(a+d)
        h = z*h + (1-z)*np.tanh(c+sigmoid(b+e)*f)
    h = np.maximum(h @ w[3] + w[4], 0)
    for j in (5,7):
        p = h @ w[j] + w[j+1]
        p = np.exp(p-p.max(1,keepdims=True))
        yield p / p.sum(1,keepdims=True)


def check(model, directory, w, mean, scale):
    clips, ids, labels = [np.load(directory/(name+".npy"),allow_pickle=False)
                          for name in ("X","exercise_labels","form_labels")]
    iv = Interpreter(str(model))
    iv.allocate_tensors()
    actual = [[],[]]
    for clip in clips:
        iv.set_tensor(iv.get_input_details()[0]["index"],clip[None])
        iv.invoke()
        for j,t in enumerate(iv.get_output_details()):
            actual[j].append(iv.get_tensor(t["index"])[0])
    outputs = [np.array(p) for p in actual]
    for expected,p in zip(reference(clips,w,mean,scale),outputs):
        print("Maximum probability difference", np.max(np.abs(expected-p)))
        np.testing.assert_allclose(expected,p,atol=1e-4,rtol=0)
        np.testing.assert_array_equal(expected.argmax(1),p.argmax(1))
    ex, form = [p.argmax(1) for p in outputs]
    print("source class, samples, exercise mismatch, both correct, good flagged bad")
    for j,name in enumerate(["cable_pullover","lat_pulldown","seated_cable_row"]):
        subset = ids==name
        ok = subset & (ex==j)
        print(name,subset.sum(),(subset & ~ok).sum(),(ok & (form==(labels=="good"))).sum(),
              (ok & (labels=="good") & (form==0)).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("features",type=Path)
    p.add_argument("--source-dir",type=Path)
    args=p.parse_args()
    check(args.model,args.features,weights(args.source_dir),*scaler(args.source_dir))
