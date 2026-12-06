"""Export the pinned optical-flow GRU to CPU LiteRT, without Flex or pickle."""
import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S

BASE = ("https://raw.githubusercontent.com/ChelseayReblora/exercise-form-detection-thesis/"
        "41fe1df5cb64c21d6d7bc71b5aca5e1b39ae6fc1/back_exercise_form_detector/models/")
HASH = {
    "gru_model.keras": "eca0295d857eb41047681271bd804a9942d6c6214f807a9431af27454a5d50a9",
    "scaler.pkl": "0000356e6515d7c26b985d2fba6e21abc1d9374c899568dc40e1f0ae98a38e21",
}


def read(name, directory):
    if directory:
        data = (directory / name).read_bytes()
    else:
        with urlopen(BASE + name, timeout=30) as f:
            data = f.read(300000)
    if hashlib.sha256(data).hexdigest() != HASH[name]:
        raise ValueError("Unexpected source bytes: " + name)
    return data


def scaler(directory):
    # Only the two numeric arrays in this exact joblib file. Never unpickle.
    data = read("scaler.pkl", directory)
    return [np.frombuffer(data, "<f8", 8, offset).astype("<f4") for offset in (416, 672)]


def weights(directory):
    import h5py
    with ZipFile(io.BytesIO(read("gru_model.keras", directory))) as z:
        with h5py.File(io.BytesIO(z.read("model.weights.h5")), "r") as h:
            return [h[f"layers/{layer}/vars/{i}"][:] for layer, count in
                    (("gru/cell", 3), ("dense", 2), ("dense_1", 2), ("dense_2", 2))
                    for i in range(count)]


def convert(w, mean, scale):
    model = S.ModelT()
    model.version = 3
    model.description = "Exercise form GRU, ChelseayReblora, 41fe1df. StandardScaler included."
    graph = S.SubGraphT()
    graph.name = "form"
    graph.tensors, graph.operators = [], []
    model.subgraphs, model.buffers, model.operatorCodes = [graph], [S.BufferT()], []

    def tensor(name, shape, array=None, variable=False, dtype=S.TensorType.FLOAT32):
        t = S.TensorT()
        t.name, t.shape, t.type, t.isVariable = name, list(shape), dtype, variable
        t.hasRank = True
        if array is not None:
            buf = S.BufferT()
            buf.data = np.frombuffer(array.tobytes(), np.uint8)
            t.buffer = len(model.buffers)
            model.buffers.append(buf)
        graph.tensors.append(t)
        return len(graph.tensors) - 1

    def const(name, array):
        a = np.asarray(array, dtype="<f4")
        return tensor(name, a.shape, a)

    codes = {}

    def op(name, inputs, out, kind=None, **kwargs):
        c = S.OperatorCodeT()
        c.builtinCode = getattr(S.BuiltinOperator, name)
        c.deprecatedBuiltinCode = min(127, c.builtinCode)
        node = S.OperatorT()
        node.opcodeIndex = codes.setdefault(name, len(model.operatorCodes))
        node.inputs, node.outputs = inputs, [out]
        if kind:
            node.builtinOptionsType = getattr(S.BuiltinOptions, kind)
            node.builtinOptions = getattr(S, kind+"T")()
            for key, value in kwargs.items():
                setattr(node.builtinOptions, key, value)
        if node.opcodeIndex == len(model.operatorCodes):
            model.operatorCodes.append(c)
        graph.operators.append(node)
        return out

    def fc_params(name, kernel, bias):
        return [const(name+"_w", kernel.T), const(name+"_b", bias)]

    def calc(name, *args, shape=(1,64), label=None, **opts):
        kinds = {"FULLY_CONNECTED": "FullyConnectedOptions", "GATHER": "GatherOptions",
                 "ADD": "AddOptions", "SUB": "SubOptions", "MUL": "MulOptions",
                 "DIV": "DivOptions", "SOFTMAX": "SoftmaxOptions"}
        return op(name, list(args), tensor(label or str(len(graph.tensors)), shape),
                  kinds.get(name), **opts)

    shape = (1,60,8)
    raw = tensor("optical_flow", shape)
    graph.inputs = [raw]
    norm = calc("SUB", raw, const("mean", mean), shape=shape)
    norm = calc("DIV", norm, const("scale", scale), shape=shape)
    params = [[fc_params(f"{k}_{i}", a, b) for i,(a,b) in enumerate(zip(
        np.split(w[k],3,axis=1), np.split(w[2][k],3)))] for k in range(2)]
    h = const("zero", np.zeros((1,64)))
    one = const("one", [1.0])
    # Keras reset_after GRU, gates in update/reset/candidate order.
    for i in range(60):
        ix = tensor(f"step{i}", [1], np.array([i], "<i4"), dtype=S.TensorType.INT32)
        row = calc("GATHER", norm, ix, axis=1, shape=(1,1,8))
        x, y = [[calc("FULLY_CONNECTED", t, *p) for p in ps]
                for t,ps in zip((row,h),params)]
        z = calc("LOGISTIC", calc("ADD",x[0],y[0]))
        r = calc("LOGISTIC", calc("ADD",x[1],y[1]))
        candidate = calc("TANH", calc("ADD",x[2],calc("MUL",r,y[2])))
        h = calc("ADD", calc("MUL",z,h), calc("MUL",calc("SUB",one,z),candidate))
    hidden = calc("FULLY_CONNECTED", h, *fc_params("dense", *w[3:5]),
                  shape=(1,32), fusedActivationFunction=S.ActivationFunctionType.RELU)
    graph.outputs = []
    for name,j,n in [("exercise",5,3),("form",7,2)]:
        logits = calc("FULLY_CONNECTED", hidden, *fc_params(name,*w[j:j+2]), shape=(1,n))
        graph.outputs.append(calc("SOFTMAX",logits,shape=(1,n),beta=1.0,label=name))
    b = flatbuffers.Builder(1024)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-dir", type=Path, help="use pinned local source files offline")
    args = parser.parse_args()
    data = convert(weights(args.source_dir), *scaler(args.source_dir))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as f:
        f.write(data)
    print(hashlib.sha256(data).hexdigest())
