"""Export the five-class soft vote and verify recorded-window replay on the ESP32."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import serial
from threadpoolctl import threadpool_limits

import train_one_channel as baseline


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "build" / "model-replay"
CLASSES = ("rest", "open", "close", "point", "thumbs_up")
WINDOW = 200


def cpp_array(name, values, kind="float"):
    values = np.asarray(values)

    def literal(value):
        if isinstance(value, list):
            return "{" + ", ".join(literal(item) for item in value) + "}"
        return f"{float(value):.9e}f" if kind == "float" else str(int(value))

    dimensions = "".join(f"[{length}]" for length in values.shape)
    return f"constexpr {kind} {name}{dimensions} = {literal(values.tolist())};"


def write_parameters(models):
    lda, tree, mlp = (models[name] for name in baseline.MEMBERS)
    lda_scale, lda_model = lda.steps[0][1], lda.steps[1][1]
    mlp_scale, mlp_model = mlp.steps[0][1], mlp.steps[1][1]
    np.testing.assert_array_equal(lda_scale.mean_, mlp_scale.mean_)
    np.testing.assert_array_equal(lda_scale.scale_, mlp_scale.scale_)
    tree_nodes = tree.tree_
    tree_values = tree_nodes.value[:, 0, :]
    arrays = [
        ("featureMean", lda_scale.mean_),
        ("featureScale", lda_scale.scale_),
        ("ldaWeights", lda_model.coef_[[list(lda.classes_).index(label) for label in CLASSES]]),
        ("ldaBias", lda_model.intercept_[[list(lda.classes_).index(label) for label in CLASSES]]),
        ("hiddenWeights", mlp_model.coefs_[0].T),
        ("hiddenBias", mlp_model.intercepts_[0]),
        ("outputWeights", mlp_model.coefs_[1][:, [list(mlp.classes_).index(label) for label in CLASSES]].T),
        ("outputBias", mlp_model.intercepts_[1][[list(mlp.classes_).index(label) for label in CLASSES]]),
        ("treeThreshold", tree_nodes.threshold),
        ("treeProbability", (tree_values / tree_values.sum(axis=1, keepdims=True))[
            :, [list(tree.classes_).index(label) for label in CLASSES]
        ]),
        ("treeFeature", tree_nodes.feature, "int"),
        ("treeLeft", tree_nodes.children_left, "int"),
        ("treeRight", tree_nodes.children_right, "int"),
    ]
    header = ["#pragma once", "namespace parameters {", f"constexpr int window = {WINDOW};",
              f"constexpr int features = {len(baseline.FEATURES)};",
              f"constexpr int classes = {len(CLASSES)};",
              f"constexpr int hidden = {len(mlp_model.intercepts_[0])};"]
    header.extend(cpp_array(*arguments) for arguments in arrays)
    header.append("}")
    (OUTPUT / "model_parameters.hpp").write_text("\n".join(header) + "\n", encoding="ascii")


def prepare():
    directory = ROOT / "data" / "collections" / baseline.COLLECTION
    development = baseline.concatenate([
        baseline.load_split(directory, split, WINDOW, {}) for split in ("train", "validation")
    ])
    models, _ = baseline.fit_models(baseline.subset(development, np.isin(development.labels, CLASSES)), baseline.MEMBERS)
    write_parameters(models)

    block = pd.read_csv(directory / "block-02.csv")
    holds = block.loc[block.phase.eq("hold") & block.gesture.isin(CLASSES)]
    recorded = []
    for _, hold in holds.groupby("trial_id"):
        start = (len(hold) - WINDOW) // 2
        recorded.append(hold.ch1_adc.to_numpy(dtype=np.uint16)[start:start + WINDOW])
    if len(recorded) != 25 or any(len(window) != WINDOW for window in recorded):
        raise ValueError("Expected one 400 ms replay window for each of 25 development trials")
    synthetic = [
        np.zeros(WINDOW), np.full(WINDOW, 4095), np.arange(WINDOW),
        np.tile([0, 4095], WINDOW // 2), np.r_[np.zeros(WINDOW - 1), 4095],
    ]
    windows = np.asarray(recorded + synthetic, dtype=np.uint16)
    features = baseline.extract_features(windows.astype(np.float64))
    probabilities = np.mean([
        model.predict_proba(features)[:, [list(model.classes_).index(label) for label in CLASSES]]
        for model in models.values()
    ], axis=0)
    np.savez(OUTPUT / "replay_vectors.npz", windows=windows, features=features, probabilities=probabilities)
    print(f"Prepared {len(recorded)} development windows and {len(synthetic)} synthetic edge cases.")


def read_prediction(port):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        line = port.readline()
        if line.startswith(b"ERROR"):
            raise ValueError(line.decode("ascii", errors="replace").strip())
        if line.startswith(b"REPLAY,"):
            return np.array(line.decode("ascii").strip().split(",")[1:], dtype=float)
    raise TimeoutError("No replay reply. Check that the replay firmware is running.")


def check_device(port_name):
    with np.load(OUTPUT / "replay_vectors.npz") as data:
        windows, features, probabilities = (data[name] for name in ("windows", "features", "probabilities"))
    records = []
    with serial.Serial(port_name, 460800, timeout=0.25, write_timeout=2) as port:
        time.sleep(0.5)
        port.reset_input_buffer()
        for window in windows:
            port.write(("R," + ",".join(map(str, window)) + "\n").encode("ascii"))
            records.append(read_prediction(port))
    results = np.vstack(records)
    count = len(baseline.FEATURES)
    limits = count + len(CLASSES)
    if results.shape != (len(windows), limits + 4):
        raise ValueError(f"Unexpected reply dimensions: {results.shape}")
    np.testing.assert_allclose(results[:, :count], features, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(results[:, count:limits], probabilities, rtol=2e-4, atol=2e-5)
    np.testing.assert_array_equal(results[:, limits], probabilities.argmax(axis=1))
    report = {
        "port": port_name, "matching_windows": len(windows), "classes": CLASSES,
        "maximum_feature_difference": float(np.abs(results[:, :count] - features).max()),
        "maximum_probability_difference": float(np.abs(results[:, count:limits] - probabilities).max()),
        "median_feature_us": float(np.median(results[:, limits + 1])),
        "median_inference_us": float(np.median(results[:, limits + 2])),
        "max_inference_us": int(results[:, limits + 2].max()),
        "minimum_reported_free_heap_bytes": int(results[:, limits + 3].min()),
    }
    (OUTPUT / "device_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="test the uploaded replay firmware instead of generating parameters")
    args = parser.parse_args()
    if args.port:
        check_device(args.port)
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=2):
            prepare()


if __name__ == "__main__":
    main()
