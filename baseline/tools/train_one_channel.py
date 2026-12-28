"""Train and evaluate a one-channel V3 classifier using frozen block splits."""

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
COLLECTION = "one-channel-01-v_sign"
SPLITS = {"train": (1, 3, 5), "validation": (2,), "test": (4, 6)}
CLASSES = ("rest", "open", "close", "point", "thumbs_up", "v_sign")
MEMBERS = ("LDA", "Tree", "MLP")
MODELS = ("LDA", "Tree", "SVM", "MLP", "Hard vote", "Soft vote")
FEATURES = ("mean", "std", "p90", "mean_abs_difference", "fraction_zero")
REJECT = "reject"
WINDOWS = (125, 75, 200)
STEP = 25
TRIM_US = 500_000
SEED = 42


class Windows(NamedTuple):
    features: np.ndarray
    labels: np.ndarray
    blocks: np.ndarray
    trials: np.ndarray


def extract_features(windows):
    return np.column_stack((
        windows.mean(axis=1),
        windows.std(axis=1),
        np.percentile(windows, 90, axis=1),
        np.abs(np.diff(windows, axis=1)).mean(axis=1),
        (windows == 0).mean(axis=1),
    ))


def load_split(directory, split, window, fingerprints):
    arrays = []
    for block in SPLITS[split]:
        path = directory / f"block-{block:02d}.csv"
        with path.open("rb") as handle:
            fingerprints[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
        data = pd.read_csv(path)
        expected = {
            "protocol": "one_channel_collection_v1", "source_kind": "v3_recording",
            "collection_id": COLLECTION, "block_id": block, "split": split,
        }
        for column, value in expected.items():
            if not data[column].eq(value).all():
                raise ValueError(f"{path.name}: unexpected {column}")
        if not (np.diff(data.sample_index.to_numpy()) == 1).all():
            raise ValueError(f"{path.name}: missing or reordered sample indices")
        period = np.diff(data.timestamp_us.to_numpy())
        if len(period) == 0 or not ((1_900 <= period) & (period <= 2_100)).all():
            raise ValueError(f"{path.name}: timestamps do not match the 500 Hz protocol")
        if not data.ch1_adc.between(0, 4095).all():
            raise ValueError(f"{path.name}: ADC value outside the 12-bit range")
        hold = data.loc[data.phase.eq("hold")]
        labels = hold[["trial_id", "gesture"]].drop_duplicates()
        if labels.gesture.value_counts().to_dict() != dict.fromkeys(CLASSES, 5) or labels.trial_id.nunique() != 30:
            raise ValueError(f"{path.name}: expected 30 trials, five per class")
        for trial, samples in hold.groupby("trial_id"):
            times = samples.timestamp_us
            center = samples.loc[times.between(times.iloc[0] + TRIM_US, times.iloc[-1] - TRIM_US)]
            if len(center) < window or not (np.diff(center.sample_index.to_numpy()) == 1).all():
                raise ValueError(f"{path.name}, trial {trial}: insufficient contiguous hold data")
            adc = center.ch1_adc.to_numpy(dtype=np.float64)
            features = extract_features(np.lib.stride_tricks.sliding_window_view(adc, window)[::STEP])
            count = len(features)
            arrays.append(Windows(features, np.repeat(samples.gesture.iloc[0], count),
                                  np.repeat(block, count), np.repeat(trial, count)))
    return concatenate(arrays)


def concatenate(parts):
    return Windows(*(np.concatenate(columns) for columns in zip(*parts, strict=True)))


def subset(data, mask):
    return Windows(*(array[mask] for array in data))


def fit_models(data, names):
    candidates = {
        "LDA": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=12, random_state=SEED),
        "SVM": make_pipeline(StandardScaler(), SVC(C=1.0)),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(16,), max_iter=600, random_state=SEED,
        )),
    }
    started = time.perf_counter()
    models = {name: candidates[name].fit(data.features, data.labels) for name in names}
    return models, time.perf_counter() - started


def vote(labels):
    values, counts = np.unique(labels, return_counts=True)
    winners = values[counts == counts.max()]
    return str(winners[0]) if len(winners) == 1 else REJECT


def soft_probabilities(models, features):
    return np.mean([
        model.predict_proba(features)[:, [list(model.classes_).index(label) for label in CLASSES]]
        for model in (models[name] for name in MEMBERS)
    ], axis=0)


def predict(models, name, features):
    if name == "Soft vote":
        return np.array(CLASSES)[soft_probabilities(models, features).argmax(axis=1)]
    if name == "Hard vote":
        member_labels = np.column_stack([models[member].predict(features) for member in MEMBERS])
        return np.array([vote(labels) for labels in member_labels])
    return models[name].predict(features)


def trial_predictions(data, predicted):
    windows = pd.DataFrame({
        "block": data.blocks, "trial": data.trials, "true_cue": data.labels, "prediction": predicted,
    })
    trials = (
        windows.groupby(["block", "trial", "true_cue"], as_index=False)
        .agg(predicted_cue=("prediction", vote), window_count=("prediction", "size"))
    )
    trials["correct"] = trials.true_cue.eq(trials.predicted_cue)
    return trials


def scores(actual, predicted):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": recall_score(actual, predicted, labels=CLASSES, average="macro", zero_division=0),
        "macro_f1": f1_score(actual, predicted, labels=CLASSES, average="macro", zero_division=0),
    }


def assess(actual, predicted):
    return {**scores(actual, predicted), "coverage": float(np.mean(np.asarray(predicted) != REJECT))}


def calibration_check(models, validation):
    probabilities = soft_probabilities(models, validation.features)
    actual = validation.labels[:, None] == np.array(CLASSES)
    confidence = probabilities.max(axis=1)
    correct = actual[np.arange(len(actual)), probabilities.argmax(axis=1)]
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(
        np.mean(mask) * abs(float(confidence[mask].mean()) - float(correct[mask].mean()))
        for index in range(10) if (mask := bins == index).any()
    )
    return {"window_brier_multiclass": float(np.square(probabilities - actual).sum(axis=1).mean()),
            "window_top_label_ece": ece}


def draw_confusion(confusion, path, selected):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(8, 6), layout="constrained")
    image = axes.imshow(confusion, cmap="Blues", vmin=0, vmax=10)
    for row in range(len(confusion)):
        for column in range(len(confusion.columns)):
            value = confusion.iloc[row, column]
            axes.text(column, row, str(value), ha="center", va="center",
                      color="white" if value > 5 else "#17243b")
    axes.set_xticks(range(len(confusion.columns)), confusion.columns, rotation=30, ha="right")
    axes.set_yticks(range(len(confusion)), confusion.index)
    axes.set(xlabel="Predicted cue", ylabel="Prompted cue", title=f"Held-out trials · {selected}")
    figure.colorbar(image, ax=axes, label="Trials")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def run(directory, output):
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    comparisons = []
    development = {}
    for window in WINDOWS:
        train = load_split(directory, "train", window, hashes)
        validation = load_split(directory, "validation", window, hashes)
        fold_scores = {name: [] for name in MODELS}
        for block in SPLITS["train"]:
            models, _ = fit_models(subset(train, train.blocks != block), MODELS[:4])
            fold = subset(train, train.blocks == block)
            for name in MODELS:
                trials = trial_predictions(fold, predict(models, name, fold.features))
                fold_scores[name].append(scores(trials.true_cue, trials.predicted_cue)["macro_f1"])
        models, _ = fit_models(train, MODELS[:4])
        development[window] = (train, validation, models)
        for name in MODELS:
            trials = trial_predictions(validation, predict(models, name, validation.features))
            comparisons.append({"model": name, "window_ms": window * 2,
                                **assess(trials.true_cue, trials.predicted_cue),
                                "mean_train_grouped_cv_macro_f1": float(np.mean(fold_scores[name]))})
        print(f"Verified development results for {window * 2} ms windows.", flush=True)
    comparisons.sort(key=lambda row: (-row["macro_f1"], -row["balanced_accuracy"],
                                      WINDOWS.index(row["window_ms"] // 2), MODELS.index(row["model"])))
    pd.DataFrame(comparisons).to_csv(output / "validation_models.csv", index=False)
    selected = comparisons[0]["model"]
    window = comparisons[0]["window_ms"] // 2
    train, validation, models = development[window]
    run_config = {
        "selected_model": selected,
        "selection": "validation trial macro-F1, balanced accuracy, fixed window and model order",
        "validation_scores": comparisons, "validation_soft_vote": calibration_check(models, validation),
        "window_samples": window, "step_samples": STEP, "trim_each_hold_edge_us": TRIM_US,
        "sample_rate_hz": 500, "classes": CLASSES, "features": FEATURES, "seed": SEED,
        "splits": SPLITS, "development_sha256": dict(hashes), "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
    }
    (output / "selection.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(f"Selected on validation: {selected}, {window * 2} ms", flush=True)

    development = concatenate([train, validation])
    final, fit_seconds = fit_models(development, (selected,) if selected in MODELS[:4] else MEMBERS)
    model_path = output / "model.joblib"
    joblib.dump({"models": final, "configuration": run_config}, model_path, compress=3)
    test = load_split(directory, "test", window, hashes)
    predictions = predict(final, selected, test.features)
    trials = trial_predictions(test, predictions)
    trials.to_csv(output / "heldout_trial_predictions.csv", index=False)
    columns = [*CLASSES, *([REJECT] if REJECT in set(trials.predicted_cue) else [])]
    confusion = pd.crosstab(trials.true_cue, trials.predicted_cue).reindex(
        index=CLASSES, columns=columns, fill_value=0,
    )
    confusion.to_csv(output / "confusion_matrix.csv")
    draw_confusion(confusion, output / "confusion_matrix.png", selected)
    precision, recall, f1, support = precision_recall_fscore_support(
        trials.true_cue, trials.predicted_cue, labels=CLASSES, zero_division=0,
    )
    per_class = pd.DataFrame({"class": CLASSES, "correct": np.diag(confusion.to_numpy()), "total": support,
                              "precision": precision, "recall": recall, "f1": f1})
    per_class.to_csv(output / "heldout_per_class.csv", index=False)
    rest = trials.loc[trials.true_cue.eq("rest"), "predicted_cue"]
    input_window = development.features[:1]
    timings = []
    for _ in range(101):
        started = time.perf_counter_ns()
        predict(final, selected, input_window)
        timings.append(time.perf_counter_ns() - started)
    report = {
        "selected_model": selected, "window_ms": window * 2,
        "heldout_trials": assess(trials.true_cue, trials.predicted_cue),
        "heldout_windows": assess(test.labels, predictions), "correct_trials": int(trials.correct.sum()),
        "total_trials": len(trials), "test_windows": len(test.labels),
        "test_accuracy_by_block": {str(block): float(group.correct.mean()) for block, group in trials.groupby("block")},
        "rest_false_activations": int((~rest.isin(["rest", REJECT])).sum()), "rest_trials": len(rest),
        "rejected_trials": int(trials.predicted_cue.eq(REJECT).sum()),
        "final_fit_seconds": fit_seconds, "model_file_bytes": model_path.stat().st_size,
        "median_model_only_ms_per_window": float(np.median(timings[1:]) / 1e6), "block_sha256": hashes,
    }
    (output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(pd.DataFrame(comparisons)[["model", "window_ms", "accuracy", "macro_f1"]].round(4).to_string(index=False))
    print(per_class[["class", "correct", "total"]].to_string(index=False))
    print(f"Held-out accuracy: {report['correct_trials']}/{len(trials)}; artifacts: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="new output directory")
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "models" / COLLECTION / timestamp
    with threadpool_limits(limits=2):
        run(ROOT / "data" / "collections" / COLLECTION, output)


if __name__ == "__main__":
    main()
