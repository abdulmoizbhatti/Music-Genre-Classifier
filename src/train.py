import json
import os
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

from src.data_processing import holdout_split, load_dataset, song_folds
from src.models import DISPLAY_NAMES, KerasMLP, SpectrogramCNN, available_models, build_model, default_model_path, save_bundle

RESULTS_DIR = "results"
CNN_DATA = "mel-3s"


def _load(model_name, dataset):
    # the cnn always uses the spectrogram cache, everything else uses a feature csv
    if model_name == "cnn":
        from src.spectrograms import CACHE, load_cache

        X, y, groups = load_cache()
        return X, y, groups, CNN_DATA, CACHE, None
    data = load_dataset(dataset)
    return data.X.to_numpy(), data.y.to_numpy(), data.groups, data.name, data.path, data.feature_columns


def _fit(model, X, y, groups):
    if isinstance(model, (KerasMLP, SpectrogramCNN)):
        return model.fit(X, y, groups=groups)
    return model.fit(X, y)


def song_accuracy(proba, y, groups):
    # average the clip probabilities of each song and take the top genre
    songs, idx = np.unique(groups, return_inverse=True)
    song_proba = np.zeros((len(songs), proba.shape[1]))
    np.add.at(song_proba, idx, proba)
    song_true = np.zeros(len(songs), dtype=int)
    song_true[idx] = y
    return accuracy_score(song_true, song_proba.argmax(1))


def plot_confusion_matrix(cm, labels, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure(figsize=(9, 7.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=False)
    plt.title(title)
    plt.ylabel("True genre")
    plt.xlabel("Predicted genre")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved to {path}")


def train_and_save(model_name="random_forest", dataset="extracted", seed=42, models_dir="models"):
    X, y_str, groups, data_name, _, feature_columns = _load(model_name, dataset)
    encoder = LabelEncoder().fit(y_str)
    y = encoder.transform(y_str)
    clips = len(y) > len(set(groups))

    train_idx, test_idx = holdout_split(y, groups, seed=seed)
    print(f"Train: {len(train_idx)} rows, test: {len(test_idx)} rows "
          f"({len(set(groups[test_idx]))} test songs)")

    print(f"\nTraining {DISPLAY_NAMES[model_name]}...")
    start = time.time()
    model = build_model(model_name, seed=seed)
    _fit(model, X[train_idx], y[train_idx], groups[train_idx])
    print(f"Trained in {time.time() - start:.1f}s")

    proba = model.predict_proba(X[test_idx])
    pred = proba.argmax(1)
    y_test = y[test_idx]
    accuracy = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro")
    metrics = {"accuracy": accuracy, "macro_f1": macro_f1, "split": "song-level 80/20", "seed": seed}
    print(f"\nAccuracy: {accuracy:.4f}   Macro F1: {macro_f1:.4f}")
    if clips:
        metrics["song_accuracy"] = song_accuracy(proba, y_test, groups[test_idx])
        print(f"Song accuracy (clip votes): {metrics['song_accuracy']:.4f}")
    print("\nClassification report (test songs):")
    print(classification_report(y_test, pred, target_names=encoder.classes_, digits=3))

    cm = confusion_matrix(y_test, pred, labels=range(len(encoder.classes_)))
    plot_confusion_matrix(
        cm, encoder.classes_,
        f"{DISPLAY_NAMES[model_name]} on {data_name} (held-out songs, acc {accuracy:.1%})",
        os.path.join(RESULTS_DIR, data_name, f"confusion_{model_name}_holdout.png"),
    )

    bundle = {
        "model_name": model_name,
        "dataset": data_name,
        "feature_columns": feature_columns,
        "classes": list(encoder.classes_),
        "estimator": model,
        "metrics": metrics,
    }
    save_bundle(bundle, default_model_path(model_name, data_name, models_dir))
    return metrics


def compare(model_names=None, dataset="extracted", n_folds=5, seed=42):
    model_names = model_names or available_models()
    tabular = [m for m in model_names if m != "cnn"]
    summaries = []
    if tabular:
        summaries.append(cross_validate(tabular, dataset, n_folds, seed))
    if "cnn" in model_names:
        summaries.append(cross_validate(["cnn"], CNN_DATA, n_folds, seed))
    return summaries


def cross_validate(model_names, dataset, n_folds=5, seed=42):
    # same folds for every model so the comparison is fair
    X, y_str, groups, data_name, path, _ = _load(model_names[0], dataset)
    encoder = LabelEncoder().fit(y_str)
    y = encoder.transform(y_str)
    labels = list(encoder.classes_)
    clips = len(y) > len(set(groups))

    folds = song_folds(y, groups, n_splits=n_folds, seed=seed)
    print(f"{n_folds}-fold CV split by song (seed {seed})\n")

    out_dir = os.path.join(RESULTS_DIR, data_name)
    summary = {"dataset": data_name, "path": path, "rows": len(y),
               "songs": len(set(groups)), "folds": n_folds, "seed": seed, "models": {}}

    for name in model_names:
        accs, f1s, song_accs = [], [], []
        cm = np.zeros((len(labels), len(labels)), dtype=int)
        start = time.time()
        for k, (tr, te) in enumerate(folds, 1):
            model = build_model(name, seed=seed)
            _fit(model, X[tr], y[tr], groups[tr])
            proba = model.predict_proba(X[te])
            pred = proba.argmax(1)
            accs.append(accuracy_score(y[te], pred))
            f1s.append(f1_score(y[te], pred, average="macro"))
            if clips:
                song_accs.append(song_accuracy(proba, y[te], groups[te]))
            cm += confusion_matrix(y[te], pred, labels=range(len(labels)))
            print(f"  {DISPLAY_NAMES[name]:14s} fold {k}/{n_folds}: acc {accs[-1]:.3f}"
                  + (f", song acc {song_accs[-1]:.3f}" if clips else ""))
        result = {
            "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)),
            "fold_accuracies": [float(a) for a in accs],
            "seconds": round(time.time() - start, 1),
        }
        if clips:
            result["song_accuracy_mean"] = float(np.mean(song_accs))
            result["song_accuracy_std"] = float(np.std(song_accs))
        summary["models"][name] = result
        plot_confusion_matrix(
            cm, labels,
            f"{DISPLAY_NAMES[name]} on {data_name}: {n_folds}-fold song-level CV "
            f"(acc {np.mean(accs):.1%} ± {np.std(accs):.1%})",
            os.path.join(out_dir, f"confusion_{name}.png"),
        )

    table = format_table(summary)
    print("\n" + table)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(table + "\n")
    print(f"\nResults written to {out_dir}/")
    return summary


def format_table(summary):
    clips = summary["rows"] > summary["songs"]
    lines = [
        f"Dataset: {summary['dataset']} ({summary['rows']} rows, {summary['songs']} songs), "
        f"{summary['folds']}-fold song-level CV, seed {summary['seed']}",
        "",
        "| Model | Accuracy | Macro F1 |" + (" Song accuracy |" if clips else ""),
        "|---|---|---|" + ("---|" if clips else ""),
    ]
    for name, m in summary["models"].items():
        row = (f"| {DISPLAY_NAMES.get(name, name)} | {m['accuracy_mean']:.1%} ± {m['accuracy_std']:.1%} "
               f"| {m['macro_f1_mean']:.3f} ± {m['macro_f1_std']:.3f} |")
        if clips:
            row += f" {m['song_accuracy_mean']:.1%} ± {m['song_accuracy_std']:.1%} |"
        lines.append(row)
    return "\n".join(lines)


if __name__ == "__main__":
    train_and_save(*(sys.argv[1:2] or ["random_forest"]))
