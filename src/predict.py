# usage: python src/predict.py song.wav [--model models/svm_extracted.joblib]

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.models import default_model_path, load_bundle

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".au")


def _top_k(bundle, X, k=3):
    proba = bundle["estimator"].predict_proba(X)
    classes = np.array(bundle["classes"])
    order = np.argsort(proba, axis=1)[:, ::-1][:, :k]
    return [[(classes[j], float(row[j])) for j in idx] for row, idx in zip(proba, order)]


def predict_csv(csv_path, bundle):
    df = pd.read_csv(csv_path)
    missing = [c for c in bundle["feature_columns"] if c not in df.columns]
    if missing:
        raise ValueError(
            f"{csv_path} is missing {len(missing)} feature columns (e.g. {missing[:3]}), "
            f"model was trained on {bundle['dataset']}"
        )
    X = df[bundle["feature_columns"]].astype(float).to_numpy()
    top = _top_k(bundle, X, k=1)
    df["predicted_genre"] = [t[0][0] for t in top]
    df["confidence"] = [t[0][1] for t in top]
    return df


def predict_audio(audio_path, bundle, k=3):
    if bundle["model_name"] == "cnn":
        from src.spectrograms import audio_spectrograms

        specs = audio_spectrograms(audio_path)
        if len(specs) == 0:
            raise ValueError(f"{audio_path} is shorter than 3 seconds")
        # average over the 3 sec clips
        proba = bundle["estimator"].predict_proba(specs).mean(axis=0)
        order = np.argsort(proba)[::-1][:k]
        return [(bundle["classes"][j], float(proba[j])) for j in order]
    if bundle["dataset"] != "extracted":
        raise ValueError(
            f"model was trained on {bundle['dataset']} features, only 'extracted' models "
            "can predict from audio"
        )
    from src.feature_extraction import AudioFeatureExtractor

    features = AudioFeatureExtractor().extract_features_from_file(audio_path)
    if not features:
        raise ValueError(f"Could not extract features from {audio_path}")
    X = pd.DataFrame([features])[bundle["feature_columns"]].to_numpy()
    return _top_k(bundle, X, k=k)[0]


def run(path, model_path=None):
    model_path = model_path or default_model_path("random_forest", "extracted")
    bundle = load_bundle(model_path)
    print(f"Using {bundle['model_name']} trained on '{bundle['dataset']}' ({model_path})")

    if path.lower().endswith(AUDIO_EXTENSIONS):
        print(f"\n{os.path.basename(path)}")
        for genre, p in predict_audio(path, bundle):
            print(f"  {genre:10s} {p:6.1%}")
        return

    if bundle["model_name"] == "cnn":
        raise ValueError("the cnn predicts from audio files, not csvs")
    df = predict_csv(path, bundle)
    label_col = "label" if "label" in df.columns else "genre" if "genre" in df.columns else None
    cols = [c for c in ["filename", label_col, "predicted_genre", "confidence"] if c and c in df.columns]
    print(df[cols].to_string(index=False, max_rows=40))
    if label_col:
        # not a real test score since some of these rows were in training
        print(f"\nMatches labels: {(df[label_col] == df['predicted_genre']).mean():.1%}")


def main():
    parser = argparse.ArgumentParser(description="Predict music genres with a saved model")
    parser.add_argument("path", help="An audio file, or a CSV of features")
    parser.add_argument("--model", help="Path to a saved .joblib model (default: Random Forest on 'extracted')")
    args = parser.parse_args()
    run(args.path, args.model)


if __name__ == "__main__":
    main()
