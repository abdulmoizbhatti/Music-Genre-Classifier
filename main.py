#!/usr/bin/env python3

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_processing import DATASETS, dataset_name
from src.models import ALL_MODELS, available_models, default_model_path


def run_feature_extraction(data_dir, output_path="data/processed/features.csv"):
    from src.feature_extraction import extract_features_for_dataset

    print("=" * 60 + "\nFEATURE EXTRACTION\n" + "=" * 60)
    if not os.path.isdir(data_dir):
        print(f"Data directory {data_dir} not found")
        return False
    features_df, _ = extract_features_for_dataset(data_dir, output_path)
    return features_df is not None


def main():
    parser = argparse.ArgumentParser(
        description="Music Genre Classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Datasets:\n" + "\n".join(f"  {k:10s} {v[0]}" for k, v in DATASETS.items()),
    )
    actions = parser.add_argument_group("actions")
    actions.add_argument("--extract", action="store_true", help="Extract features from the audio in --data-dir")
    actions.add_argument("--train", action="store_true", help="Train --model on a song-level 80/20 split and save it")
    actions.add_argument("--compare", action="store_true",
                         help="Cross-validate all models on identical song-level folds and print a table")
    actions.add_argument("--predict", metavar="PATH", help="Predict the genre of an audio file or a feature CSV")
    actions.add_argument("--full", action="store_true", help="Extract, then train --model")

    parser.add_argument("--model", default="random_forest", choices=ALL_MODELS, help="Model for --train / --predict")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS,
                        help="Models for --compare (default: all except cnn, which is slow)")
    parser.add_argument("--data", default="extracted", help="Dataset name (see below) or a path to a feature CSV")
    parser.add_argument("--data-dir", default="data/raw", help="Audio directory for --extract")
    parser.add_argument("--folds", type=int, default=5, help="Folds for --compare (default 5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splits and models (default 42)")
    parser.add_argument("--model-file", help="Saved model for --predict (default: models/<model>_<data>.joblib)")
    args = parser.parse_args()

    if not any([args.extract, args.train, args.compare, args.predict, args.full]):
        parser.print_help()
        return 0

    if args.extract or args.full:
        if not run_feature_extraction(args.data_dir):
            return 1
        args.data = "extracted"

    if args.train or args.full:
        if args.model not in available_models() + ["cnn"]:
            parser.error(f"{args.model} is not available (is xgboost installed?)")
        from src.train import train_and_save

        train_and_save(args.model, args.data, seed=args.seed)

    if args.compare:
        from src.train import compare

        compare(args.models, args.data, n_folds=args.folds, seed=args.seed)

    if args.predict:
        from src.predict import run

        data = "mel-3s" if args.model == "cnn" else dataset_name(args.data)
        run(args.predict, args.model_file or default_model_path(args.model, data))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError, ImportError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
