# loading feature csvs + song level train/test splits

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# first path that exists gets used
DATASETS = {
    # my own extracted features
    "extracted": ["data/processed/features.csv", "data/raw/Data/features_30_sec.csv"],
    # official gtzan features
    "gtzan-30s": ["data/raw/features_30_sec.csv"],
    "gtzan-3s": ["data/raw/features_3_sec.csv"],
}

NON_FEATURE_COLUMNS = {"filename", "length", "label", "genre"}

# e.g. blues.00042.wav or blues.00042.3.wav (3 sec clips)
_SONG_ID = re.compile(r"^([a-z]+\.\d{5})")


@dataclass
class Dataset:
    name: str
    path: str
    X: pd.DataFrame
    y: pd.Series
    groups: np.ndarray  # song id for each row

    @property
    def feature_columns(self):
        return list(self.X.columns)


def resolve_path(dataset):
    if dataset in DATASETS:
        for path in DATASETS[dataset]:
            if os.path.exists(path):
                return path
        raise FileNotFoundError(
            f"No file found for dataset '{dataset}'. Looked for: {', '.join(DATASETS[dataset])}"
        )
    if os.path.exists(dataset):
        return dataset
    raise FileNotFoundError(
        f"'{dataset}' is neither a known dataset ({', '.join(DATASETS)}) nor an existing file"
    )


def dataset_name(dataset):
    return dataset if dataset in DATASETS else os.path.splitext(os.path.basename(dataset))[0]


def song_id(filename):
    base = os.path.basename(str(filename))
    match = _SONG_ID.match(base)
    if match:
        return match.group(1)
    return os.path.splitext(base)[0]


def feature_columns_of(df):
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS]


def load_dataset(dataset="extracted"):
    path = resolve_path(dataset)
    df = pd.read_csv(path)

    label_col = "label" if "label" in df.columns else "genre" if "genre" in df.columns else None
    if label_col is None:
        raise ValueError(f"{path} has no 'label' or 'genre' column")

    X = df[feature_columns_of(df)].astype(float)
    y = df[label_col].astype(str)

    if "filename" in df.columns and df["filename"].notna().all():
        groups = df["filename"].map(song_id).to_numpy()
    else:
        # no filenames so each row is its own song
        groups = np.array([f"row{i}" for i in range(len(df))])

    name = dataset_name(dataset)
    print(
        f"Loaded {name} from {path}: {len(df)} rows, {X.shape[1]} features, "
        f"{len(set(groups))} songs, {y.nunique()} genres"
    )
    return Dataset(name=name, path=path, X=X, y=y, groups=groups)


def song_folds(y, groups, n_splits=5, seed=42):
    # clips from the same song always stay on the same side
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def holdout_split(y, groups, test_size=0.2, seed=42):
    n_splits = int(round(1 / test_size))
    return song_folds(y, groups, n_splits=n_splits, seed=seed)[0]
