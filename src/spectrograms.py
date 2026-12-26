# log-mel spectrograms of 3 sec slices for the cnn, cached to an npz file
import os

import librosa
import numpy as np
from tqdm import tqdm

from src.data_processing import song_id

SR = 22050
CLIP_SECONDS = 3
N_MELS = 96
HOP = 512
CACHE = "data/processed/mel_3s.npz"
GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]


def clip_spectrograms(y):
    clip = SR * CLIP_SECONDS
    specs = []
    for start in range(0, len(y) - clip + 1, clip):
        mel = librosa.feature.melspectrogram(y=y[start:start + clip], sr=SR, n_mels=N_MELS, hop_length=HOP)
        specs.append(librosa.power_to_db(mel, ref=1.0))
    return np.array(specs, dtype=np.float32)


def audio_spectrograms(path):
    y, _ = librosa.load(path, sr=SR, duration=30.0)
    return clip_spectrograms(y)


def build_cache(data_dir="data/raw", out=CACHE):
    files = sorted(
        os.path.join(data_dir, g, f)
        for g in GENRES if os.path.isdir(os.path.join(data_dir, g))
        for f in os.listdir(os.path.join(data_dir, g)) if f.endswith(".wav")
    )
    if not files:
        raise FileNotFoundError(f"no audio found in {data_dir}/<genre>/")

    X, labels, songs = [], [], []
    for path in tqdm(files, desc="Mel spectrograms"):
        try:
            specs = audio_spectrograms(path)
        except Exception as e:  # jazz.00054 is corrupt
            print(f"skipping {path}: {e}")
            continue
        X.append(specs)
        labels += [os.path.basename(os.path.dirname(path))] * len(specs)
        songs += [song_id(path)] * len(specs)

    X = np.concatenate(X).astype(np.float16)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, X=X, y=np.array(labels), groups=np.array(songs))
    print(f"saved {len(X)} spectrograms of shape {X.shape[1:]} to {out}")


def load_cache(path=CACHE):
    if not os.path.exists(path):
        print(f"{path} not found, building it from the audio (takes a few minutes)")
        build_cache(out=path)
    data = np.load(path)
    X, y, groups = data["X"].astype(np.float32), data["y"], data["groups"]
    print(f"Loaded mel-3s from {path}: {len(X)} clips of {X.shape[1]}x{X.shape[2]}, "
          f"{len(set(groups))} songs, {len(set(y))} genres")
    return X, y, groups
