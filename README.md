# Music Genre Classifier

This project is about building a system that can tell what genre a piece of music belongs to just by analyzing its audio. By extracting features like tempo, spectral properties, and MFCCs from songs, I trained Random Forest, SVM, XGBoost and MLP models on those features, plus a CNN that learns straight from mel spectrograms of the audio. Models are compared with song-level cross-validation, so no song is ever in both the training and test data.

You can see some results and visualizations from the project in the Results section below.

## Usage

```bash
pip install -r requirements.txt

python main.py --compare                    # cross-validate every model on the same song-level folds
python main.py --train --model svm          # train one model (random_forest, svm, xgboost, mlp) and save it
python main.py --predict path/to/song.wav --model svm   # top-3 genres for an audio file

python main.py --train --model cnn          # CNN on mel spectrograms (~10 min on a laptop CPU)
python main.py --predict path/to/song.wav --model cnn
python main.py --compare --models cnn       # 5-fold CV for the CNN (slow, ~45 min on CPU)
```

All commands take `--data` to choose the feature table:

| `--data` | File | Rows |
|---|---|---|
| `extracted` (default) | `data/processed/features.csv`, made by this project's extractor (falls back to `data/raw/Data/features_30_sec.csv`, the same features) | 999 songs, 75 features |
| `gtzan-30s` | `data/raw/features_30_sec.csv`, GTZAN's official 30-second features | 1000 songs, 57 features |
| `gtzan-3s` | `data/raw/features_3_sec.csv`, GTZAN's official features for 3-second clips | 9990 clips from 1000 songs |

`--data` also accepts a path to any CSV with a `label` or `genre` column.

### CNN on mel spectrograms

The CNN does not use the feature tables. It works on log-mel spectrograms (96 mel bands × 130 frames) of 3-second slices of every track, computed from the audio in `data/raw/<genre>/` with librosa. The first CNN run builds them and caches them in `data/processed/mel_3s.npz` (~240 MB, ignored by git); this takes under a minute.

- Four Conv → BatchNorm → ReLU → MaxPool blocks (16 to 128 filters), global average pooling, dropout and a softmax layer (~100k parameters)
- Augmentation: a random band of mel bins and a random span of frames are masked in each training clip
- Early stopping and learning-rate decay on a validation set of training songs
- Each song's genre is predicted by averaging the probabilities of its ten clips

### How evaluation works

- **Splits are by song.** Rows from the same recording (such as the ten 3-second clips of one track) never appear in both training and test data. Splitting 3-second clips at random leaks songs into the test set and inflates accuracy to the high 80s; grouping by song removes that.
- **Splits are stratified by genre and seeded** (`--seed`, default 42), so every model is scored on exactly the same held-out songs.
- `--compare` runs 5-fold cross-validation (`--folds`) and reports mean ± std accuracy and macro F1, plus a confusion matrix per model in `results/<data>/`. When a dataset has several clips per song (`gtzan-3s`, the CNN's spectrograms), it also reports **song accuracy**: each song gets the genre with the highest average probability across its clips.
- `--train` uses one 80/20 song-level split, prints a classification report, and saves the model (with its scaler, genre names and feature columns) to `models/<model>_<data>.joblib`.

### Extracting your own features

Put audio in `data/raw/<genre>/` (the folder name is the label), then:

```bash
python main.py --extract                    # writes data/processed/features.csv
python main.py --full --model svm           # extract, then train
```

Extraction overwrites `data/processed/features.csv`. Only models trained on `extracted` features can predict straight from audio files; models trained on the GTZAN tables can predict from CSVs with the same columns.

## Results

All numbers are 5-fold cross-validation on GTZAN (10 genres, ~1000 songs), split by song so no song is in both training and test data. "Per song" means a song's clips vote by averaging their predicted probabilities. Reproduce with `python main.py --compare --data <data>` and `python main.py --compare --models cnn`.

| Model | Own extracted features (30 s) | GTZAN features (30 s) | GTZAN features (3 s clips), per song | Mel spectrograms (3 s clips), per song |
|---|---|---|---|---|
| Random Forest | 73.5% ± 2.9% | 71.8% ± 2.1% | 77.2% ± 2.5% | |
| SVM (RBF) | 76.6% ± 2.9% | 73.5% ± 3.2% | 80.8% ± 1.9% | |
| XGBoost | 75.8% ± 3.1% | 72.6% ± 3.1% | 82.0% ± 2.6% | |
| MLP (Keras) | 74.7% ± 1.7% | 73.2% ± 2.5% | 76.4% ± 4.2% | |
| **CNN (Keras)** | | | | **84.8% ± 2.1%** |

- **The CNN on mel spectrograms is the best model**, at 84.8% per song (79.4% per 3-second clip, macro F1 0.79).
- On whole-song (30 s) features, every model lands between 72% and 77%. SVM does best on this project's own features.
- Classifying 3-second clips and letting them vote helps every tabular model: XGBoost goes from 75.2% per clip to 82.0% per song.
- Rock is the hardest genre for the CNN (55% of rock clips are right; it is mostly confused with country, disco and metal). Classical and metal are the easiest (94% and 91%).
- Splitting 3-second clips at random instead of by song puts clips of the same song in both training and test data and pushes accuracy into the high 80s. That number measures memorized songs, not generalization, so it is not reported here.

Full tables, per-fold scores and confusion matrices for every model are in [`results/`](results/).

![Model comparison](images/model_comparison.png)

### CNN confusion matrix (5-fold, per clip)

![CNN confusion matrix](results/mel-3s/confusion_cnn.png)

### Feature models on held-out songs

Random Forest and MLP on one 80/20 song-level split of the extracted features (the split `python main.py --train` uses), from `notebooks/visualization.ipynb`:

![Confusion matrices: Random Forest and MLP](images/confusion_matrix_rf_mlp.png)

![Actual vs. predicted genre distribution (MLP)](images/actual_vs_predicted_genre_distribution_mlp.png)

### Data and features

999 songs (GTZAN's `jazz.00054` is corrupt), 100 per genre, 75 features per song: 13 MFCCs, spectral centroid, rolloff, bandwidth and contrast, zero-crossing rate, RMS energy and chroma (mean and standard deviation of each), plus tempo.

![Genre distribution](images/genre_distribution.png)

![Tempo and spectral centroid by genre](images/tempo+spectral.png)

![Feature correlation matrix](images/feature_correlation_matrix.png)

### Most important features (Random Forest)

![Most important features](images/most_important_features.png)
