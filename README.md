# Music Genre Classifier

This project is about building a system that can tell what genre a piece of music belongs to just by analyzing its audio. By extracting features like tempo, spectral properties, and MFCCs from songs, I trained both machine learning and deep learning (MLP) models to recognize patterns for different genres. Models are compared with song-level cross-validation, so no song is ever in both the training and test data.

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

- **Accuracy:** Both the pre-extracted and custom feature workflows achieve around 70% accuracy in the main training pipeline. (Note: Results may vary slightly depending on the workflow and data split.)
- **Genres:** blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock


Below are the main results and visualizations from `notebooks/visualization.ipynb`:

### Feature Stats and Genre Distribution

```
Samples: 999
Features: 75
Genre distribution:
pop          100
metal        100
disco        100
blues        100
reggae       100
classical    100
rock         100
hiphop       100
country      100
jazz          99
```

### Bar and Pie Chart Genre Distribution

![Genre Distribution Bar+Pie](images/genre_distribution.png)

### Tempo by Genre and Spectral Centroid by Genre

![Tempo + Spectral Centroid by Genre](images/tempo+spectral.png)

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### Feature Correlation Matrix

![Feature Correlation Matrix](images/feature_correlation_matrix.png)

### Most Important Features

![Most Important Features](images/most_important_features.png)

### Classification Report

```
Classification Report:
              precision    recall  f1-score   support

       blues       0.82      0.70      0.76        20
   classical       0.94      0.80      0.86        20
     country       0.57      0.80      0.67        20
       disco       0.50      0.55      0.52        20
      hiphop       0.79      0.75      0.77        20
        jazz       0.70      0.70      0.70        20
       metal       0.83      1.00      0.91        20
         pop       0.64      0.70      0.67        20
      reggae       0.68      0.65      0.67        20
        rock       0.58      0.35      0.44        20

    accuracy                           0.70       200
   macro avg       0.71      0.70      0.70       200
weighted avg       0.71      0.70      0.70       200
```

### Deep Learning (MLP) Results

- **Accuracy:** ~91%

### Confusion Matrix (MLP):

![Confusion Matrix (MLP)](images/confusion_matrix_mlp.png)

### Predicted Genre Distribution (MLP):

![Predicted Genre Distribution (MLP)](images/predicted_genre_distribution_mlp.png)

### Actual vs. Predicted Genre Distribution (MLP):

![Actual vs. Predicted Genre Distribution (MLP)](images/actual_vs_predicted_genre_distribution_mlp.png)

### Classification Report (MLP):

```
Classification Report (MLP):
              precision    recall  f1-score   support

       blues       0.95      0.95      0.95        22
   classical       1.00      0.96      0.98        28
     country       0.78      0.95      0.86        22
       disco       0.88      0.92      0.90        24
      hiphop       0.94      0.85      0.89        20
        jazz       0.89      0.84      0.86        19
       metal       1.00      1.00      1.00        12
         pop       0.89      0.81      0.85        21
      reggae       0.82      0.93      0.88        15
        rock       0.93      0.82      0.88        17

    accuracy                           0.91       200
   macro avg       0.91      0.90      0.91       200
weighted avg       0.91      0.91      0.91       200
```