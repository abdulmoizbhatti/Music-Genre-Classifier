import os

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

TABULAR_MODELS = ["random_forest", "svm", "xgboost", "mlp"]

DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "svm": "SVM (RBF)",
    "xgboost": "XGBoost",
    "mlp": "MLP (Keras)",
}


class KerasMLP(BaseEstimator, ClassifierMixin):

    def __init__(self, hidden=(128, 64), dropout=0.3, epochs=300, batch_size=32,
                 patience=20, validation_split=0.15, random_state=42, verbose=0):
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.validation_split = validation_split
        self.random_state = random_state
        self.verbose = verbose

    def _build(self, n_features, n_classes):
        import keras
        from keras import layers

        net = keras.Sequential([layers.Input(shape=(n_features,))])
        for units in self.hidden:
            net.add(layers.Dense(units, activation="relu"))
            net.add(layers.Dropout(self.dropout))
        net.add(layers.Dense(n_classes, activation="softmax"))
        net.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return net

    def fit(self, X, y, groups=None):
        import keras

        keras.utils.set_random_seed(self.random_state)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)

        # validation songs for early stopping (split by song too)
        rng = np.random.default_rng(self.random_state)
        groups = np.arange(len(Xs)) if groups is None else np.asarray(groups)
        songs = rng.permutation(np.unique(groups))
        val_songs = songs[: int(len(songs) * self.validation_split)]
        is_val = np.isin(groups, val_songs)
        val, tr = np.flatnonzero(is_val), np.flatnonzero(~is_val)

        self.net_ = self._build(Xs.shape[1], len(self.classes_))
        stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=self.patience, restore_best_weights=True
        )
        history = self.net_.fit(
            Xs[tr], y[tr], validation_data=(Xs[val], y[val]),
            epochs=self.epochs, batch_size=self.batch_size, callbacks=[stop], verbose=self.verbose,
        )
        self.epochs_trained_ = len(history.history["loss"])
        return self

    def predict_proba(self, X):
        return self.net_.predict(self.scaler_.transform(X), verbose=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def available_models():
    return [m for m in TABULAR_MODELS if m != "xgboost" or XGBOOST_AVAILABLE]


def build_model(name, seed=42):
    if name == "random_forest":
        return make_pipeline(
            StandardScaler(), RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
        )
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, probability=True, random_state=seed))
    if name == "xgboost":
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost not installed (pip install xgboost)")
        return xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, eval_metric="mlogloss",
            n_jobs=-1, random_state=seed,
        )
    if name == "mlp":
        return KerasMLP(random_state=seed)
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(TABULAR_MODELS)}")


# keras models dont pickle well so they get saved to a separate .keras file

def save_bundle(bundle, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    estimator = bundle["estimator"]
    if isinstance(estimator, KerasMLP):
        keras_path = os.path.splitext(path)[0] + ".keras"
        estimator.net_.save(keras_path)
        net, estimator.net_ = estimator.net_, None
        try:
            joblib.dump(bundle, path)
        finally:
            estimator.net_ = net
    else:
        joblib.dump(bundle, path)
    print(f"Model saved to {path}")


def load_bundle(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found, train it first with --train")
    bundle = joblib.load(path)
    estimator = bundle["estimator"]
    if isinstance(estimator, KerasMLP):
        import keras

        estimator.net_ = keras.models.load_model(os.path.splitext(path)[0] + ".keras")
    return bundle


def default_model_path(model_name, dataset_name, models_dir="models"):
    return os.path.join(models_dir, f"{model_name}_{dataset_name}.joblib")
