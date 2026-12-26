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
ALL_MODELS = TABULAR_MODELS + ["cnn"]

DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "svm": "SVM (RBF)",
    "xgboost": "XGBoost",
    "mlp": "MLP (Keras)",
    "cnn": "CNN (mel spectrograms)",
}


def _song_val_split(groups, n, frac, seed):
    # validation songs for early stopping (split by song too)
    rng = np.random.default_rng(seed)
    groups = np.arange(n) if groups is None else np.asarray(groups)
    songs = rng.permutation(np.unique(groups))
    is_val = np.isin(groups, songs[: int(len(songs) * frac)])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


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

        tr, val = _song_val_split(groups, len(Xs), self.validation_split, self.random_state)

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


class SpectrogramCNN(BaseEstimator, ClassifierMixin):
    # small cnn on (n_mels, frames) log-mel spectrograms of 3 sec clips

    def __init__(self, filters=(16, 32, 64, 128), dropout=0.3, epochs=40, batch_size=64,
                 patience=8, validation_split=0.15, augment=True, random_state=42, verbose=0):
        self.filters = filters
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.validation_split = validation_split
        self.augment = augment
        self.random_state = random_state
        self.verbose = verbose

    def _build(self, input_shape, n_classes):
        import keras
        from keras import layers

        inp = layers.Input(shape=input_shape)
        x = inp
        for f in self.filters:
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            x = layers.MaxPooling2D(2)(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(self.dropout)(x)
        out = layers.Dense(n_classes, activation="softmax")(x)
        net = keras.Model(inp, out)
        net.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"])
        return net

    def _prep(self, X):
        return ((X - self.mean_) / self.std_)[..., None].astype(np.float32)

    def fit(self, X, y, groups=None):
        import keras
        import tensorflow as tf

        keras.utils.set_random_seed(self.random_state)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        tr, val = _song_val_split(groups, len(X), self.validation_split, self.random_state)
        # per mel band mean/std from the training clips only
        self.mean_ = X[tr].mean(axis=(0, 2), keepdims=True)[0]
        self.std_ = X[tr].std(axis=(0, 2), keepdims=True)[0] + 1e-6
        Xtr, Xval = self._prep(X[tr]), self._prep(X[val])

        train_ds = tf.data.Dataset.from_tensor_slices((Xtr, y[tr])).shuffle(len(tr), seed=self.random_state)
        if self.augment:
            train_ds = train_ds.map(_spec_augment, num_parallel_calls=tf.data.AUTOTUNE)
        train_ds = train_ds.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)

        self.net_ = self._build(Xtr.shape[1:], len(self.classes_))
        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        ]
        history = self.net_.fit(train_ds, validation_data=(Xval, y[val]), epochs=self.epochs,
                                callbacks=callbacks, verbose=self.verbose)
        self.epochs_trained_ = len(history.history["loss"])
        return self

    def predict_proba(self, X):
        return self.net_.predict(self._prep(X), batch_size=256, verbose=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _spec_augment(x, y):
    # mask one random band of mel bins and one of time frames (0 = mean after scaling)
    import tensorflow as tf

    n_f, n_t = tf.shape(x)[0], tf.shape(x)[1]
    fw = tf.random.uniform([], 0, 12, tf.int32)
    tw = tf.random.uniform([], 0, 20, tf.int32)
    f0 = tf.random.uniform([], 0, n_f - fw, tf.int32)
    t0 = tf.random.uniform([], 0, n_t - tw, tf.int32)
    f_keep = (tf.range(n_f) < f0) | (tf.range(n_f) >= f0 + fw)
    t_keep = (tf.range(n_t) < t0) | (tf.range(n_t) >= t0 + tw)
    mask = tf.cast(f_keep[:, None] & t_keep[None, :], x.dtype)[..., None]
    return x * mask, y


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
    if name == "cnn":
        return SpectrogramCNN(random_state=seed)
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(ALL_MODELS)}")


# keras models dont pickle well so they get saved to a separate .keras file

def save_bundle(bundle, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    estimator = bundle["estimator"]
    if isinstance(estimator, (KerasMLP, SpectrogramCNN)):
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
    if isinstance(estimator, (KerasMLP, SpectrogramCNN)):
        import keras

        estimator.net_ = keras.models.load_model(os.path.splitext(path)[0] + ".keras")
    return bundle


def default_model_path(model_name, dataset_name, models_dir="models"):
    return os.path.join(models_dir, f"{model_name}_{dataset_name}.joblib")
