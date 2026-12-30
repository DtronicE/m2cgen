import time
from pathlib import Path

import m2cgen as m2c
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

FEATURES = 6
TRAIN_ROWS = 50000
TEST_ROWS = 100000
TREES = 100
SINGLE_ROW_REPEATS = 500

build = Path("build")
build.mkdir(exist_ok=True)

X, y = make_classification(
    n_samples=TRAIN_ROWS + TEST_ROWS,
    n_features=FEATURES,
    n_informative=5,
    n_redundant=0,
    n_repeated=0,
    n_clusters_per_class=2,
    weights=[0.8, 0.2],
    flip_y=0.02,
    class_sep=1.2,
    random_state=42,
)
X = X.astype(np.float64)
X_train, X_test = X[:TRAIN_ROWS], X[TRAIN_ROWS:]
y_train, y_test = y[:TRAIN_ROWS], y[TRAIN_ROWS:]

model = RandomForestClassifier(
    n_estimators=TREES,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=1,
).fit(X_train, y_train)

if model.n_features_in_ != FEATURES or list(model.classes_) != [0, 1]:
    raise RuntimeError("expected 6 features and binary classes 0/1")

(build / "model.c").write_text(
    m2c.export_to_c(model, function_name="treesprint_score"),
    encoding="ascii",
)
X_test.tofile(build / "test.bin")
python_predictions = model.predict(X_test)
python_predictions.astype(np.uint8).tofile(build / "py_predictions.bin")

model.predict(X_test[:100])
t0 = time.perf_counter()
batch_predictions = model.predict(X_test)
batch = time.perf_counter() - t0
t0 = time.perf_counter()
for i in range(SINGLE_ROW_REPEATS):
    model.predict(X_test[i:i + 1])
single = (time.perf_counter() - t0) / SINGLE_ROW_REPEATS

agreement = np.mean(batch_predictions == y_test)
print(
    f"Python batch: {batch * 1e9 / len(X_test):.0f} ns/row, "
    f"single row: {single * 1e6:.0f} us"
)
print(f"Python test accuracy: {agreement:.3%}")
