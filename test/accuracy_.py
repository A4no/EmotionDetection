from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error

labels = {
    "angry": 0,
    "confused": 1,
    "disgust": 2,
    "fear": 3,
    "happy": 4,
    "neutral": 5,
    "sad": 6,
    "shy": 7,
    "surprise": 8,
}


def main():
    prep_dir = project_root / "EmotionDataset" / "preprocessed"
    test_csv_path = prep_dir / "test_labels.csv"
    test_npy_path = prep_dir / "X_test.npy"

    if not test_csv_path.exists():
        raise FileNotFoundError(f"Test labels CSV not found: {test_csv_path}")
    if not test_npy_path.exists():
        raise FileNotFoundError(f"Test NPY not found: {test_npy_path}")

    test_df = pd.read_csv(test_csv_path)
    X_test = np.load(test_npy_path)

    if "label" not in test_df.columns:
        raise ValueError(f"'label' column not found in {test_csv_path}. Columns: {list(test_df.columns)}")

    label_col = test_df["label"]
    if pd.api.types.is_numeric_dtype(label_col):
        y_test_arr = label_col.to_numpy(dtype=np.int64).reshape(-1)
    else:
        mapped = label_col.astype(str).str.strip().str.lower().map(labels)
        if mapped.isna().any():
            unknown = sorted(label_col[mapped.isna()].unique().tolist())
            raise ValueError(f"Unknown labels found in CSV: {unknown}")
        y_test_arr = mapped.to_numpy(dtype=np.int64).reshape(-1)

    model_path = project_root / "model" / "model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)

    y_pred = np.asarray(model.predict(X_test, verbose=0))
    if y_pred.ndim > 1 and y_pred.shape[1] > 1:
        y_pred_classes = np.argmax(y_pred, axis=1).reshape(-1)
    else:
        y_pred_classes = np.rint(y_pred.reshape(-1)).astype(np.int64)

    acc = accuracy_score(y_test_arr, y_pred_classes)
    mae = mean_absolute_error(y_test_arr, y_pred_classes)

    print(f"Samples: {len(y_test_arr)}")
    print(f"Accuracy: {acc:.4f}")
    print(f"MAE: {mae:.4f}")


if __name__ == "__main__":
    main()