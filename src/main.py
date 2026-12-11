import csv
import ctypes
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np

from trainer import MainModel

warnings.filterwarnings("ignore")

project_root = Path(__file__).resolve().parents[1]
preprocessed_dir = project_root / "EmotionDataset" / "preprocessed"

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

def load_labels_from_csv(csv_path: Path, num_classes: int) -> np.ndarray:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Labels CSV not found: {csv_path}")

    class_indices = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            class_indices.append(int(row["label"]))

    y_arr = np.array(class_indices, dtype=np.int32)
    return np.eye(num_classes, dtype=np.float32)[y_arr]


def Data(label_map):
    num_classes = len(label_map)

    if not preprocessed_dir.is_dir():
        raise FileNotFoundError(
            f"Preprocessed directory not found: {preprocessed_dir}. "
            "Nax naxapes ashkhatetsru `to_csv_.py` fayly!"
        )

    X_train = np.load(preprocessed_dir / "X_train.npy")
    X_val = np.load(preprocessed_dir / "X_val.npy")
    X_test = np.load(preprocessed_dir / "X_test.npy")

    y_train = load_labels_from_csv(preprocessed_dir / "train_labels.csv", num_classes)
    y_val = load_labels_from_csv(preprocessed_dir / "val_labels.csv", num_classes)
    y_test = load_labels_from_csv(preprocessed_dir / "test_labels.csv", num_classes)

    print(f"X train shape: {X_train.shape} | y train shape: {y_train.shape}")
    print(f"X val shape:   {X_val.shape} | y val shape:   {y_val.shape}")
    print(f"X test shape:  {X_test.shape} | y test shape:  {y_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test


def save_history_json(history, output_path: Path):
    if history is None or not hasattr(history, "history"):
        raise ValueError(
            "model.model_fit()-ը history օբյեկտ չվերադարձրեց։ "
            "trainer.py-ի model_fit()-ում ավելացրու `return self.model.fit(...)`։"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    serializable_history = {
        metric: [float(val) for val in values]
        for metric, values in history.history.items()
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(serializable_history, f, indent=2)

    print(f"History saved to: {output_path}")


def Train(X_train, y_train, X_val, y_val, X_test, y_test):
    trainer = MainModel(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test=X_test,
        y_test=y_test,
        epochs=100,
        num_classes=len(labels),
    )
    trainer.model()
    trainer.model_summary()
    trainer.model_compile("adam", 1e-4)
    history = trainer.model_fit(batch_size=64)

    model_dir = project_root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    save_history_json(history, model_dir / "history.json")
    joblib.dump(trainer.model, model_dir / "model1.keras")
    print(f"Model saved to: {model_dir / 'model.keras'}")

    if X_test is not None and y_test is not None and len(X_test) > 0:
        test_loss, test_acc = trainer.model.evaluate(X_test, y_test, verbose=0)
        print(f"Final Test Loss: {test_loss:.4f} | Final Test Accuracy: {test_acc:.4f}")


def main():
    try:
        print("Start collect Dataset")
        X_train, y_train, X_val, y_val, X_test, y_test = Data(labels)
        print("Over Data")

        time.sleep(1)
        print("Start train model")
        Train(X_train, y_train, X_val, y_val, X_test, y_test)
        print("Over train model")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()