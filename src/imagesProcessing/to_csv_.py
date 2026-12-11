import csv
from pathlib import Path
import cv2
import numpy as np
from keras.utils import to_categorical

from final_dataset import FinalEmotionsDataset


project_root = Path(__file__).resolve().parents[2]
output_dir = project_root / "EmotionDataset" / "preprocessed"
main_data = project_root / "EmotionDataset" / "raw"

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


def load_from_raw_dir(raw_root: Path, label_map: dict, img_size: int):
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_root}")

    num_classes = len(label_map)
    X_train, y_train, X_val, y_val, X_test, y_test = [], [], [], [], [], []

    for split, X_list, y_list in (
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ):
        print("     Start data: ", split)
        split_path = raw_root / split
        if not split_path.is_dir():
            raise FileNotFoundError(f"Dataset split not found: {split_path}")

        for folder_path in sorted(split_path.iterdir()):
            if not folder_path.is_dir():
                continue

            folder = folder_path.name
            if folder not in label_map:
                raise KeyError(f"Unknown emotion folder {folder!r}; add it to labels")

            for file_path in sorted(folder_path.iterdir()):
                if not file_path.is_file() or file_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue

                image = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    print("No image ")
                    continue

                resized = cv2.resize(image, (img_size, img_size))
                X_list.append(resized.reshape(img_size, img_size, 1))
                y_list.append(label_map[folder])

    X_train_arr = np.array(X_train, dtype=np.float32) / 255.0
    X_val_arr = np.array(X_val, dtype=np.float32) / 255.0
    X_test_arr = np.array(X_test, dtype=np.float32) / 255.0

    y_train_cat = to_categorical(np.array(y_train, dtype=np.int32), num_classes=num_classes)
    y_val_cat = to_categorical(np.array(y_val, dtype=np.int32), num_classes=num_classes)
    y_test_cat = to_categorical(np.array(y_test, dtype=np.int32), num_classes=num_classes)

    return X_train_arr, y_train_cat, X_val_arr, y_val_cat, X_test_arr, y_test_cat


def load_real_dataset(raw_root: Path, label_map: dict, img_size: int = 48):
    try:
        dataset = FinalEmotionsDataset(img_size=img_size, labels=label_map, dataset_root=raw_root)
        return dataset.final_data()
    except TypeError:
        return load_from_raw_dir(raw_root, label_map, img_size)


def save_labels_to_csv(y_one_hot: np.ndarray, csv_path: Path, label_map: dict):
    inv_labels = {v: k for k, v in label_map.items()}
    class_indices = np.argmax(y_one_hot, axis=1)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "label", "emotion"])
        for idx, cls_id in enumerate(class_indices):
            cls_int = int(cls_id)
            writer.writerow([idx, cls_int, inv_labels.get(cls_int, "unknown")])

    print(f"Saved labels CSV: {csv_path}")


def main():
    print(f"Starting dataset preprocessing from: {main_data}")
    X_train, y_train, X_val, y_val, X_test, y_test = load_real_dataset(
        raw_root=main_data,
        label_map=labels,
        img_size=64,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "X_test.npy", X_test)
    print(f"Saved image arrays (.npy) to: {output_dir}")

    save_labels_to_csv(y_train, output_dir / "train_labels.csv", labels)
    save_labels_to_csv(y_val, output_dir / "val_labels.csv", labels)
    save_labels_to_csv(y_test, output_dir / "test_labels.csv", labels)

    print("\nDataset preprocessing completed successfully!")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    print(f"X_test:  {X_test.shape}, y_test:  {y_test.shape}")

if __name__ == "__main__":
    main()