from pathlib import Path

import cv2
import numpy as np
from keras.utils import to_categorical


class FinalEmotionsDataset:
    def __init__(self, labels, img_size):
        self.labels = labels
        self.img_size = img_size

    def final_data(self):
        IMG_SIZE = self.img_size
        X_train, y_train, X_val, y_val, X_test, y_test = [], [], [], [], [], []
        project_root = Path(__file__).resolve().parents[2]
        dataset_root = project_root / 'EmotionDataset'

        for split, X_data, y_data in (
            ('train', X_train, y_train),
            ('val', X_val, y_val),
            ('test', X_test, y_test),
        ):
            print('     Start data: ', split)
            
            split_path = dataset_root / split
            if not split_path.is_dir():
                raise FileNotFoundError(f'Dataset split not found: {split_path}')

            for folder_path in sorted(split_path.iterdir()):
                if not folder_path.is_dir():
                    continue

                folder = folder_path.name
                if folder not in self.labels:
                    raise KeyError(f'Unknown emotion folder {folder!r}; add it to labels')

                for file_path in folder_path.iterdir():
                    if not file_path.is_file() or file_path.suffix.lower() not in ('.jpg', '.png'):
                        continue

                    image = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
                    if image is None:
                        
                        print("No image ")
                        continue
                        
                    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                    X_data.append(image.reshape(IMG_SIZE, IMG_SIZE, 1))
                    y_data.append(self.labels[folder])

        X_train = np.array(X_train, dtype=np.float32) / 255.0
        y_train = np.array(y_train)

        X_val = np.array(X_val, dtype=np.float32) / 255.0
        y_val = np.array(y_val)

        X_test = np.array(X_test, dtype=np.float32) / 255.0
        y_test = np.array(y_test)

        y_train = to_categorical(y_train, num_classes=9)
        y_val = to_categorical(y_val, num_classes=9)
        y_test = to_categorical(y_test, num_classes=9)

        return X_train, y_train, X_val, y_val, X_test, y_test