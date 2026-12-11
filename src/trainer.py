from pathlib import Path
import numpy as np
from keras import Sequential, regularizers
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
    RandomFlip,
    RandomRotation,
)
from keras.optimizers import Adam, SGD
from keras.utils import to_categorical

class MainModel:
    def __init__(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test=None,
        y_test=None,
        epochs=50,
        num_classes=9,
        model_save_path=None,
    ):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.X_test = X_test
        self.y_test = y_test
        self.epochs = epochs
        self.num_classes = num_classes
        self.model_save_path = Path(model_save_path) if model_save_path else Path("model/best_model.keras")
        self.history = None

    def model(self):
        img_size = self.X_train.shape[1]
        channels = self.X_train.shape[-1]
        l2_reg = regularizers.l2(1e-4)

        self.model = Sequential([
            Conv2D(256, (3, 3), padding="same", activation="relu", kernel_regularizer=l2_reg, input_shape=(img_size, img_size, channels)),
            BatchNormalization(),
            MaxPooling2D((2, 2)),

            Conv2D(128, (3, 3), padding="same", activation="relu", kernel_regularizer=l2_reg),
            BatchNormalization(),
            MaxPooling2D((2, 2)),

            Conv2D(80, (3, 3), padding="same", activation="relu", kernel_regularizer=l2_reg),
            BatchNormalization(),
            MaxPooling2D((2, 2)),

            Conv2D(64, (3, 3), padding="same", activation="relu", kernel_regularizer=l2_reg),
            BatchNormalization(),
            MaxPooling2D((2, 2)),

            Flatten(),
            Dense(64, activation="relu", kernel_regularizer=l2_reg),
            Dropout(0.4),
            Dense(32, activation="relu", kernel_regularizer=l2_reg),
            Dropout(0.3),
            Dense(16, activation="relu", kernel_regularizer=l2_reg),
            Dropout(0.3),
            Dense(self.num_classes, activation="softmax"),
        ])

    def model_summary(self):
        self.model.summary()

    def model_compile(self, opitimizer, learning_rate):
        if opitimizer == "adam":
            opt = Adam(learning_rate=learning_rate, clipnorm=1.0)
        elif opitimizer == "sgd":
            opt = SGD(learning_rate=learning_rate, momentum=0.9, clipnorm=1.0)
        else:
            raise ValueError(f"Unsupported optimizer: {opitimizer}")

        self.model.compile(
            optimizer=opt,
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

    def _to_categorical_if_needed(self, y):
        y_arr = np.asarray(y)
        if y_arr.ndim == 1:
            return to_categorical(y_arr.astype(np.int32), num_classes=self.num_classes)
        return y_arr

    def model_fit(self, batch_size=64):
        y_train_cat = self._to_categorical_if_needed(self.y_train)
        y_val_cat = self._to_categorical_if_needed(self.y_val)

        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)
        keras_path = self.model_save_path.with_suffix(".keras")

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=4,
                min_lr=1e-6,
                verbose=1,
            ),
            ModelCheckpoint(
                filepath=str(keras_path),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
        ]

        self.history = self.model.fit(
            self.X_train,
            y_train_cat,
            validation_data=(self.X_val, y_val_cat),
            epochs=self.epochs,
            batch_size=batch_size,
            shuffle=True,
            callbacks=callbacks,
        )
        return self.history