# CNN Image Classifier - Fashion MNIST

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# 1. Load Data - 60,000 train + 10,000 test images
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# 2. Preprocessing - Normalize + Reshape for CNN
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

print(f"Train shape: {x_train.shape}, Test shape: {x_test.shape}")

# 3. Data Augmentation + CNN Model
model = models.Sequential([
    # Augmentation - inside model, easy
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),

    # Conv Block 1
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),

    # Conv Block 2
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    # Conv Block 3
    layers.Conv2D(64, (3, 3), activation='relu'),

    # Dense
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),  # to reduce overfitting
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()


early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

# 5. Train - 10 epochs
history = model.fit(x_train, y_train,
                    epochs=10,
                    batch_size=128,
                    validation_split=0.2,
                    callbacks=[early_stop],
                    verbose=1)

# 6. Evaluate
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nFINAL TEST ACCURACY: {test_acc * 100:.2f}%")
print(f"FINAL TEST LOSS: {test_loss:.4f}")

# 7. Confusion Matrix
y_pred = np.argmax(model.predict(x_test), axis=1)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


model.save("cnn_fashion_mnist.h5")
print("\nModel saved as cnn_fashion_mnist.h5")
