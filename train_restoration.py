import os
import tensorflow as tf
from tensorflow.keras import layers, Model

IMG_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 20

# ✅ Create model folder if not exists
os.makedirs("model", exist_ok=True)

# ---------- LOAD DATA (Normal images only) ----------
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset/classifier",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode=None
)

# Normalize
dataset = dataset.map(lambda x: x / 255.0)

# Autoencoder input = output
dataset = dataset.map(lambda x: (x, x))

# ---------- MODEL ----------
inputs = layers.Input((IMG_SIZE, IMG_SIZE, 3))

# Encoder
c1 = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
p1 = layers.MaxPooling2D()(c1)

c2 = layers.Conv2D(64, 3, activation='relu', padding='same')(p1)
p2 = layers.MaxPooling2D()(c2)

# Bottleneck
b = layers.Conv2D(128, 3, activation='relu', padding='same')(p2)

# Decoder
u1 = layers.UpSampling2D()(b)
u1 = layers.Concatenate()([u1, c2])
c3 = layers.Conv2D(64, 3, activation='relu', padding='same')(u1)

u2 = layers.UpSampling2D()(c3)
u2 = layers.Concatenate()([u2, c1])
c4 = layers.Conv2D(32, 3, activation='relu', padding='same')(u2)

outputs = layers.Conv2D(3, 1, activation='sigmoid')(c4)

model = Model(inputs, outputs)

model.compile(optimizer='adam', loss='mae')

# ---------- TRAIN ----------
model.fit(dataset, epochs=EPOCHS)

# ---------- SAVE ----------
model.save("model/restoration_autoencoder.keras")

print("✅ Model saved successfully!")
