import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -----------------------------
# Paths
# -----------------------------
DATA_DIR = "data"
IMG_DIR = os.path.join(DATA_DIR, "images")
CSV_PATH = os.path.join(DATA_DIR, "housing.csv")

# -----------------------------
# Load CSV
# -----------------------------
df = pd.read_csv(CSV_PATH)

# Tabular features & target
X_tab = df[["bedrooms", "bathrooms", "area"]].values
y = df["price"].values

# -----------------------------
# Load Images (id → house{id}.jpg)
# -----------------------------
images = []

for house_id in df["id"]:
    img_path = os.path.join(IMG_DIR, f"house{house_id}.jpg")

    img = cv2.imread(img_path)
    img = cv2.resize(img, (128, 128))
    img = img / 255.0

    images.append(img)

X_img = np.array(images)

# -----------------------------
# Train-Test Split
# -----------------------------
X_img_train, X_img_test, X_tab_train, X_tab_test, y_train, y_test = train_test_split(
    X_img, X_tab, y, test_size=0.2, random_state=42
)

# -----------------------------
# CNN for Image Input
# -----------------------------
image_input = layers.Input(shape=(128, 128, 3))
x = layers.Conv2D(32, (3, 3), activation="relu")(image_input)
x = layers.MaxPooling2D()(x)
x = layers.Conv2D(64, (3, 3), activation="relu")(x)
x = layers.MaxPooling2D()(x)
x = layers.Flatten()(x)

# -----------------------------
# Tabular Input
# -----------------------------
tabular_input = layers.Input(shape=(3,))
t = layers.Dense(32, activation="relu")(tabular_input)

# -----------------------------
# Combine Image + Tabular
# -----------------------------
combined = layers.concatenate([x, t])
z = layers.Dense(64, activation="relu")(combined)
z = layers.Dense(1)(z)

# -----------------------------
# Build Model
# -----------------------------
model = models.Model(inputs=[image_input, tabular_input], outputs=z)

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

# -----------------------------
# Train
# -----------------------------
model.fit(
    [X_img_train, X_tab_train],
    y_train,
    epochs=10,
    batch_size=2,
    verbose=1
)

# -----------------------------
# Evaluate
# -----------------------------
preds = model.predict([X_img_test, X_tab_test])

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))

print("MAE:", mae)
print("RMSE:", rmse)

# -----------------------------
# Save Model
# -----------------------------
model.save("multimodal_housing_model.h5")
print("Model saved successfully")
