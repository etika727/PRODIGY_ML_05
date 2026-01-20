# ============================================
# FOOD RECOGNITION + CALORIE ESTIMATION (SAFE)
# SINGLE JUPYTER NOTEBOOK CODE
# ============================================

import os, cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# ---------- CONFIG ----------
DATASET_PATH = r"C:/Users/win 10/Downloads/images"
IMG_SIZE = 64
EPOCHS = 5
BATCH_SIZE = 32
MAX_CLASSES = 10
MAX_IMAGES_PER_CLASS = 200

# ---------- LOAD DATA (ROBUST & SAFE) ----------
X, y = [], []

food_classes = []
for cls in sorted(os.listdir(DATASET_PATH)):
    cls_path = os.path.join(DATASET_PATH, cls)
    if os.path.isdir(cls_path):
        food_classes.append(cls)
    if len(food_classes) == MAX_CLASSES:
        break

print("Selected classes:", food_classes)

for food in food_classes:
    food_path = os.path.join(DATASET_PATH, food)
    images = [img for img in os.listdir(food_path) if img.lower().endswith(".jpg")]
    images = images[:MAX_IMAGES_PER_CLASS]

    for img_name in images:
        img_path = os.path.join(food_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        X.append(img)
        y.append(food)

X = np.array(X)
y = np.array(y)

print("Total images loaded:", len(X))
print("Dataset shape:", X.shape)

if len(X) == 0:
    raise ValueError("❌ No images loaded. Check DATASET_PATH.")

# ---------- ENCODE LABELS (FIXED) ----------
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y = to_categorical(y_encoded)

# ---------- SPLIT (FIXED STRATIFY) ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# ---------- CNN MODEL ----------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(y.shape[1], activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ---------- TRAIN ----------
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2
)

# ---------- EVALUATE ----------
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

# ---------- ACCURACY & LOSS PLOTS ----------
plt.figure(figsize=(12,4))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Loss')
plt.legend()

plt.show()

# ---------- CALORIE DATABASE ----------
calorie_map = {
    "pizza": 266,
    "hamburger": 295,
    "apple_pie": 237,
    "caesar_salad": 180,
    "chocolate_cake": 371,
    "donuts": 452,
    "french_fries": 312,
    "fried_rice": 163,
    "grilled_cheese_sandwich": 392,
    "ice_cream": 207
}

# ---------- PREDICTION FUNCTION ----------
def predict_food_and_calories(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = img.reshape(1, IMG_SIZE, IMG_SIZE, 3)

    pred = model.predict(img)
    food = le.inverse_transform([np.argmax(pred)])[0]
    calories = calorie_map.get(food, "Unknown")

    return food, calories

# ---------- SAVE MODEL ----------
model.save("food_calorie_model.h5")
print("Model saved as food_calorie_model.h5")

# ---------- TEST (OPTIONAL) ----------
# food, calories = predict_food_and_calories("test.jpg")
# print("Predicted Food:", food)
# print("Calories:", calories, "kcal")
