import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# -------------------------
# SETTINGS
# -------------------------
DATASET_PATH = r"C:\Users\rashm\OneDrive\Documents\ML\dogs-vs-cats-classification\train"
IMG_SIZE = 64
LIMIT = 500

# -------------------------
# LOAD DATA
# -------------------------
def load_data(data_dir):
    data = []
    labels = []

    for label in ["cats", "dogs"]:
        path = os.path.join(data_dir, label)

        if not os.path.exists(path):
            print("Folder not found:", path)
            continue

        class_num = 0 if label == "cats" else 1

        print("Loading", label)

        for i, img in enumerate(os.listdir(path)):
            if i >= LIMIT:
                break

            try:
                img_path = os.path.join(path, img)
                image = cv2.imread(img_path)

                if image is None:
                    continue

                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                data.append(gray.flatten())
                labels.append(class_num)

            except:
                continue

    return np.array(data), np.array(labels)

# -------------------------
# LOAD DATASET
# -------------------------
print("Loading dataset...")
X, y = load_data(DATASET_PATH)

if len(X) == 0:
    print("No data loaded. Check dataset path.")
    exit()

# Normalize
X = X / 255.0

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------
# TRAIN MODEL
# -------------------------
model = SVC(kernel='rbf', C=5, gamma='scale')
model.fit(X_train, y_train)

# -------------------------
# EVALUATE
# -------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------
# PREDICT + SHOW IMAGE
# -------------------------
def predict_and_show(path):
    img = cv2.imread(path)

    if img is None:
        print("Image not found")
        return

    display_img = cv2.resize(img, (300, 300))

    gray = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = gray.flatten().reshape(1, -1) / 255.0

    pred = model.predict(gray)
    label = "Dog" if pred[0] == 1 else "Cat"

    # Put prediction text on image
    cv2.putText(display_img, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    # SHOW IMAGE
    cv2.imshow("Prediction", display_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# -------------------------
# TEST (SHOW 5 IMAGES)
# -------------------------
test_cat_folder = os.path.join(DATASET_PATH, "cats")

for i in range(5):
    img_name = os.listdir(test_cat_folder)[i]
    img_path = os.path.join(test_cat_folder, img_name)
    predict_and_show(img_path)