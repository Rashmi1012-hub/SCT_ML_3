# Task 03: Image Classification using Support Vector Machine (SVM)

## Objective

The goal of this task is to implement a Support Vector Machine (SVM) model to classify images of cats and dogs using a dataset from Kaggle.

---

##  Dataset

Dataset used: Dogs vs Cats Classification Dataset
https://www.kaggle.com/c/dogs-vs-cats/data

Folder structure:

```
dogs-vs-cats-classification/
   └── train/
         ├── cats/
         ├── dogs/
```

Each folder contains images belonging to its respective class.

---

##  Technologies Used

* Python
* OpenCV (cv2)
* NumPy
* Scikit-learn

---

##  Methodology

1. **Data Loading**

   * Images are loaded from the dataset directory.
   * Each image is resized to 64×64 pixels.

2. **Preprocessing**

   * Convert images to grayscale.
   * Flatten images into 1D arrays.
   * Normalize pixel values (0–255 → 0–1).

3. **Label Encoding**

   * Cats → 0
   * Dogs → 1

4. **Train-Test Split**

   * Dataset split into 80% training and 20% testing.
   * Stratified split ensures both classes are balanced.

5. **Model Training**

   * SVM with RBF kernel is used.
   * Parameters:

     * C = 5
     * gamma = 'scale'

6. **Evaluation**

   * Accuracy score
   * Classification report (precision, recall, F1-score)

7. **Prediction & Visualization**

   * The model predicts the class of a new image.
   * The image is displayed with predicted label using OpenCV.

---

## How to Run

1. Install required libraries:

```
pip install opencv-python numpy scikit-learn
```

2. Update dataset path in code:

```
DATASET_PATH = "your_dataset_path/train"
```

3. Run the script:

```
python SVM.py
```

4. Output:

   * Accuracy and classification report in terminal
   * Image window showing prediction

---

## Sample Output

* Accuracy: ~0.59
* Classification report showing performance for both classes
* Image displayed with predicted label (Cat/Dog)

---

## Notes

* Some images in the dataset may be corrupted (handled using try-except).
* SVM with raw pixel values gives moderate accuracy (~60%).
* Performance can be improved using feature extraction (HOG) or deep learning (CNN).

---

## Future Improvements

* Use HOG (Histogram of Oriented Gradients) features
* Implement CNN for higher accuracy
* Add data augmentation
* Use larger dataset for better generalization

---

##  Conclusion

The SVM model successfully classifies cat and dog images with moderate accuracy. This task demonstrates the complete pipeline of image classification including preprocessing, training, evaluation, and prediction.

---

