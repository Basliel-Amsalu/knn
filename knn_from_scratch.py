"""
K-Nearest Neighbors — From Scratch with NumPy
===============================================
Concepts demonstrated:
  1. Loading & exploring the Iris dataset
  2. Train/test split
  3. Feature scaling (Standardization)
  4. Euclidean distance computation
  5. KNN prediction (majority voting)
  6. Accuracy evaluation
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# -- 1. Load Iris dataset ----------------------------------------------
# Iris has 150 samples, 4 features, 3 classes (setosa, versicolor, virginica)
iris = load_iris()
X = iris.data      # shape: (150, 4)
y = iris.target    # shape: (150,)

print("Dataset shape:", X.shape)
print("Feature names:", iris.feature_names)
print("Class names:", iris.target_names)
print("Class distribution:", np.bincount(y))


# -- 2. Train / Test split ---------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")


# -- 3. Feature Scaling (Standardization) ------------------------------
# KNN is distance-based — features with larger scales dominate distances.
# We standardize: z = (x - mean) / std, using ONLY training statistics.
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train_scaled = (X_train - mean) / std
X_test_scaled  = (X_test  - mean) / std


# -- 4. KNN Classifier from Scratch ------------------------------------
def euclidean_distance(a, b):
    """L2 distance: straight-line between points."""
    return np.sqrt(np.sum((a - b) ** 2))


def manhattan_distance(a, b):
    """L1 distance: sum of absolute differences (city-block)."""
    return np.sum(np.abs(a - b))


def knn_predict(X_train, y_train, x_test, k=3, distance_fn=euclidean_distance):
    """
    Predict the class for a single test sample x_test.

    Steps:
      1. Compute distances from x_test to every training sample.
      2. Find indices of the k smallest distances.
      3. Get the labels of those k neighbors.
      4. Return the most common label (majority vote).
    """
    distances = [distance_fn(x_train, x_test) for x_train in X_train]
    k_indices = np.argsort(distances)[:k]
    k_labels = y_train[k_indices]
    unique, counts = np.unique(k_labels, return_counts=True)
    return unique[np.argmax(counts)]


def knn_predict_batch(X_train, y_train, X_test, k=3, distance_fn=euclidean_distance):
    """Predict classes for all test samples."""
    return np.array([knn_predict(X_train, y_train, x, k, distance_fn) for x in X_test])


# -- 5. Make predictions -----------------------------------------------
k = 5
y_pred = knn_predict_batch(X_train_scaled, y_train, X_test_scaled, k=k)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n-- KNN from scratch (k={k}) --")
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")


# -- 6. Experiment with different k values -----------------------------
print("\n-- Effect of k on accuracy --")
for k in [1, 3, 5, 7, 9, 15]:
    y_pred = knn_predict_batch(X_train_scaled, y_train, X_test_scaled, k=k)
    acc = accuracy_score(y_test, y_pred)
    print(f"  k={k:2d}  Accuracy={acc:.4f}")


# -- 7. Manual prediction example --------------------------------------
print("\n-- Example prediction --")
sample = X_test_scaled[0]
true_label = y_test[0]
pred_label = knn_predict(X_train_scaled, y_train, sample, k=5)
print(f"True class: {iris.target_names[true_label]} "
      f"({true_label})")
print(f"Predicted:  {iris.target_names[pred_label]} "
      f"({pred_label})")
print(f"Correct: {true_label == pred_label}")


# -- 8. Compare distance metrics ---------------------------------------
print("\n-- Compare distance metrics (k=5) --")
for name, fn in [("euclidean", euclidean_distance), ("manhattan", manhattan_distance)]:
    y_pred = knn_predict_batch(X_train_scaled, y_train, X_test_scaled, k=5, distance_fn=fn)
    acc = accuracy_score(y_test, y_pred)
    print(f"  {name:10s}  Accuracy={acc:.4f}")
