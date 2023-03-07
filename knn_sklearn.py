"""
K-Nearest Neighbors — scikit-learn Comparison
==============================================
Same pipeline as knn_from_scratch.py, using sklearn's built-in
KNeighborsClassifier for comparison.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ── 1. Load data ──────────────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


# ── 2. Scale features ─────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)


# ── 3. Train sklearn KNN ──────────────────────────────────────────────
k = 5
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train_scaled, y_train)

y_pred = knn.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print(f"── sklearn KNN (k={k}) ──")
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ── 4. Compare different k values ─────────────────────────────────────
print("\n── Effect of k on accuracy ──")
for k in [1, 3, 5, 7, 9, 15]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test_scaled))
    print(f"  k={k:2d}  Accuracy={acc:.4f}")


# ── 5. Try different distance metrics ─────────────────────────────────
print("\n── Effect of distance metric (k=5) ──")
for metric in ['euclidean', 'manhattan', 'chebyshev', 'minkowski']:
    knn = KNeighborsClassifier(n_neighbors=5, metric=metric)
    knn.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test_scaled))
    print(f"  {metric:12s}  Accuracy={acc:.4f}")


# ── 6. Try weighted vs uniform voting ─────────────────────────────────
print("\n── Uniform vs Distance-weighted voting (k=5) ──")
for weights in ['uniform', 'distance']:
    knn = KNeighborsClassifier(n_neighbors=5, weights=weights)
    knn.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test_scaled))
    print(f"  {weights:10s}  Accuracy={acc:.4f}")
