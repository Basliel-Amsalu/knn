"""
KNN: Math Deep Dive
====================
Topics: Distance metrics, bias-variance tradeoff, Curse of Dimensionality
"""

import numpy as np


# ═══════════════════════════════════════════════════════════════════════
# 1. DISTANCE METRICS — how we measure "nearest"
# ═══════════════════════════════════════════════════════════════════════
# All distance metrics must satisfy:
#   (a) d(x,y) >= 0          (non-negativity)
#   (b) d(x,y) = 0 iff x=y   (identity)
#   (c) d(x,y) = d(y,x)      (symmetry)
#   (d) d(x,z) <= d(x,y)+d(y,z)  (triangle inequality)

def euclidean(p, q):
    """L2 norm: sqrt(sum((p_i - q_i)^2)). Straight-line distance."""
    return np.sqrt(np.sum((p - q) ** 2))


def manhattan(p, q):
    """L1 norm: sum(|p_i - q_i|). City-block distance (grid movement)."""
    return np.sum(np.abs(p - q))


def chebyshev(p, q):
    """L-infinity norm: max(|p_i - q_i|). King-move on a chessboard."""
    return np.max(np.abs(p - q))


def minkowski(p, q, r=3):
    """Generalized: (sum(|p_i - q_i|^r))^(1/r). L1=Manhattan, L2=Euclidean."""
    return np.power(np.sum(np.abs(p - q) ** r), 1 / r)


# Visualize: unit circles for each metric (points at distance = 1 from origin)
print("-- Distance Metrics - Unit Circle Comparison --")
print("Points where d((x,y), origin) = 1")

theta = np.linspace(0, 2 * np.pi, 400)
origin = np.array([0.0, 0.0])

# For each angle, find the point at distance 1 from origin
euclidean_pts = np.column_stack([np.cos(theta), np.sin(theta)])

manhattan_pts = []
for t in theta:
    x, y = np.cos(t), np.sin(t)
    scale = 1 / (np.abs(x) + np.abs(y))
    manhattan_pts.append([x * scale, y * scale])
manhattan_pts = np.array(manhattan_pts)

chebyshev_pts = []
for t in theta:
    x, y = np.cos(t), np.sin(t)
    scale = 1 / max(np.abs(x), np.abs(y))
    chebyshev_pts.append([x * scale, y * scale])
chebyshev_pts = np.array(chebyshev_pts)

print(f"  Euclid: 4 points at (±1, 0), (0, ±1) — a circle")
print(f"  Manhat: 4 points at (±1, 0), (0, ±1) — a diamond")
print(f"  Chebys: 4 points at (±1, ±1)         — a square")


# ═══════════════════════════════════════════════════════════════════════
# 2. BIAS-VARIANCE TRADEOFF — why k matters
# ═══════════════════════════════════════════════════════════════════════
#
# k=1: LOW bias, HIGH variance
#   - Decision boundary is extremely wiggly (follows every training point)
#   - Overfits: captures noise as if it were signal
#   - If you retrain on a different sample, boundary changes a lot
#
# k=n (all data): HIGH bias, LOW variance
#   - Always predicts the majority class of the entire dataset
#   - Underfits: ignores all structure
#   - Stable across different training sets (always same answer)
#
# Optimal k: sweet spot where total error = bias^2 + variance + irreducible_error
#            is minimized.

print("\n-- Bias-Variance Tradeoff for k --")
print("  k  |  Bias  | Variance |  Error Type")
print("-----+--------+----------+-------------")
print("  1  |  Low   |   High   |  Overfitting")
print("  ~5 | Medium |  Medium  |  Sweet spot")
print("  n  |  High  |   Low    |  Underfitting")

# Simulate: generate data from a simple distribution and measure bias/variance
# for different k values
np.random.seed(42)


def true_function(x):
    return np.sin(x * 2) * 0.5 + 0.5


print("\n-- Simulated Bias^2 and Variance for different k (on synthetic data) --")

n_trials = 100
n_train = 50
n_test = 200

k_values = [1, 3, 5, 9, 15, 25, 50]
X_test_sim = np.linspace(0, 1, n_test)

for k in k_values:
    predictions = np.zeros((n_trials, n_test))

    for trial in range(n_trials):
        X_train_sim = np.random.rand(n_train)
        y_train_sim = true_function(X_train_sim) + np.random.normal(0, 0.15, n_train)

        for i, x in enumerate(X_test_sim):
            dists = np.abs(X_train_sim - x)
            idx = np.argsort(dists)[:k]
            predictions[trial, i] = np.mean(y_train_sim[idx])

    y_true = true_function(X_test_sim)

    # Bias^2 = (mean prediction - true value)^2, averaged over all test points
    mean_pred = predictions.mean(axis=0)
    bias_sq = np.mean((mean_pred - y_true) ** 2)

    # Variance = variance of predictions, averaged over all test points
    variance = np.mean(predictions.var(axis=0))

    print(f"  k={k:2d}  Bias^2={bias_sq:.4f}  Variance={variance:.4f}  "
          f"Total={bias_sq + variance:.4f}")


# ═══════════════════════════════════════════════════════════════════════
# 3. CURSE OF DIMENSIONALITY
# ═══════════════════════════════════════════════════════════════════════
# In high dimensions, ALL points become far apart — "nearest" loses meaning.
# Intuition: In 1D, a line of length 1 has avg distance ~0.33 between
#            random points. In 10D, a unit hypercube's avg distance ~1.83.
#            The ratio of nearest-to-farthest distance → 1 as d increases.

print("\n-- Curse of Dimensionality --")
print("Avg distance between random points as dimension increases:")

np.random.seed(42)
for dim in [1, 2, 3, 5, 10, 20, 50, 100, 1000]:
    points = np.random.rand(1000, dim)
    # Sample 500 pairs and compute average Euclidean distance
    idx1 = np.random.choice(1000, 500)
    idx2 = np.random.choice(1000, 500)
    distances = np.sqrt(np.sum((points[idx1] - points[idx2]) ** 2, axis=1))
    avg_dist = distances.mean()
    # Ratio of nearest/farthest from a random point
    query = np.random.rand(dim)
    dists_from_q = np.sqrt(np.sum((points - query) ** 2, axis=1))
    ratio = dists_from_q.min() / dists_from_q.max()
    print(f"  dim={dim:4d}  avg_dist={avg_dist:.3f}  "
          f"nearest/farthest ratio={ratio:.3f}")
    if dim >= 10:
        print(f"  {'-' * (dim // 5 + 5)}> As dim grows, ratio -> 1. "
              f"'Nearest' is almost as far as 'farthest'.")

print("\n-- Key takeaway --")
print("  In high dimensions (>20), KNN breaks down because")
print("  distance becomes nearly uniform — there ARE no 'close' points.")
print("  Solutions: dimensionality reduction (PCA), feature selection,")
print("  or using more advanced distance metrics.")
