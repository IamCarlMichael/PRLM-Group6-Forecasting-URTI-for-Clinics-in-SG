"""
Gradient Boosting Machine (GBM) for regression — implemented from scratch.

No sklearn / LightGBM / XGBoost. Only NumPy.

Components:
  1) DecisionTreeRegressor  — greedy CART-style tree minimizing squared error
  2) GradientBoostingRegressor — additive ensemble of trees on residuals

Loss: squared error  L = 0.5 * (y - F)^2
Pseudo-residual for iteration m:  r_i = y_i - F_{m-1}(x_i)
Update:  F_m(x) = F_{m-1}(x) + learning_rate * tree_m(x)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class TreeNode:
    is_leaf: bool
    value: float = 0.0
    feature_index: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None
    n_samples: int = 0
    impurity: float = 0.0


class DecisionTreeRegressor:
    """Simple binary regression tree (max_depth, min_samples_leaf, min_samples_split)."""

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_split: int = 20,
        min_samples_leaf: int = 10,
        n_features_consider: Optional[int] = None,
        random_state: Optional[int] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.n_features_consider = n_features_consider
        self.random_state = random_state
        self.root: Optional[TreeNode] = None
        self.feature_importances_: Optional[np.ndarray] = None
        self._rng = np.random.default_rng(random_state)

    def __getstate__(self):
        state = self.__dict__.copy()
        # Avoid pickling NumPy BitGenerator (breaks across host/Docker NumPy builds).
        state.pop("_rng", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._rng = np.random.default_rng(getattr(self, "random_state", None))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n_features = X.shape[1]
        self.feature_importances_ = np.zeros(n_features, dtype=float)
        self.root = self._build(X, y, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(row, self.root) for row in X], dtype=float)

    def _predict_one(self, x: np.ndarray, node: Optional[TreeNode]) -> float:
        if node is None or node.is_leaf:
            return 0.0 if node is None else node.value
        if x[node.feature_index] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        n = len(y)
        value = float(np.mean(y)) if n else 0.0
        impurity = float(np.var(y)) if n > 1 else 0.0
        node = TreeNode(is_leaf=True, value=value, n_samples=n, impurity=impurity)

        if (
            depth >= self.max_depth
            or n < self.min_samples_split
            or impurity <= 1e-12
        ):
            return node

        split = self._best_split(X, y)
        if split is None:
            return node

        feat, thr, gain, left_idx, right_idx = split
        self.feature_importances_[feat] += gain * n

        node.is_leaf = False
        node.feature_index = feat
        node.threshold = thr
        node.left = self._build(X[left_idx], y[left_idx], depth + 1)
        node.right = self._build(X[right_idx], y[right_idx], depth + 1)
        return node

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        n, n_features = X.shape
        parent_var = float(np.var(y))
        best = None  # (feat, thr, gain, left_idx, right_idx)
        best_gain = 0.0

        feature_indices = np.arange(n_features)
        if self.n_features_consider is not None and self.n_features_consider < n_features:
            feature_indices = self._rng.choice(
                n_features, size=self.n_features_consider, replace=False
            )

        for feat in feature_indices:
            col = X[:, feat]
            # Skip mostly-missing / constant columns
            if np.all(np.isnan(col)):
                continue
            # Replace NaN with column median for splitting
            if np.isnan(col).any():
                med = np.nanmedian(col)
                col = np.where(np.isnan(col), med, col)

            order = np.argsort(col)
            col_sorted = col[order]
            y_sorted = y[order]

            # Unique thresholds between distinct values
            diffs = np.diff(col_sorted)
            cut_positions = np.where(diffs > 1e-12)[0]
            if cut_positions.size == 0:
                continue

            # Prefix sums for fast MSE of left/right partitions
            prefix_sum = np.cumsum(y_sorted)
            prefix_sq = np.cumsum(y_sorted ** 2)

            for pos in cut_positions:
                n_left = pos + 1
                n_right = n - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue

                sum_l = prefix_sum[pos]
                sum_r = prefix_sum[-1] - sum_l
                sq_l = prefix_sq[pos]
                sq_r = prefix_sq[-1] - sq_l

                var_l = sq_l / n_left - (sum_l / n_left) ** 2
                var_r = sq_r / n_right - (sum_r / n_right) ** 2
                # Weighted variance reduction (gain)
                gain = parent_var - (n_left / n) * var_l - (n_right / n) * var_r
                if gain > best_gain:
                    thr = 0.5 * (col_sorted[pos] + col_sorted[pos + 1])
                    left_idx = order[:n_left]
                    right_idx = order[n_left:]
                    best_gain = gain
                    best = (int(feat), float(thr), float(gain), left_idx, right_idx)

        return best


class GradientBoostingRegressor:
    """
    From-scratch GBM regressor.

    F_0(x) = mean(y)
    For m = 1..n_estimators:
        residuals r = y - F
        fit tree_m on r
        F <- F + learning_rate * tree_m(X)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 20,
        min_samples_leaf: int = 10,
        subsample: float = 1.0,
        early_stopping_rounds: Optional[int] = None,
        random_state: Optional[int] = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self.trees_: list[DecisionTreeRegressor] = []
        self.init_prediction_: float = 0.0
        self.feature_importances_: Optional[np.ndarray] = None
        self.train_loss_: list[float] = []
        self.val_loss_: list[float] = []
        self.best_iteration_: int = 0
        self._rng = np.random.default_rng(random_state)

    def __getstate__(self):
        state = self.__dict__.copy()
        # Avoid pickling NumPy BitGenerator (breaks across host/Docker NumPy builds).
        state.pop("_rng", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._rng = np.random.default_rng(getattr(self, "random_state", None))

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "GradientBoostingRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, n_features = X.shape

        use_val = X_val is not None and y_val is not None
        if use_val:
            X_val = np.asarray(X_val, dtype=float)
            y_val = np.asarray(y_val, dtype=float).ravel()

        self.init_prediction_ = float(np.mean(y))
        F = np.full(n, self.init_prediction_, dtype=float)
        F_val = (
            np.full(len(y_val), self.init_prediction_, dtype=float) if use_val else None
        )
        self.trees_ = []
        self.train_loss_ = []
        self.val_loss_ = []
        importance = np.zeros(n_features, dtype=float)

        best_val = np.inf
        best_iter = 0
        rounds_since_improve = 0
        best_trees: list[DecisionTreeRegressor] = []
        best_importance = importance.copy()

        for i in range(self.n_estimators):
            residual = y - F

            if self.subsample < 1.0:
                m = max(1, int(self.subsample * n))
                idx = self._rng.choice(n, size=m, replace=False)
                X_fit, r_fit = X[idx], residual[idx]
            else:
                X_fit, r_fit = X, residual

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=None,
            )
            tree.fit(X_fit, r_fit)
            update = tree.predict(X)
            F = F + self.learning_rate * update

            self.trees_.append(tree)
            if tree.feature_importances_ is not None:
                importance += tree.feature_importances_
            self.train_loss_.append(float(np.mean((y - F) ** 2)))

            if use_val:
                F_val = F_val + self.learning_rate * tree.predict(X_val)
                val_mse = float(np.mean((y_val - F_val) ** 2))
                self.val_loss_.append(val_mse)

                if val_mse + 1e-12 < best_val:
                    best_val = val_mse
                    best_iter = i + 1
                    rounds_since_improve = 0
                    best_trees = list(self.trees_)
                    best_importance = importance.copy()
                else:
                    rounds_since_improve += 1

                if (
                    self.early_stopping_rounds is not None
                    and rounds_since_improve >= self.early_stopping_rounds
                ):
                    break

        if use_val and best_trees:
            self.trees_ = best_trees
            importance = best_importance
            self.best_iteration_ = best_iter
        else:
            self.best_iteration_ = len(self.trees_)

        total = importance.sum()
        self.feature_importances_ = importance / total if total > 0 else importance
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        F = np.full(X.shape[0], self.init_prediction_, dtype=float)
        for tree in self.trees_:
            F = F + self.learning_rate * tree.predict(X)
        return F


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    denom = np.clip(np.abs(y_true), 1e-6, None)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
