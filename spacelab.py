"""The regression tools for the exoplanet project, written from scratch with NumPy.

Everything here was built in Part 1 of my ML journey:
  - fit_least_squares  -> lessons 1.1-1.2 (the normal equation)
  - poly_columns       -> lesson 1.4 (curves)
  - ridge_fit          -> lesson 1.5 (penalty on big weights, b not penalized)
  - kfold_indices, cv_r2 -> lesson 1.3 (honest evaluation)
Weights are stored as one array: [b, w1, ..., wp].
"""
import numpy as np
import pandas as pd


def is_calculated(source_links: pd.Series) -> pd.Series:
    """True where NASA's archive says the value was CALCULATED (from a formula), not measured.

    The archive stores the source of every value as an HTML link; calculated ones
    contain 'CALCULATED_VALUE'. Calculated values are a leakage trap (lesson 1.3):
    a model that "predicts" them is only reading back NASA's formula.
    """
    return source_links.astype(str).str.contains("CALCULATED_VALUE", regex=False)


def fit_least_squares(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Best weights for y_hat = b + x . w (the normal equation, solved with lstsq for stability)."""
    xb = np.column_stack([np.ones(len(x)), x])
    weights, *_ = np.linalg.lstsq(xb, y, rcond=None)
    return weights


def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Ridge: solve (X^T X + lam * I') w = X^T y, where I' has a 0 for b (b is not penalized)."""
    xb = np.column_stack([np.ones(len(x)), x])
    penalty = lam * np.eye(xb.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(xb.T @ xb + penalty, xb.T @ y)


def predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """y_hat = b + x . w"""
    return weights[0] + x @ weights[1:]


def poly_columns(x: np.ndarray, degree: int) -> np.ndarray:
    """[x, x^2, ..., x^degree] for one column x (b is added by the fit)."""
    return np.column_stack([x ** k for k in range(1, degree + 1)])


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """1 = perfect, 0 = no better than always guessing the average."""
    return float(1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))


def kfold_indices(n_rows: int, k: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """k pairs of (train_rows, test_rows); every row is tested exactly once."""
    pieces = np.array_split(np.random.default_rng(seed).permutation(n_rows), k)
    return [(np.concatenate([pieces[j] for j in range(k) if j != i]), pieces[i]) for i in range(k)]


def cv_r2(x: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0, lam: float = 0.0) -> list[float]:
    """K-fold cross-validation: one R^2 per round. lam > 0 uses Ridge with scaling learned per round."""
    scores = []
    for train, test in kfold_indices(len(y), k, seed):
        mean, std = x[train].mean(axis=0), x[train].std(axis=0)
        std[std == 0] = 1.0
        xs_tr, xs_te = (x[train] - mean) / std, (x[test] - mean) / std
        w = ridge_fit(xs_tr, y[train], lam) if lam > 0 else fit_least_squares(xs_tr, y[train])
        scores.append(r2_score(y[test], predict(xs_te, w)))
    return scores
