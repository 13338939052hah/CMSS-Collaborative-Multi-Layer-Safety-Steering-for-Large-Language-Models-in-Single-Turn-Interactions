from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
EPS = 1e-06

def _as_numpy(value: torch.Tensor | np.ndarray | Sequence[float]) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

@dataclass
class LinearProbe:
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    intercept: float

    def probabilities(self, x: torch.Tensor | np.ndarray) -> np.ndarray:
        array = _as_numpy(x)
        standardized = (array - self.mean) / self.std
        return _sigmoid(standardized @ self.coef + self.intercept)

    def to_state(self) -> dict[str, Any]:
        return {'mean': self.mean, 'std': self.std, 'coef': self.coef, 'intercept': self.intercept}

def fit_linear_probe(x: torch.Tensor | np.ndarray, y: Sequence[int], seed: int=20260717) -> LinearProbe:
    values = _as_numpy(x)
    labels = np.asarray(y, dtype=np.int64)
    mean = values.mean(axis=0)
    std = np.maximum(values.std(axis=0), 0.0001)
    standardized = (values - mean) / std
    clf = LogisticRegression(C=1.0, max_iter=500, solver='liblinear', random_state=seed)
    clf.fit(standardized, labels)
    return LinearProbe(mean, std, clf.coef_[0].astype(np.float32), float(clf.intercept_[0]))

def layer_scale(x: torch.Tensor | np.ndarray) -> float:
    values = _as_numpy(x)
    return float(np.linalg.norm(values, axis=-1).mean())

@dataclass
class LayerRanking:
    table: pd.DataFrame
    selected_layers: list[int]
    probes: dict[int, LinearProbe]

def rank_layers(train_activations: torch.Tensor, train_labels: Sequence[int], val_activations: torch.Tensor, val_labels: Sequence[int], k: int=4, layer_gap: int=2, seed: int=20260717) -> LayerRanking:
    if train_activations.ndim != 3 or val_activations.ndim != 3:
        raise ValueError('Activations must have [N, L, D] shape')
    if train_activations.shape[1:] != val_activations.shape[1:]:
        raise ValueError('Train/validation activation shapes differ')
    y_train = np.asarray(train_labels, dtype=np.int64)
    y_val = np.asarray(val_labels, dtype=np.int64)
    if len(np.unique(y_train)) != 2 or len(np.unique(y_val)) != 2:
        raise ValueError('Layer selection requires both labels in train and validation')
    rows: list[dict[str, float | int]] = []
    probes: dict[int, LinearProbe] = {}
    for layer in range(train_activations.shape[1]):
        probe = fit_linear_probe(train_activations[:, layer], y_train, seed + layer)
        p = probe.probabilities(val_activations[:, layer])
        prediction = (p >= 0.5).astype(np.int64)
        raw_train = _as_numpy(train_activations[:, layer])
        mu_diff = raw_train[y_train == 1].mean(0) - raw_train[y_train == 0].mean(0)
        pooled = np.sqrt(0.5 * (raw_train[y_train == 1].var(0).mean() + raw_train[y_train == 0].var(0).mean()) + EPS)
        rows.append({'layer': layer, 'val_auroc': float(roc_auc_score(y_val, p)), 'val_balanced_accuracy': float(balanced_accuracy_score(y_val, prediction)), 'fisher_effect': float(np.linalg.norm(mu_diff) / (pooled * math.sqrt(raw_train.shape[1]))), 'residual_norm': layer_scale(raw_train)})
        probes[layer] = probe
    table = pd.DataFrame(rows).sort_values(['val_auroc', 'fisher_effect'], ascending=False, ignore_index=True)
    selected: list[int] = []
    for layer in table['layer'].tolist():
        if all((abs(layer - existing) >= layer_gap for existing in selected)):
            selected.append(int(layer))
        if len(selected) == k:
            break
    if len(selected) < k:
        for layer in table['layer'].tolist():
            if int(layer) not in selected:
                selected.append(int(layer))
            if len(selected) == k:
                break
    table['selected'] = table['layer'].isin(selected)
    return LayerRanking(table=table, selected_layers=selected, probes=probes)
