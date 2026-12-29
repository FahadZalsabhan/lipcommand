"""Train a small classifier on lip vectors; save it as plain numbers.

scikit-learn trains the model. Prediction needs only NumPy: the saved file
holds the scaler and the logistic-regression weights, not a pickle, so loading
it can never run code.
"""

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lipcmd.errors import NotEnoughSamples


@dataclass(frozen=True)
class Prediction:
    label: str | None  # None means "unknown"
    confidence: float
    scores: dict[str, float]


@dataclass
class CommandModel:
    version: int
    labels: list[str]
    mean: np.ndarray  # scaler: one mean and one scale per feature
    scale: np.ndarray
    coef: np.ndarray  # shape (labels, features)
    intercept: np.ndarray  # shape (labels,)
    info: dict = field(default_factory=dict)  # accuracy, samples, trained_at

    def predict(self, vector: np.ndarray, min_confidence: float) -> Prediction:
        z = (vector - self.mean) / self.scale
        logits = self.coef @ z + self.intercept
        shifted = logits - logits.max()
        exp = np.exp(shifted)
        probs = exp / exp.sum()
        best = int(np.argmax(probs))
        confidence = float(probs[best])
        label = self.labels[best] if confidence >= min_confidence else None
        scores = {
            name: round(float(p), 4) for name, p in zip(self.labels, probs)
        }
        return Prediction(label, confidence, scores)

    def save(self, path: Path) -> None:
        """Temporary file, then rename: a reader never sees half a model."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                mean=self.mean,
                scale=self.scale,
                coef=self.coef,
                intercept=self.intercept,
                labels=np.array(self.labels),
                meta=np.array(json.dumps({"version": self.version, **self.info})),
            )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "CommandModel":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            version = meta.pop("version")
            return cls(
                version,
                data["labels"].tolist(),
                data["mean"],
                data["scale"],
                data["coef"],
                data["intercept"],
                meta,
            )


def check_counts(counts: dict[str, int], min_samples: int) -> None:
    """At least two commands, each with at least min_samples recordings."""
    short = {name: n for name, n in counts.items() if n < min_samples}
    if len(counts) < 2 or short:
        raise NotEnoughSamples(
            f"Training needs at least 2 commands with {min_samples} samples each. "
            f"Too few: {short or 'only ' + str(len(counts)) + ' command(s)'}."
        )


def train_model(
    vectors: dict[str, list[np.ndarray]],
    version: int,
    min_samples: int,
    folds: int,
) -> CommandModel:
    """Cross-validate for an honest accuracy, then fit on all samples."""
    counts = {name: len(items) for name, items in vectors.items()}
    check_counts(counts, min_samples)
    labels = sorted(vectors)
    x = np.array([v for name in labels for v in vectors[name]])
    y = [name for name in labels for _ in vectors[name]]

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    k = min(folds, min(counts.values()))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    guesses = cross_val_predict(pipe, x, y, cv=cv)

    index = {name: i for i, name in enumerate(labels)}
    confusion = [[0] * len(labels) for _ in labels]
    correct = 0
    for true, guess in zip(y, guesses):
        pred = str(guess)
        confusion[index[true]][index[pred]] += 1
        if pred == true:
            correct += 1

    pipe.fit(x, y)
    scaler, clf = pipe[0], pipe[1]
    if len(labels) == 2:
        # Binary logistic regression stores one row; split into two so softmax matches.
        coef = np.vstack([-clf.coef_ / 2, clf.coef_ / 2])
        intercept = np.concatenate([-clf.intercept_ / 2, clf.intercept_ / 2])
    else:
        coef = clf.coef_.copy()
        intercept = clf.intercept_.copy()

    info = {
        "accuracy": round(correct / len(y), 3),
        "samples": len(y),
        "folds": k,
        "confusion": confusion,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return CommandModel(
        version=version,
        labels=labels,
        mean=scaler.mean_.copy(),
        scale=scaler.scale_.copy(),
        coef=coef,
        intercept=intercept,
        info=info,
    )
