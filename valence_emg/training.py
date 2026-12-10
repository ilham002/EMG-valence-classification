"""Training and evaluation utilities."""

import random
from itertools import islice

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix
)

from .model import ValenceCNN


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def initialize_training(
    model_config,
    training_config,
    device
):

    set_seed(training_config["seed"])

    model = ValenceCNN(
        **model_config
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"]
    )

    return model, criterion, optimizer

def calculate_classification_metrics(
    y_true,
    y_prob
):

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    y_pred = y_prob.argmax(axis=1)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    auc = (
        roc_auc_score(
            y_true,
            y_prob[:, 1]
        )
        if len(np.unique(y_true)) == 2
        else np.nan
    )

    metrics = {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),
        "balanced_accuracy": (
            balanced_accuracy_score(
                y_true, y_pred
            )
            if len(np.unique(y_true)) == 2
            else np.nan
        ),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=[0, 1],
            average="macro",
            zero_division=0
        ),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "specificity": specificity,
        "roc_auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

    return metrics

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    max_batches=None
):

    model.train()

    running_loss = 0.0
    n_samples = 0

    all_labels = []
    all_probabilities = []

    batches = (
        loader
        if max_batches is None
        else islice(loader, max_batches)
    )

    for features, labels in batches:

        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(features)

        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                "Non-finite training loss detected."
            )

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        n_samples += batch_size

        probabilities = torch.softmax(
            logits.detach(),
            dim=1
        )

        all_labels.append(
            labels.detach().cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    assert n_samples > 0

    y_true = np.concatenate(all_labels)

    y_prob = np.concatenate(
        all_probabilities,
        axis=0
    )

    metrics = calculate_classification_metrics(
        y_true,
        y_prob
    )

    metrics["loss"] = running_loss / n_samples
    metrics["n_samples"] = n_samples

    return metrics

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
    max_batches=None
):

    model.eval()

    running_loss = 0.0
    n_samples = 0

    all_labels = []
    all_probabilities = []

    batches = (
        loader
        if max_batches is None
        else islice(loader, max_batches)
    )

    for features, labels in batches:

        features = features.to(device)
        labels = labels.to(device)

        logits = model(features)

        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                "Non-finite evaluation loss detected."
            )

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        n_samples += batch_size

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        all_labels.append(
            labels.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    assert n_samples > 0

    y_true = np.concatenate(all_labels)

    y_prob = np.concatenate(
        all_probabilities,
        axis=0
    )

    metrics = calculate_classification_metrics(
        y_true,
        y_prob
    )

    metrics["loss"] = running_loss / n_samples
    metrics["n_samples"] = n_samples

    return metrics, y_true, y_prob

