# ==========================================================================
# PUSL3123 - Assessment 1 | SHARED SETUP
# Paste this as the first cell of EVERY exercise notebook so that all
# experiments use identical data splits, seeds and training procedures.
# ==========================================================================

import csv
import json
import os
import random
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

# --------------------------------------------------------------------------
# 1. Reproducibility
# --------------------------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds so results can be reproduced exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# --------------------------------------------------------------------------
# 2. Experiment settings (kept IDENTICAL across all exercises)
# --------------------------------------------------------------------------
CLASSES = ("plane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
BATCH_SIZE = 128
VAL_SIZE = 5000          # 45,000 train / 5,000 validation from the 50k training set
EPOCHS = 20
LR = 1e-3                # Adam learning rate

# Standard CIFAR-10 per-channel mean/std (computed on the training set only,
# so no information leaks from the test set).
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

# Evaluation transform: tensor conversion + normalisation only (no augmentation)
eval_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

# Output folders (results = metrics files, figures = report charts)
RESULTS_DIR = "results"
FIGURES_DIR = "figures"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# 3. Data loading
# --------------------------------------------------------------------------
def get_loaders(train_tf=eval_tf, batch_size=BATCH_SIZE):
    """
    Returns train, validation, test and 'clean train' loaders.

    - The 50k training partition is split ONCE into 45k train / 5k validation
      using a fixed seed, so every experiment sees exactly the same images.
    - train_tf is applied ONLY to the training subset (used for augmentation
      in Exercise 3). Validation/test always use eval_tf.
    - The 10k test partition is never used for training or model selection.
    - train_eval_loader = training images WITHOUT augmentation, used to measure
      true training accuracy (needed for the train-test gap in Exercise 3).
    """
    train_aug = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=train_tf)
    train_plain = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=eval_tf)
    test_set = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=eval_tf)

    idx = np.random.RandomState(SEED).permutation(len(train_plain))
    val_idx, train_idx = idx[:VAL_SIZE], idx[VAL_SIZE:]

    g = torch.Generator().manual_seed(SEED)
    common = dict(num_workers=2, pin_memory=torch.cuda.is_available())

    train_loader = DataLoader(Subset(train_aug, train_idx), batch_size=batch_size,
                              shuffle=True, generator=g, **common)
    train_eval_loader = DataLoader(Subset(train_plain, train_idx), batch_size=256,
                                   shuffle=False, **common)
    val_loader = DataLoader(Subset(train_plain, val_idx), batch_size=256,
                            shuffle=False, **common)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, **common)

    print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_set)}")
    return train_loader, val_loader, test_loader, train_eval_loader


# --------------------------------------------------------------------------
# 4. Model building, training and evaluation
# --------------------------------------------------------------------------
def build_model(model_cls, *args, **kwargs):
    """
    Seed first, THEN construct the model, so every experiment starts from
    identical initial weights. Always create models through this function.
    """
    set_seed()
    return model_cls(*args, **kwargs).to(DEVICE)


def count_params(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model, loader, criterion=nn.CrossEntropyLoss()):
    """Returns (average loss, accuracy %) of the model on a loader, in eval mode."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        total_loss += criterion(out, y).item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, 100.0 * correct / total


def train_model(model, train_loader, val_loader, epochs=EPOCHS, lr=LR, name="model"):
    """
    Trains with Adam + cross-entropy and records loss/accuracy each epoch.
    The seed and the shuffle order are reset first, so two experiments differ
    ONLY in the thing being tested. Returns a history dict for plots/tables.
    """
    set_seed()
    if getattr(train_loader, "generator", None) is not None:
        train_loader.generator.manual_seed(SEED)   # identical batch order every run

    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)

        val_loss, val_acc = evaluate(model, val_loader, criterion)
        hist["train_loss"].append(run_loss / total)
        hist["train_acc"].append(100.0 * correct / total)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        print(f"[{name}] Epoch {epoch:02d}/{epochs} | "
              f"train loss {hist['train_loss'][-1]:.4f} acc {hist['train_acc'][-1]:.2f}% | "
              f"val loss {val_loss:.4f} acc {val_acc:.2f}%")

    hist["train_time_s"] = time.time() - start
    print(f"[{name}] Training time: {hist['train_time_s']:.1f}s")
    return hist


def final_evaluation(model, train_eval_loader, val_loader, test_loader):
    """
    Evaluates the FINISHED model once on clean training data, validation data
    and the test set. This is the only place the test set is used - never
    during training, tuning or choosing between models.
    """
    tr_loss, tr_acc = evaluate(model, train_eval_loader)
    va_loss, va_acc = evaluate(model, val_loader)
    te_loss, te_acc = evaluate(model, test_loader)
    final = {"train_loss": tr_loss, "train_acc": tr_acc,
             "val_loss": va_loss, "val_acc": va_acc,
             "test_loss": te_loss, "test_acc": te_acc,
             "gap_train_test": tr_acc - te_acc}
    print(f"Train acc {tr_acc:.2f}% | Val acc {va_acc:.2f}% | "
          f"Test acc {te_acc:.2f}% | Train-test gap {tr_acc - te_acc:.2f} pts")
    return final


# --------------------------------------------------------------------------
# 5. Plotting
# --------------------------------------------------------------------------
def plot_curves(hist, title, save_as=None):
    """Training vs validation loss and accuracy, side by side."""
    ep = range(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ep, hist["train_loss"], label="Training loss")
    ax[0].plot(ep, hist["val_loss"], label="Validation loss")
    ax[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title=f"{title}: Loss")
    ax[1].plot(ep, hist["train_acc"], label="Training accuracy")
    ax[1].plot(ep, hist["val_acc"], label="Validation accuracy")
    ax[1].set(xlabel="Epoch", ylabel="Accuracy (%)", title=f"{title}: Accuracy")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    plt.tight_layout()
    if save_as:
        fig.savefig(os.path.join(FIGURES_DIR, save_as), dpi=200, bbox_inches="tight")
    plt.show()
    return fig


# --------------------------------------------------------------------------
# 6. Results logging - every run is saved so the report numbers can be
#    traced back to the code (code-report consistency)
# --------------------------------------------------------------------------
SUMMARY_FIELDS = ["timestamp", "exercise", "run", "params", "epochs", "lr",
                  "batch_size", "seed", "train_time_s", "train_acc", "val_acc",
                  "test_acc", "gap_train_test", "train_loss", "val_loss", "notes"]


def save_run(run, exercise, model, hist, final, notes=""):
    """
    Saves one experiment:
      - results/<run>.json   full per-epoch history + final metrics + settings
      - results/summary.csv  one row per run (re-running a run replaces its row)
    """
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "exercise": exercise, "run": run, "params": count_params(model),
        "epochs": len(hist["train_loss"]), "lr": LR, "batch_size": BATCH_SIZE,
        "seed": SEED, "train_time_s": round(hist["train_time_s"], 1),
        "notes": notes, "final": final, "history": hist,
    }
    with open(os.path.join(RESULTS_DIR, f"{run}.json"), "w") as f:
        json.dump(record, f, indent=2)

    row = {k: record.get(k, "") for k in SUMMARY_FIELDS}
    row.update({k: round(final[k], 4) for k in
                ("train_acc", "val_acc", "test_acc", "gap_train_test", "train_loss", "val_loss")})

    path = os.path.join(RESULTS_DIR, "summary.csv")
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["run"] != run]
    rows.append(row)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved results/{run}.json and updated results/summary.csv")


# --------------------------------------------------------------------------
# 7. Sanity check - load data and show sample images
# --------------------------------------------------------------------------
train_loader, val_loader, test_loader, train_eval_loader = get_loaders()

x, y = next(iter(train_loader))
imgs = x[:8] * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)  # un-normalise
fig, axes = plt.subplots(1, 8, figsize=(14, 2))
for a, img, lbl in zip(axes, imgs, y[:8]):
    a.imshow(img.permute(1, 2, 0).clamp(0, 1))
    a.set_title(CLASSES[lbl])
    a.axis("off")
plt.suptitle("Sample CIFAR-10 training images")
plt.show()
