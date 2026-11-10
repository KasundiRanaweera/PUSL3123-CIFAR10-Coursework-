# ==========================================================================
# PUSL3123 - Assessment 1 | SHARED SETUP
# Paste this as the first cell(s) of EVERY exercise notebook so that all
# experiments use identical data splits, seeds and training procedures.
# ==========================================================================

import random
import time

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
# 4. Helper functions
# --------------------------------------------------------------------------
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
    Returns a history dict used for plots and tables.
    """
    set_seed()  # same initial conditions for every experiment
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


def plot_curves(hist, title):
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
    plt.show()
    return fig


# --------------------------------------------------------------------------
# 5. Sanity check - load data and show sample images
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
