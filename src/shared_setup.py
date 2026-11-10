"""
Shared setup for PUSL3123 Assessment 1.

This is the same code as Sections 1-3 of every exercise notebook:
settings, data loading and the helper functions used by all experiments.
"""

import os

import json
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

# Library versions, so the results can be reproduced with the same setup
print("PyTorch:", torch.__version__, "| torchvision:", torchvision.__version__,
      "| NumPy:", np.__version__, "| pandas:", pd.__version__)


# Training settings used in all exercises
SEED = 42
BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 0.001
VAL_SIZE = 5000          # images taken from the training set for validation

CLASSES = ["plane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# Mean and standard deviation of each colour channel in the CIFAR-10 training set
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

# Where files are saved
DATA_DIR = "/content/data" if os.path.exists("/content") else "data"
RESULTS_DIR = "results"
FIGURES_DIR = "figures"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cpu":
    print("Warning: no GPU found. Training will be very slow. "
          "In Colab use Runtime -> Change runtime type -> T4 GPU.")


def set_seed(seed=SEED):
    """Fixes every random number generator so results can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()


# Basic preprocessing: convert to a tensor and normalise each colour channel
basic_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


def get_loaders(train_transform=basic_transform):
    """
    Returns four data loaders:
      train_loader       - 45,000 training images (with train_transform)
      val_loader         - 5,000 validation images
      test_loader        - 10,000 test images
      train_eval_loader  - the training images without augmentation,
                           used to measure the real training accuracy
    """
    try:
        train_data = torchvision.datasets.CIFAR10(DATA_DIR, train=True, download=True,
                                                  transform=train_transform)
        train_data_plain = torchvision.datasets.CIFAR10(DATA_DIR, train=True, download=True,
                                                        transform=basic_transform)
        test_data = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True,
                                                 transform=basic_transform)
    except Exception as error:
        raise RuntimeError("Could not download CIFAR-10. Check the internet connection "
                           "and run this cell again.") from error

    # Shuffle the 50,000 indices with a fixed seed, then split them
    indices = np.random.RandomState(SEED).permutation(len(train_data))
    val_indices = indices[:VAL_SIZE]
    train_indices = indices[VAL_SIZE:]

    # Fixed generator so the training batches come in the same order every run
    shuffle_generator = torch.Generator().manual_seed(SEED)

    # num_workers loads batches in the background and pin_memory speeds up copying to
    # the GPU. Evaluation uses bigger batches because no gradients are stored.
    speed = {"num_workers": 2, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(Subset(train_data, train_indices), batch_size=BATCH_SIZE,
                              shuffle=True, generator=shuffle_generator, **speed)
    val_loader = DataLoader(Subset(train_data_plain, val_indices), batch_size=256, **speed)
    test_loader = DataLoader(test_data, batch_size=256, **speed)
    train_eval_loader = DataLoader(Subset(train_data_plain, train_indices), batch_size=256,
                                   **speed)

    print(f"Training: {len(train_indices)}  Validation: {len(val_indices)}  Test: {len(test_data)}")
    return train_loader, val_loader, test_loader, train_eval_loader


train_loader, val_loader, test_loader, train_eval_loader = get_loaders()


train_set = set(train_loader.dataset.indices)
val_set = set(val_loader.dataset.indices)
print("Images in both training and validation:", len(train_set & val_set))

all_labels = np.array(val_loader.dataset.dataset.targets)
val_labels = all_labels[val_loader.dataset.indices]
class_counts = pd.Series(val_labels).value_counts().reindex(range(len(CLASSES)), fill_value=0)
class_counts.index = CLASSES
print("\nValidation images per class:")
print(class_counts.to_string())


# Show a few training images (we undo the normalisation so they display correctly)
images, labels = next(iter(train_loader))

fig, axes = plt.subplots(1, 8, figsize=(14, 2))
for i in range(8):
    image = images[i] * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
    axes[i].imshow(image.permute(1, 2, 0).clamp(0, 1))
    axes[i].set_title(CLASSES[labels[i]])
    axes[i].axis("off")
plt.suptitle("Sample CIFAR-10 training images")
plt.show()


def create_model(model_class, *args, **kwargs):
    """Builds a model after resetting the seed, so the starting weights are always the same."""
    set_seed()
    return model_class(*args, **kwargs).to(device)


def count_parameters(model):
    """Returns the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate(model, loader):
    """Returns (average loss, accuracy %) of the model on the given data."""
    loss_function = nn.CrossEntropyLoss()
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += loss_function(outputs, labels).item() * len(labels)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += len(labels)

    return total_loss / total, 100 * correct / total


def train_model(model, train_loader, val_loader, name):
    """
    Trains the model for EPOCHS epochs with Adam and cross-entropy loss.
    After each epoch it measures the model on the validation set.
    Returns a history dictionary with the loss and accuracy of every epoch.
    """
    # Same seed and same batch order for every experiment
    set_seed()
    train_loader.generator.manual_seed(SEED)

    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += len(labels)

        # Stop early if training breaks down, instead of wasting the remaining epochs
        if not np.isfinite(total_loss):
            print(f"Training stopped at epoch {epoch}: the loss is no longer a number.")
            break

        val_loss, val_acc = evaluate(model, val_loader)
        history["train_loss"].append(total_loss / total)
        history["train_acc"].append(100 * correct / total)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"{name} | epoch {epoch:2d}/{EPOCHS} | "
              f"train loss {total_loss / total:.3f}, acc {100 * correct / total:.1f}% | "
              f"val loss {val_loss:.3f}, acc {val_acc:.1f}%")

    history["train_time"] = time.time() - start_time
    print(f"Training took {history['train_time'] / 60:.1f} minutes")
    return history


def test_model(model):
    """
    Final check of a finished model. This is the only place we use the test set.
    Training accuracy is measured on images without augmentation.
    """
    train_loss, train_acc = evaluate(model, train_eval_loader)
    val_loss, val_acc = evaluate(model, val_loader)
    test_loss, test_acc = evaluate(model, test_loader)

    results = {
        "train_loss": train_loss, "train_acc": train_acc,
        "val_loss": val_loss, "val_acc": val_acc,
        "test_loss": test_loss, "test_acc": test_acc,
        "gap": train_acc - test_acc,
    }
    print(f"Training accuracy:   {train_acc:.2f}%")
    print(f"Validation accuracy: {val_acc:.2f}%")
    print(f"Test accuracy:       {test_acc:.2f}%")
    print(f"Train-test gap:      {train_acc - test_acc:.2f} percentage points")
    return results


def plot_history(history, title, filename=None):
    """Plots training vs validation loss and accuracy. Saves the figure if a filename is given."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

    ax_loss.plot(epochs, history["train_loss"], label="Training")
    ax_loss.plot(epochs, history["val_loss"], label="Validation")
    ax_loss.set(title=f"{title}: loss", xlabel="Epoch", ylabel="Cross-entropy loss")

    ax_acc.plot(epochs, history["train_acc"], label="Training")
    ax_acc.plot(epochs, history["val_acc"], label="Validation")
    ax_acc.set(title=f"{title}: accuracy", xlabel="Epoch", ylabel="Accuracy (%)")

    for ax in (ax_loss, ax_acc):
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()

    if filename:
        fig.savefig(os.path.join(FIGURES_DIR, filename), dpi=200, bbox_inches="tight")
    plt.show()


def save_results(run_name, exercise, model, history, results, description=""):
    """
    Saves one experiment so the numbers in the report can be traced back to the code:
      results/<run_name>.json - settings, final results and the history of every epoch
      results/summary.csv     - one row per experiment (re-running replaces the old row)
    """
    record = {
        "run": run_name,
        "exercise": exercise,
        "description": description,
        "parameters": count_parameters(model),
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "train_time_s": round(history["train_time"], 1),
        **{name: round(value, 4) for name, value in results.items()},
    }

    summary_path = f"{RESULTS_DIR}/summary.csv"
    try:
        with open(f"{RESULTS_DIR}/{run_name}.json", "w") as f:
            json.dump({**record, "history": history}, f, indent=2)

        summary = pd.read_csv(summary_path) if os.path.exists(summary_path) else pd.DataFrame()
        if not summary.empty:
            summary = summary[summary["run"] != run_name]
        summary = pd.concat([summary, pd.DataFrame([record])], ignore_index=True)
        summary.to_csv(summary_path, index=False)
    except OSError as error:
        # A failed save should not lose the trained model, so we report it and carry on
        print(f"Could not save the results for {run_name}: {error}")
        return

    print(f"Saved {RESULTS_DIR}/{run_name}.json and updated {summary_path}")
