"""
Shared setup for PUSL3123 Assessment 1.

This is the same code as Sections 1-7 of every exercise notebook:
settings, data loading, the training/validation split, DataLoaders
and the helper functions used by all experiments. The only part left out
is the Google Drive connection at the start of Section 1, which works only
in Colab and decides where outputs are saved.
"""

import os

# Make GPU matrix multiplications deterministic, so every run gives identical results.
# This must be set before PyTorch first uses the GPU.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import json
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
from IPython.display import display
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

SEED = 42


def set_seed(seed=SEED):
    """Fixes every random number generator so results can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Use deterministic algorithms where PyTorch has them; warn instead of failing otherwise
    torch.use_deterministic_algorithms(True, warn_only=True)


set_seed()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch version:", torch.__version__, "| torchvision:", torchvision.__version__)
print("Device:", device)
if device.type == "cpu":
    print("Warning: no GPU found, so training will be slow. "
          "In Colab use Runtime -> Change runtime type -> T4 GPU.")


BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
VAL_SIZE = 5000

# Short class labels for plots. Official CIFAR-10 names: airplane, automobile,
# bird, cat, deer, dog, frog, horse, ship, truck
CLASSES = ["plane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# Mean and standard deviation of each colour channel in the CIFAR-10 training images
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

DATA_DIR = "/content/data" if os.path.exists("/content") else "data"
RESULTS_DIR = "results"
FIGURES_DIR = "figures"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def make_transform(use_augmentation=False):
    """Returns the transformation applied when an image is loaded."""
    normalise = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    if use_augmentation:
        return transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            transforms.RandomHorizontalFlip(),
            *normalise,
        ])
    return transforms.Compose(normalise)


try:
    full_train_dataset = datasets.CIFAR10(root=DATA_DIR, train=True, download=True,
                                          transform=make_transform(False))
    test_dataset = datasets.CIFAR10(root=DATA_DIR, train=False, download=True,
                                    transform=make_transform(False))
except Exception as error:
    raise RuntimeError("Could not download CIFAR-10. Check the internet connection "
                       "and run this cell again.") from error

image, label = full_train_dataset[0]
print("Original training images:", len(full_train_dataset))
print("Test images:", len(test_dataset))
print("One image shape:", image.shape)
print("Label:", label, f"({CLASSES[label]})")

# Undo the normalisation to check the original pixel range (as in Labs 04/05)
raw_image = image * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
print("Image dtype:", image.dtype)
print(f"Pixel range before normalisation: {raw_image.min().item():.3f} to {raw_image.max().item():.3f}")
print(f"Pixel range after normalisation:  {image.min().item():.3f} to {image.max().item():.3f}")


train_targets = torch.tensor(full_train_dataset.targets)
test_targets = torch.tensor(test_dataset.targets)
original_train_counts = torch.bincount(train_targets, minlength=10)
test_counts = torch.bincount(test_targets, minlength=10)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, counts, title, colour in zip(
    axes,
    [original_train_counts, test_counts],
    ["Original training partition (50,000)", "Test partition (10,000)"],
    ["steelblue", "darkorange"]
):
    ax.bar(CLASSES, counts.tolist(), color=colour)
    ax.set_title(title)
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of images")
    ax.set_ylim(0, max(counts.tolist()) * 1.15)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.show()


def show_image(ax, image):
    """Displays a normalised image tensor by undoing the normalisation."""
    image = image * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
    ax.imshow(image.permute(1, 2, 0).clamp(0, 1))
    ax.set_xticks([])
    ax.set_yticks([])


examples_per_class = 5
fig, axes = plt.subplots(10, examples_per_class, figsize=(7, 14))

for class_index, class_name in enumerate(CLASSES):
    indices = torch.where(train_targets == class_index)[0][:examples_per_class]
    for column, index in enumerate(indices):
        image, label = full_train_dataset[index.item()]
        show_image(axes[class_index, column], image)
        if column == 0:
            axes[class_index, column].set_ylabel(class_name, rotation=0, labelpad=30, va="center")

fig.suptitle("CIFAR-10: five examples of each class", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.show()


def make_datasets(use_augmentation=False):
    """
    Splits the training partition into training and validation sets.
    Returns the training set (optionally augmented), the validation set and
    a clean copy of the training set used to measure true training accuracy.
    """
    train_split, val_split = random_split(
        full_train_dataset,
        [len(full_train_dataset) - VAL_SIZE, VAL_SIZE],
        generator=torch.Generator().manual_seed(SEED)
    )
    training_view = datasets.CIFAR10(root=DATA_DIR, train=True, download=False,
                                     transform=make_transform(use_augmentation))
    train_dataset = Subset(training_view, train_split.indices)
    train_eval_dataset = Subset(full_train_dataset, train_split.indices)
    return train_dataset, val_split, train_eval_dataset


train_dataset, val_dataset, train_eval_dataset = make_datasets(use_augmentation=False)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_dataset))
print("Images in both training and validation:",
      len(set(train_dataset.indices) & set(val_dataset.indices)))

split_counts = pd.DataFrame({
    "Class": CLASSES,
    "Training": torch.bincount(train_targets[train_dataset.indices], minlength=10).tolist(),
    "Validation": torch.bincount(train_targets[val_dataset.indices], minlength=10).tolist(),
    "Test": test_counts.tolist(),
}).set_index("Class")
display(split_counts)


def make_loaders(train_dataset, val_dataset, train_eval_dataset):
    """Creates the training, validation, test and clean-training DataLoaders."""
    speed = {"num_workers": 2, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(SEED), **speed)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, **speed)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, **speed)
    train_eval_loader = DataLoader(train_eval_dataset, batch_size=256, shuffle=False, **speed)
    return train_loader, val_loader, test_loader, train_eval_loader


train_loader, val_loader, test_loader, train_eval_loader = make_loaders(
    train_dataset, val_dataset, train_eval_dataset)

images, labels = next(iter(train_loader))
print("Batch of images:", images.shape)
print("Batch of labels:", labels.shape)
print("First ten labels:", [CLASSES[i] for i in labels[:10]])


loss_fn = nn.CrossEntropyLoss()


def create_model(model_class, *args, **kwargs):
    """Builds a model after resetting the seed, so the starting weights are always the same."""
    set_seed()
    return model_class(*args, **kwargs).to(device)


def count_parameters(model):
    """Returns the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate(model, loader):
    """Returns the mean loss per image and the accuracy (%) without updating the model."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_images = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)
            predictions = outputs.argmax(dim=1)

            # Multiply by the batch size so a smaller final batch is weighted correctly
            total_loss += loss.item() * labels.size(0)
            total_correct += (predictions == labels).sum().item()
            total_images += labels.size(0)

    return total_loss / total_images, 100 * total_correct / total_images


def train_model(model, train_loader, val_loader, name, optimizer=None):
    """
    Trains the model for EPOCHS epochs with cross-entropy loss.
    The optimiser is Adam with LEARNING_RATE unless another optimiser is passed in
    (Exercise 1 uses this to compare Adam with SGD).
    After every epoch it evaluates on the validation set.
    Returns a history dictionary with the loss and accuracy of every epoch.
    """
    # Same seed and same batch order in every experiment
    set_seed()
    train_loader.generator.manual_seed(SEED)
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    start_time = time.time()

    for epoch in range(EPOCHS):
        # Training mode (turns on dropout when a model uses it)
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_images = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            # Clear old gradients, then calculate the outputs and loss
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)

            # Calculate gradients, then update the weights
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_images += labels.size(0)

        # Stop early if training breaks down, instead of wasting the remaining epochs
        if not np.isfinite(total_loss):
            print(f"Training stopped at epoch {epoch + 1}: the loss is no longer a number.")
            break

        train_loss = total_loss / total_images
        train_accuracy = 100 * total_correct / total_images
        val_loss, val_accuracy = evaluate(model, val_loader)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_accuracy)
        history["val_acc"].append(val_accuracy)

        print(f"{name} | epoch {epoch + 1:2d}/{EPOCHS} | "
              f"train loss {train_loss:.4f}, acc {train_accuracy:.2f}% | "
              f"val loss {val_loss:.4f}, acc {val_accuracy:.2f}%")

    history["train_time"] = time.time() - start_time
    print(f"Training took {history['train_time'] / 60:.1f} minutes")
    return history


def plot_history(history, title, filename=None):
    """Plots training and validation accuracy and loss by epoch. Saves the figure if a filename is given."""
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_acc"], "o-", label="Training")
    axes[0].plot(epochs, history["val_acc"], "o-", label="Validation")
    axes[0].set_title(f"{title}: accuracy by epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 100)

    axes[1].plot(epochs, history["train_loss"], "o-", label="Training")
    axes[1].plot(epochs, history["val_loss"], "o-", label="Validation")
    axes[1].set_title(f"{title}: error by epoch (cross-entropy loss)")
    axes[1].set_ylabel("Mean cross-entropy loss")
    axes[1].set_ylim(bottom=0)

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)
        ax.legend()
        ax.grid(alpha=0.25)

    plt.tight_layout()
    if filename:
        fig.savefig(os.path.join(FIGURES_DIR, filename), dpi=200, bbox_inches="tight")
    plt.show()


def show_predictions(model, loader, title):
    """Shows 15 validation images. Green titles are correct predictions, red are mistakes."""
    images, labels = next(iter(loader))
    model.eval()
    with torch.no_grad():
        predictions = model(images.to(device)).argmax(dim=1).cpu()

    fig, axes = plt.subplots(3, 5, figsize=(11, 7))
    for index, ax in enumerate(axes.flat):
        true_label = CLASSES[labels[index]]
        predicted_label = CLASSES[predictions[index]]
        colour = "green" if true_label == predicted_label else "red"
        show_image(ax, images[index])
        ax.set_title(f"True: {true_label}\nPred: {predicted_label}", color=colour, fontsize=10)

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def test_model(model):
    """
    Final evaluation of a finished model. This is the only place we use the test set.
    Training accuracy is measured on clean training images (no augmentation).
    It uses the notebook's train_eval_loader, val_loader and test_loader, so every
    model is evaluated on exactly the same images.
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
