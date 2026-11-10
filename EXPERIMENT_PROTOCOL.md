# Experiment Protocol: PUSL3123 Assessment 1

Every experiment in this coursework follows these rules. The marking rubric rewards **controlled comparisons**, so any difference between two runs must come only from the thing being tested. If something here doesn't fit your exercise, ask Kasundi before changing it.

## 1. Environment

* Run everything in **Google Colab** with *Runtime → Change runtime type → T4 GPU*.
* Use Colab's default PyTorch version. Don't `pip install` a different one.
* Notebooks live in `notebooks/`, named exactly:
  `Ex1_MLP.ipynb`, `Ex2_CNN.ipynb`, `Ex3_Regularisation.ipynb`, `Ex4_Width_Depth.ipynb`

## 2. Start every notebook the same way

Copy the first four cells of `notebooks/Ex2_CNN.ipynb` into your notebook:

1. Title cell (change it to your exercise and list the brief requirements it covers)
2. **Storage** cell (mounts Google Drive)
3. **Shared setup** markdown cell
4. **Shared setup** code cell (identical to `src/shared_setup.py`)

**Do not edit the shared setup cell.** If you need a change, tell Kasundi. It must stay identical in all four notebooks.

## 3. Fixed settings (never change these)

| Setting | Value |
|---|---|
| Data split | 45,000 train / 5,000 validation (fixed seed), 10,000 test |
| Seed | 42 |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs | 20 |
| Loss | Cross-entropy |
| Normalisation | CIFAR-10 per-channel mean and std |

## 4. How to run an experiment

Always use the shared functions, in this order:

```python
model = build_model(MyModel)                 # seeds first -> identical starting weights
hist = train_model(model, train_loader, val_loader, name="Ex1 MLP")
plot_curves(hist, "Exercise 1: MLP", save_as="ex1_mlp_curves.png")
final = final_evaluation(model, train_eval_loader, val_loader, test_loader)
save_run("ex1_mlp", "Ex1", model, hist, final, notes="3072-512-256-10, ReLU")
```

* Create models **only** with `build_model(...)`, never `MyModel()` directly.
* Train **only** with `train_model(...)`. Don't write your own training loop.
* For augmentation (Ex3), make new loaders with `get_loaders(train_tf=...)`. Validation and test loaders never get augmentation.

## 5. The test set rule

* The test set is used **only** inside `final_evaluation`, once per finished model.
* Never pick a model, epoch or setting by looking at test accuracy. **Compare and choose using validation accuracy.**
* Breaking this rule is the fastest way to lose marks: the brief states it explicitly.

## 6. Naming

| Item | Format | Examples |
|---|---|---|
| Run name (`save_run`) | `ex<N>_<what>` lowercase | `ex1_mlp`, `ex2_cnn_baseline`, `ex3_dropout`, `ex4_width_64` |
| Figure file (`save_as`) | `ex<N>_<what>_<chart>.png` | `ex1_mlp_curves.png`, `ex3_gap_bar.png` |
| Figure title | `Exercise N: <description>` | `Exercise 3: Dropout` |
| Model class | CamelCase | `MLP`, `BaselineCNN` |

The Ex2 comparison loads `results/ex1_mlp.json`, so **Ex1 must use the run name `ex1_mlp`**.

## 7. Code quality (20% of the mark)

* Add a markdown cell before each section saying what it does and which brief requirement it covers.
* Comment anything that isn't obvious, and add a docstring to every function and class.
* **Keep failed attempts.** Comment them out with a note on what went wrong. The brief says markers can award marks for attempts.
* Before pushing: *Runtime → Restart and run all*. The notebook must run top to bottom without errors.

## 8. Git and branches

Each exercise has its own branch. `main` only holds reviewed work.

| Branch | Notebook | Who works on it |
|---|---|---|
| `main` | Shared setup, protocol, merged exercises | Kasundi merges only |
| `ex1-mlp` | `Ex1_MLP.ipynb` | Member 2 (Kasundi adds the design-choice runs) |
| `ex2-cnn` | `Ex2_CNN.ipynb` | Kasundi (baseline), Member 3 (comparison and analysis) |
| `ex3-regularisation` | `Ex3_Regularisation.ipynb` | Kasundi |
| `ex4-width-depth` | `Ex4_Width_Depth.ipynb` | Member 4 (Kasundi adds the overfitting curves) |

* Work **only on your exercise branch**, never directly on `main`.
* `git pull` before you start and before you push.
* Commit message format: `Ex1: add MLP training and loss plots`
* When your task is ready, open a **Pull Request** from your branch into `main`. Kasundi reviews it against the rubric and merges it.
* Commit `results/<run>.json` files and figures. **Don't commit `results/summary.csv`**: Kasundi rebuilds the combined table.
* Never commit `data/` or `.pth` files (already in `.gitignore`).

**Saving from Colab:** *File → Save a copy in GitHub*, choose our repo, **your exercise branch**, and the path `notebooks/<your notebook>.ipynb`.

## 9. Task book and reviews

* Move your task to **In progress** in the task book when you start.
* When done, push, then message Kasundi. **Kasundi reviews it against the rubric before it's marked Done.**
* Stuck for more than a day? Say so early. Blocked tasks hold up the rest of the group.
