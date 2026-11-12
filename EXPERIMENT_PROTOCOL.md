# Experiment Protocol: PUSL3123 Assessment 1

Every experiment in this coursework follows these rules. The marking rubric rewards **controlled comparisons**, so any difference between two runs must come only from the thing being tested. If something here doesn't fit your exercise, ask Kasundi before changing it.

Before opening a Pull Request, check your work against `docs/ASSESSMENT1_REQUIREMENTS.md`.

## 1. Environment

* Run everything in **Google Colab** with *Runtime → Change runtime type → T4 GPU*.
* Use Colab's default PyTorch version. Don't `pip install` a different one.
* Notebooks live in `notebooks/`, named exactly:
  `Ex1_MLP.ipynb`, `Ex2_CNN.ipynb`, `Ex3_Regularisation.ipynb`, `Ex4_Width_Depth.ipynb`

## 2. Start every notebook the same way

Copy **Sections 1 to 7** (Setup to Helper functions) from `notebooks/Ex2_CNN.ipynb` into your notebook, then change the title cell to your exercise. The same code is in `src/shared_setup.py`. The code follows the style of the module labs (Lab 04 MLP and Lab 05 CNN), so use those labs as your reference.

**Do not edit these sections.** If you need a change, tell Kasundi. They must stay identical in all four notebooks.

## 3. Fixed settings (never change these)

| Setting | Value |
|---|---|
| Data split | 45,000 train / 5,000 validation (fixed seed), 10,000 test |
| Seed | 42 |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Epochs | 20 |
| Loss | Cross-entropy |
| Normalisation | CIFAR-10 per-channel mean and std |

## 4. How to run an experiment

Always use the shared functions, in this order:

```python
mlp = create_model(CifarMLP)                                  # same starting weights every time
mlp_history = train_model(mlp, train_loader, val_loader, name="MLP")
plot_history(mlp_history, "MLP", filename="ex1_mlp_curves.png")
mlp_results = test_model(mlp)                            # the only use of the test set
save_results("ex1_mlp", "Ex1", mlp, mlp_history, mlp_results,
             description="3 fully connected layers: 3072-512-256-10")
```

* Create models **only** with `create_model(...)`, never `CifarMLP()` directly.
* Train **only** with `train_model(...)`. Don't write your own training loop.
* For augmentation (Ex3), make new datasets and loaders with `make_datasets(use_augmentation=True)` and `make_loaders(...)`. Validation and test images never get augmentation.
* Build models like the labs: `self.features` (layers with `nn.Sequential`), `self.flatten`, `self.classifier`, with a comment on each trainable layer.

## 5. The test set rule

* The test set is used **only** inside `test_model`, once per finished model.
* Never pick a model, epoch or setting by looking at test accuracy. **Compare and choose using validation accuracy.**
* Breaking this rule is the fastest way to lose marks: the brief states it explicitly.

## 6. Naming

| Item | Format | Examples |
|---|---|---|
| Run name (`save_results`) | `ex<N>_<what>` lowercase | `ex1_mlp`, `ex2_cnn`, `ex3_dropout`, `ex4_width_64` |
| Figure file (`filename`) | `ex<N>_<what>_<chart>.png` | `ex1_mlp_curves.png`, `ex3_gap_bar.png` |
| Figure title | Short model name | `MLP`, `CNN with dropout` |
| Model class | CamelCase | `CifarMLP`, `CifarCNN` |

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
