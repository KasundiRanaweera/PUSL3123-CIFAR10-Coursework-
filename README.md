# PUSL3123 AI and Machine Learning - Assessment 1 (Set Exercises)

Neural network image classification on CIFAR-10 using PyTorch: MLP vs CNN,
regularisation (dropout, data augmentation), and the effect of model width and depth.

Repository: https://github.com/KasundiRanaweera/PUSL3123-CIFAR10-Coursework-

## Contents

| File or folder | Contents |
|---|---|
| `notebooks/Ex1_MLP.ipynb` | Exercise 1: MLP with three trainable layers, design checks, training and validation loss plots |
| `notebooks/Ex2_CNN.ipynb` | Exercise 2: CNN with three trainable layers, comparison with the MLP |
| `notebooks/Ex3_Regularisation.ipynb` | Exercise 3: dropout and data augmentation, each against the unchanged baseline, then combined; checks of the dropout rate and placement and of each part of the augmentation |
| `notebooks/Ex4_Width_Depth.ipynb` | Exercise 4: three widths and three depths of the CNN, plus the baseline |
| `notebooks/Repeat_Runs_Seeds.ipynb` | The key models trained again with seeds 1 and 2, to show how much results change with the seed |
| `src/shared_setup.py` | Reference copy of Sections 1 to 7, which are the same in every notebook (data loading, split, seeds, training and evaluation functions), without the Colab-only Google Drive connection. Each notebook contains this code itself, so it runs on its own |
| `src/make_figures.py` | Draws the report figures (`figures/report/fig01` to `fig11`, numbered as in the report) and `results/report_tables.md` from the saved results |
| `results/` | Saved settings, final results and per-epoch history of every training run (JSON), the seed summary (`results/seeds/`) and the design checks for the Exercise 1 MLP and the Exercise 3 dropout and augmentation settings (`results/design/`) |
| `figures/` | Figures saved by the notebooks; `figures/report/` holds the figures used in the report |
| `requirements.txt` | Python packages and the versions used |
| `git_history.txt` | Every commit in the repository, with date, author and message (in the submission ZIP; made from this repository with `git log`) |

## How to reproduce the results

The notebooks were run on Google Colab with a free T4 GPU. On a T4, training takes about 30 minutes for Ex1, 5 for Ex2 (10 if the MLP has to be retrained), 30 for Ex3, 35 for Ex4 and 95 for `Repeat_Runs_Seeds` if every run is trained from scratch. Downloading CIFAR-10 at the start of each notebook adds 10 to 30 minutes on Colab, depending on the connection.

1. Open a notebook in Google Colab: *File → Open notebook → GitHub* (from the repository), or *File → Upload notebook* (from this ZIP).
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Restart session and run all*. Allow Google Drive access when asked: results, figures and model weights are saved to `MyDrive/PUSL3123-CIFAR10/`. If access is declined, the notebook saves to the Colab session instead.
4. Run the notebooks in order, Ex1 to Ex4, then `Repeat_Runs_Seeds`. `Ex2_CNN.ipynb` loads the MLP saved by Ex1; if it is not found, Ex2 retrains the same MLP first (about 4 minutes). `Repeat_Runs_Seeds.ipynb` reads the seed-42 results of the four exercises; any that are missing are trained again with seed 42.

CIFAR-10 is downloaded automatically by `torchvision` on the first run. Each notebook downloads it again into the Colab session (about 170 MB), so every notebook can be run on its own in a fresh session; the data is not stored on Drive or in this repository.

To run locally instead, install the packages in `requirements.txt` (`pip install -r requirements.txt`) and open the notebooks in Jupyter. Training on a CPU is much slower.

To redraw the report figures and `results/report_tables.md` from the saved results, run `python src/make_figures.py` from this folder.

## Repeatability

Every notebook uses seed 42, the same 45,000 / 5,000 training and validation split, and deterministic GPU settings, so re-running a notebook on the same setup gives the same numbers. The test set is used only once per finished model. To show how much results change with the seed alone, `Repeat_Runs_Seeds.ipynb` trains the key models again with seeds 1 and 2 (same split) and reports the mean and standard deviation over the three seeds. Results may still differ slightly on different hardware or with different PyTorch or CUDA versions.
