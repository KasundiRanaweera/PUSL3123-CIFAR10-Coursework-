# PUSL3123 AI and Machine Learning - Assessment 1 (Set Exercises)

Neural network image classification on CIFAR-10 using PyTorch: MLP vs CNN,
regularisation (dropout, data augmentation), and the effect of model width and depth.

## Structure

| Folder | Contents |
|---|---|
| `docs/` | Assessment brief (PDF) and the requirements and marking checklist |
| `notebooks/` | One Jupyter notebook per exercise (`Ex1_MLP`, `Ex2_CNN`, `Ex3_Regularisation`, `Ex4_Width_Depth`), plus `Repeat_Runs_Seeds`, which repeats the key models with three seeds |
| `src/` | Shared setup code used by every notebook (data split, seeds, training and evaluation) |
| `results/` | Saved metrics (JSON/CSV) from every training run |
| `figures/` | Charts used in the report |
| `report/` | Report drafts |

## How to reproduce the results

The notebooks were run on Google Colab with a free T4 GPU. On a T4, Ex1 takes about 25 minutes, Ex2 about 10, Ex3 about 25, Ex4 about 35 and `Repeat_Runs_Seeds` about 95.

1. Open a notebook in Google Colab (*File → Open notebook → GitHub*), for example `notebooks/Ex1_MLP.ipynb`.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Restart session and run all*. Allow Google Drive access when asked: results, figures and model weights are saved to `MyDrive/PUSL3123-CIFAR10/`.
4. Run the notebooks in order. `Ex2_CNN.ipynb` loads the results and weights saved by `Ex1_MLP.ipynb`, so Ex1 must be run first in the same Drive folder. `Repeat_Runs_Seeds.ipynb` reads the seed-42 results of all four exercises, so run it last.

CIFAR-10 is downloaded automatically by `torchvision` on the first run.

To run locally instead, install the packages in `requirements.txt` (`pip install -r requirements.txt`) and open the notebooks in Jupyter. Training on a CPU is much slower.

To regenerate the report figures and `results/report_tables.md` from the saved results, run `python src/make_figures.py`.

## Repeatability

Every notebook uses seed 42, the same 45,000 / 5,000 training and validation split, and deterministic GPU settings, so re-running a notebook on the same setup gives the same numbers. To show how much results change with the seed alone, `Repeat_Runs_Seeds.ipynb` trains the key models again with seeds 1 and 2 (same split) and reports the mean and standard deviation over the three seeds. Results may still differ slightly on different hardware or with different PyTorch or CUDA versions.
