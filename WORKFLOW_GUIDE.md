# Git and Colab Guide: PUSL3123 Assessment 1

How we use GitHub and Google Colab together. Read `EXPERIMENT_PROTOCOL.md` too: it covers the experiment rules. This guide covers the tools.

## How it fits together

| Tool | What it's for |
|---|---|
| **GitHub** | The main copy of all code, results and figures. Each exercise has its own branch |
| **Google Colab** | Where we run the notebooks, using a free T4 GPU |
| **Google Drive** | Where Colab saves results while a notebook runs, so nothing is lost if Colab disconnects |
| **Task book** | Who does what and when, with live status |

The flow for every task:

```
pull latest → open notebook in Colab → run → save notebook to GitHub
→ copy results from Drive into the repo → push → Pull Request → Kasundi reviews and merges
```

## 1. One-time setup

**Accept the GitHub invite.** Check your email or github.com/notifications.

**Install Git** (Windows): download from git-scm.com and keep the default options.

**Clone the repo.** Open Git Bash in the folder where you want it:
```bash
git clone https://github.com/KasundiRanaweera/PUSL3123-CIFAR10-Coursework-.git
cd PUSL3123-CIFAR10-Coursework-
git config user.name "Your Name"
git config user.email "your-github-email@example.com"
```
The first time you push, a browser window asks you to sign in to GitHub. That only happens once.

**Connect Colab to GitHub.** In Colab: File → Open notebook → GitHub tab → tick **Include private repos** → allow access.

## 2. Branches

| Branch | Notebook | Who |
|---|---|---|
| `main` | Reviewed work only | Kasundi merges |
| `ex1-mlp` | `Ex1_MLP.ipynb` | Member 2 (Kasundi adds the design-choice runs) |
| `ex2-cnn` | `Ex2_CNN.ipynb` | Kasundi (baseline), Member 3 (comparison and analysis) |
| `ex3-regularisation` | `Ex3_Regularisation.ipynb` | Kasundi |
| `ex4-width-depth` | `Ex4_Width_Depth.ipynb` | Member 4 (Kasundi adds the CNN builder and overfitting curves) |

**Never commit directly to `main`.** Only edit your own notebook. Two people editing the same notebook causes conflicts that are hard to fix.

## 3. Before you start work (every time)

```bash
git fetch
git switch ex1-mlp        # your branch
git pull
```

## 4. Working in Colab

**Open your notebook:**
1. Go to colab.research.google.com → File → Open notebook → **GitHub** tab.
2. Choose the repo, change the branch to **yours**, and click your notebook.
3. If it doesn't exist yet, open `notebooks/Ex2_CNN.ipynb` from `main`, then *File → Save a copy in GitHub* to your branch with your notebook's name. Delete the Ex2-specific sections and keep **Sections 1–3** unchanged.

**Run it:**
1. Runtime → Change runtime type → **T4 GPU** → Save.
2. Click **Connect** (top right) and wait for the RAM/Disk bars.
3. Run the cells. Allow Google Drive access when the first cell asks. If nothing happens, check for a hidden pop-up window.
4. Check the first outputs say `Device: cuda` and `Training: 45000  Validation: 5000  Test: 10000`.

**Save it back to GitHub:**
1. File → **Save a copy in GitHub**.
2. Repository: our repo. Branch: **yours**. Path: `notebooks/<your notebook>.ipynb`.
3. Write a commit message such as `Ex1: train MLP and plot loss curves`.
4. Untick **Include a link to Colaboratory**, then click OK.

**Good to know:**
* Colab disconnects after about 90 minutes idle. Results already saved to Drive are safe.
* Each new session downloads CIFAR-10 again (1–2 minutes). That's normal.
* If Run all's menu items are greyed out, click **Connect** first.

## 5. Adding results and figures to the repo

Colab's GitHub save stores only the notebook. Your results are in Google Drive under `MyDrive/PUSL3123-CIFAR10/`.

1. Download your files from Drive: `results/<run_name>.json` and `figures/<name>.png`.
2. Copy them into the same folders in your local repo.
3. Commit and push:
```bash
git pull                      # brings in the notebook you saved from Colab
git add results/ex1_mlp.json figures/ex1_mlp_curves.png
git commit -m "Ex1: add MLP results and training curves"
git push
```

**Don't commit** `results/summary.csv`, `checkpoints/` or `data/`. They're already in `.gitignore`.

## 6. Pull Request (when a task is finished)

1. On GitHub, click **Compare & pull request** (yellow bar), or Pull requests → New.
2. Set **base: `main`** and **compare: your branch**.
3. Title: the task number and name, e.g. `T06: Ex1 MLP`.
4. Add **Kasundi** as reviewer and click **Create pull request**.
5. Kasundi checks it against the protocol and rubric, then merges it or asks for changes.
6. Set the task to **Done** in the task book once it's merged.

## 7. Getting other people's work

When work you need has been merged into `main` (for example, Ex1 results for the Ex2 comparison):
```bash
git switch <your branch>
git pull
git merge main
git push
```

## 8. Common problems

| Problem | Fix |
|---|---|
| Colab doesn't show the repo | Tick **Include private repos** and allow access |
| Run all options greyed out | Click **Connect** first |
| `Device: cpu` | Runtime → Change runtime type → T4 GPU |
| No T4 available | Free GPU limit reached; try again later |
| `git push` rejected | Run `git pull` first, then push again |
| Merge conflict in a notebook | Don't fix it yourself. Message Kasundi |
| Results different from before | Check you didn't change Sections 1–3. Results should be identical on a re-run |
| Stuck for more than a day | Message Kasundi straight away |
