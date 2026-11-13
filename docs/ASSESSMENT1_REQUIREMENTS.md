# PUSL3123 Assessment 1: Requirements and Marking Checklist

Summary of `PUSL3123_Assessment_Brief_26-27.pdf` (Assessment 1: Set Exercises). Check every task against this before opening a Pull Request. If anything here seems to differ from the PDF, the PDF wins.

**Aim of Assessment 1 (from the brief):** investigate how neural network architecture, regularisation, data augmentation and model complexity influence image classification performance. The coursework emphasises **controlled experimentation**, **critical analysis of results**, and understanding the factors that influence performance and generalisation.

## Submission

| Item | Detail |
|---|---|
| Weight | 50% of the module |
| Deadline | 7 Dec 2026, 16:00 (the brief prints 7/12/2027; confirmed as a typo). Group target: 6 Dec |
| Report | One PDF, about 3,000 words (excludes references and the Individual Contributions section) |
| Code | ZIP of separate Jupyter notebooks, one per exercise: `Ex1_MLP`, `Ex2_CNN`, `Ex3_Regularisation`, `Ex4_Width_Depth` |
| Where | DLE submission area, uploaded by one group member |

## Dataset rules

* CIFAR-10 from `torchvision.datasets.CIFAR10`: 60,000 RGB 32×32 images, 10 classes.
* Use the standard partitions: 50,000 training, 10,000 test.
* **The test partition must never be used for training, hyperparameter tuning or model selection.**
* Our setup: 45,000 training / 5,000 validation with `random_split` and seed 42. The test set is used only in `test_model`.

## Exercise requirements

### Exercise 1: MLP (13 marks)
1. MLP with **three trainable layers**.
2. Suitable activation function, loss function and optimiser, with reasons.
3. Data preprocessing, training and evaluation in PyTorch.
4. Report **training and test performance**.
5. Present **training and validation loss plots**.

### Exercise 2: CNN (10 marks)
1. CNN with **three trainable layers** (pooling and activation allowed).
2. Same dataset partitions as Exercise 1.
3. Comparable training settings wherever practical.
4. Compare MLP and CNN: **accuracy, training and validation loss, parameter counts**.
5. Discuss the differences and **how convolution influences image feature learning**.

### Exercise 3: Regularisation and generalisation (17 marks)
Baseline = the Exercise 2 CNN. Test each technique **independently** against the unchanged baseline:
* **Dropout** in an appropriate part of the CNN.
* **Data augmentation** on training images (e.g. small rotations, translations).

1. Same training and validation partitions in all experiments.
2. Consistent training conditions.
3. Compare **training accuracy, test accuracy and the gap between them**.
4. Present results in a **comparative table or graph**.
5. Discuss which techniques improve generalisation, which have limited benefit, and why.

### Exercise 4: Width and depth (10 marks)
1. **Three widths**: increasing number of kernels in each hidden layer.
2. **Three depths**: different numbers of layers.
3. Evaluate all **six** variations.
4. Same split and training conditions.
5. Record **validation accuracy, training loss and number of trainable parameters** (we also record training time for computational complexity).
6. Graphs, e.g. validation accuracy against width and depth.
7. Discuss model complexity, accuracy, training behaviour and overfitting.

## Report requirements

* All four exercises **in order**, each clearly labelled.
* For each exercise: architecture and experimental setup; results with tables, graphs and metrics; comparative analysis; critical discussion.
* **Individual Contributions** section at the **start**.
* A clear **conclusion** and **references** at the end.

## Code requirements

* Each notebook includes dataset preparation, model, training and evaluation.
* Clearly organised, commented and runnable from top to bottom.
* Dependencies and instructions to reproduce the results (README and requirements.txt).
* **Code and report must be consistent.**

### Good coding practice (marked on every exercise)
1. **Functionality:** meets all requirements; works on typical and edge cases; error handling, no crashes.
2. **Efficiency:** good use of performance and resources; no unnecessary repetition or complexity.
3. **Readability:** logical structure; standard formatting; clear names.
4. **Documentation:** comments explain non-obvious parts and the reasons for decisions; understandable by someone new.

Also from the brief:
* Keep versions (GitHub is the university-recommended repository).
* Code must run without errors, with all dependencies included.
* **Show your working:** don't delete failed attempts; comment them out with a note. Marks can be given for attempts.

## Marking rubric (applied to EACH exercise)

| Criterion | Weight | 1st (70%+) | 2:1 (60–69%) |
|---|---|---|---|
| Report content | 60% | Rigorous experimental analysis, comprehensive comparisons, insightful interpretation; excellent understanding of architectures, generalisation and performance factors | Comprehensive coverage, clear results, appropriate visualisations, well-supported comparisons, good critical understanding |
| Report presentation | 20% | Exceptionally clear and professional; precisely labelled tables and graphs integrated with concise technical discussion | Well structured and clearly written; accurately labelled tables and graphs integrated with the discussion |
| Source code | 20% | Complete, efficient, robust; excellent organisation, readability, documentation and reproducibility | All models correct; well structured, readable, documented and reproducible with minor issues |

**What this means for us:** 80% of each exercise's mark comes from the report. Every result needs an explanation of *why* it happened, linked to lecture concepts. Ex3 is worth the most (17 of 50 marks).

## Follow the module lab style

Our code follows Lab 04 (MNIST MLP) and Lab 05 (MNIST CNN):
* `from torch import nn`, `random_split` + `Subset`, `make_transform(use_augmentation)`.
* Models use `self.features`, `self.flatten`, `self.classifier`, with a comment on each trainable layer.
* Dropout as in Lab 05: `nn.Dropout(p=0.5)` before the fully connected layers.
* Shape check and parameter counts before training; results table for each epoch; accuracy and loss curves; validation prediction grid; test evaluation once at the end.

## Checklist before every Pull Request

- [ ] Every requirement for the exercise above is met
- [ ] Sections 1–7 (shared setup) are unchanged from `src/shared_setup.py`
- [ ] Models built with `create_model`, trained with `train_model`, tested with `test_model`
- [ ] Test set used only in `test_model`; all choices made with validation accuracy
- [ ] Fixed settings: seed 42, Adam, learning rate 0.001, batch size 64, 20 epochs, cross-entropy loss
- [ ] Notebook runs top to bottom with no errors; outputs saved
- [ ] Results JSON (`ex<N>_<name>`) and figures committed; numbers match the notebook
- [ ] Markdown before every section; docstrings; comments explain why
- [ ] Failed attempts kept with comments
- [ ] Figures labelled (title, axes, legend)
- [ ] Discussion explains *why*, not just *what*
