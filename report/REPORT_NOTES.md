# Report Notes: PUSL3123 Assessment 1

Working notes for the final report. Every number here comes from `results/*.json` (see `results/report_tables.md`). Update this file after each experiment, so writing the report is mostly assembling these notes.

**Marking reminder:** each exercise is marked separately: report content 60%, presentation 20%, code 20%. A 1st needs rigorous analysis, comprehensive comparisons and *insightful interpretation*: always say **why** a result happened and link it to a lecture concept.

## Report structure and word budget (about 3,000 words)

The word limit excludes references and the Individual Contributions section.

| Section | Words | Notes |
|---|---:|---|
| Individual Contributions | (not counted) | **At the start.** Each member's work on implementation, experiments, analysis and report writing |
| 1. Introduction and method | 300 | Aim, dataset, split, preprocessing, fixed training settings, why they are fixed |
| 2. Exercise 1: MLP (13 marks) | 600 | Architecture, choices with reasons, results, curves, discussion |
| 3. Exercise 2: CNN (10 marks) | 500 | Architecture, comparison with MLP, why convolution works |
| 4. Exercise 3: Regularisation (17 marks) | 850 | Biggest section: dropout and augmentation tested separately, table + graph, discussion |
| 5. Exercise 4: Width and depth (10 marks) | 550 | Six models, graphs, complexity vs accuracy vs overfitting |
| 6. Conclusion | 200 | Main findings across all four exercises |
| References | (not counted) | Harvard style |

Every exercise section needs: **architecture and setup → results (table and figure) → comparison → critical discussion**. Label each figure and table ("Figure 3", "Table 2") and refer to it in the text.

## 1. Method (applies to every exercise)

**Dataset:** CIFAR-10 (Krizhevsky, 2009): 60,000 RGB images of 32 × 32 pixels in 10 classes. We use the standard partitions: 50,000 training and 10,000 test images.

**Split:** 45,000 training / 5,000 validation, taken from the training partition with `random_split` and a fixed seed (42). The test set is used **once per model**, after training, and never for choosing settings. This follows the brief's rule against test-set tuning and model selection.

**Class balance:** perfectly balanced, 5,000 training and 1,000 test images per class. So accuracy is a fair metric here; on imbalanced data it can mislead (Lecture 3).

**Preprocessing:** `ToTensor()` (pixel values 0–1), then per-channel normalisation with the standard CIFAR-10 training-set mean and standard deviation. Normalising puts all inputs on a similar scale, which helps gradient-based training. No test data is used in preprocessing.

**Fixed training settings (all experiments):**

| Setting | Value | Reason |
|---|---|---|
| Loss | Cross-entropy | Standard for multi-class classification; takes raw scores (logits) |
| Optimiser | Adam, learning rate 0.001 | Adapts the step size for each weight (Kingma and Ba, 2015); same as the module labs |
| Batch size | 64 | Same as the module labs |
| Epochs | 20, no early stopping | A fixed budget means every model is compared under identical conditions |
| Seed | 42 | Same starting weights and batch order: results repeat exactly |

**Controlled comparisons:** each experiment changes **one thing** compared with its baseline. This is what the rubric calls rigorous experimental analysis.

**Two training-accuracy figures:** the per-epoch training accuracy is averaged while the weights are still changing. The final training accuracy we report is measured once on the finished model with clean (unaugmented) training images. **Always quote the final one.**

## 2. Exercise 1: MLP

*(Numbers: see `results/report_tables.md`.)*

* **Architecture:** Flatten (3,072) → Linear 512 + ReLU → Linear 256 + ReLU → Linear 10. Three trainable layers, **1,707,274 parameters**.
* **Choices and reasons:** ReLU avoids vanishing gradients (Lecture 4) and matches the CNN; cross-entropy; Adam; hidden sizes shrink towards the 10 outputs.
* **Results:** training / validation / test accuracy, gap, epoch of lowest validation loss.
* **Figure:** `figures/report/ex1_mlp_curves.png` (training and validation loss, required by the brief).
* **Discussion points:**
  * Flattening throws away the spatial layout: the MLP sees 3,072 separate numbers, not an image.
  * Every first-layer neuron connects to every pixel, so the parameter count is huge (1.57M in layer 1 alone) and the model memorises easily → overfitting.
  * A small shift of an object changes every input value, so the MLP has to learn the same pattern again at every position (Lecture 5: "the prediction is basically based on a sum of pixel intensities").

## 3. Exercise 2: CNN

**Architecture (three trainable layers, 60,362 parameters):**

| Layer | Kernel / stride / padding | Output | Parameters |
|---|---|---|---:|
| Input | — | 3 × 32 × 32 | — |
| Conv 1 + ReLU | 3 / 1 / 1 | 32 × 32 × 32 | 896 |
| Max pool | 2 / 2 / 0 | 32 × 16 × 16 | 0 |
| Conv 2 + ReLU | 3 / 1 / 1 | 64 × 16 × 16 | 18,496 |
| Max pool | 2 / 2 / 0 | 64 × 8 × 8 | 0 |
| Flatten | — | 4,096 | 0 |
| Fully connected | — | 10 | 40,970 |

**Results (`ex2_cnn`):**

| Metric | Value |
|---|---:|
| Training accuracy (final, clean images) | 92.57% |
| Validation accuracy | 68.98% |
| **Test accuracy** | **68.46%** |
| Train–test gap | 24.11 points |
| Lowest validation loss | epoch 6 (0.842) |
| Final validation loss (epoch 20) | 1.326 |
| Final training loss (clean images) | 0.214 |
| Training time (T4 GPU) | 4.3 min (MLP: 4.1 to 4.6 min) |

**Figure:** `figures/report/ex2_cnn_curves.png` (Figure: CNN learning curves, epoch 6 marked).

**Key observations to write up:**

1. **Overfitting from epoch 6.** Validation loss falls to 0.842 at epoch 6, then rises to 1.326 by epoch 20, while training loss keeps falling. Validation accuracy flattens at about 69–72% while training accuracy keeps rising to over 90%. This is the textbook sign of overfitting: training error falls while validation error rises, and the learning curves diverge (Lecture 3). It motivates Exercise 3.
2. **Validation ≈ test (68.98% vs 68.46%).** The held-out validation set is a reliable stand-in for the test set, which justifies choosing models with it.
3. **Epoch 1: validation (62.4%) above training (53.5%).** Training accuracy is averaged during the epoch while the weights are still poor; validation uses the improved end-of-epoch weights.
4. **Where the parameters are:** 68% of the parameters (40,970) are in the single fully connected layer, yet the two conv layers (19,392 together) do the feature extraction.

**Discussion: how convolution influences feature learning (brief requirement 5):**

* **Local receptive fields:** each filter looks at a 3 × 3 neighbourhood, so it learns local patterns such as edges, corners and colour blobs.
* **Weight sharing:** the same filter is applied at every position, so a pattern learned in one place is recognised anywhere. This needs far fewer parameters than a fully connected layer (Conv 1 has only 896).
* **Hierarchy:** Conv 1 finds simple patterns; Conv 2 combines them into more complex shapes (the "automatic feature extractor" in LeCun et al., 1998; Lecture 5).
* **Pooling:** keeps the strongest response in each region, adding some tolerance to small shifts and halving the size of the feature maps.
* **Result:** CNN 68.46% vs MLP 50.95% test accuracy (+17.51 points) with 28.3 times fewer parameters. Better on every class (+7.6 dog to +24.8 deer). Main confusions: dog↔cat, truck→car, bird→deer, ship→plane. About 3.3 times more multiply-adds per image (5.6M vs 1.7M), yet similar T4 training time (4.3 vs 4.1 to 4.6 min). An accidental CPU run gave 69.10% in 16.1 min: shows hardware affects time a lot and results slightly.
* **Visual evidence:** Conv 1 filters = small colour/contrast detectors; Conv 1 maps follow the horse's edges; Conv 2 maps are sparser and respond to parts (legs, ground); MLP FC1 weights are noisy whole-image templates.

**Ex2 figures (in `figures/`):** `ex2_mlp_vs_cnn.png`, `ex2_per_class.png` (per-class bars + confusion matrix), `ex2_conv1_filters.png`, `ex2_feature_maps.png`, `ex2_mlp_fc1_weights.png`.

## 4. Exercise 3: Regularisation

**Results (`ex3_*`, final T4 run; baseline retrained in Ex3 and identical to `ex2_cnn`):**

| Model | Train acc. | Val acc. | Test acc. | Gap | Change in test | Lowest val loss (epoch) | Time |
|---|---:|---:|---:|---:|---:|---|---:|
| Baseline | 92.57% | 68.98% | 68.46% | 24.11 | — | 0.8424 (6) | 4.8 min |
| Dropout 0.5 | 84.67% | 74.40% | 75.13% | 9.54 | +6.67 | 0.7342 (20) | 4.7 min |
| Augmentation | 78.80% | 75.56% | **76.21%** | 2.59 | **+7.75** | 0.6982 (20) | 6.6 min |
| Dropout + augmentation | 75.95% | 74.14% | 73.49% | **2.46** | +5.03 | 0.7569 (20) | 6.6 min |

**Key findings:** both techniques improve generalisation on their own (augmentation most: gap 24.11 → 2.59); training accuracy falls, so gains come from generalisation, not better fitting; regularised models are still improving at epoch 20; the combined model underfits (validation above training throughout; 67.3% epoch-average training accuracy at epoch 20), so the combination has limited benefit for a 60k-parameter CNN in 20 epochs. More than early stopping: the baseline's best validation accuracy was 71.64% (epoch 7) against 74.40% / 75.56% for dropout / augmentation. Dropout and augmentation differ by only 1.08 points on one seed (T25 seeds needed).

**Figures:** `figures/ex3_comparison.png` (notebook), `figures/ex3_augmentation_examples.png`, `figures/report/ex3_regularisation.png`, `figures/report/ex3_validation_loss.png`.

* **Baseline:** the unchanged Ex2 CNN (`ex2_cnn`: 92.57% train, 68.46% test, gap 24.11).
* **Dropout:** `nn.Dropout(p=0.5)` before the fully connected layer (as in Lab 05), since that layer holds most parameters and is where memorisation happens. Dropout randomly switches off activations during training, so the network can't rely on any single feature (Srivastava et al., 2014). It is turned off at test time by `model.eval()`.
* **Augmentation:** `RandomAffine(degrees=10, translate=(0.1, 0.1))` (as in Lab 05) plus `RandomHorizontalFlip`. Flips are valid for CIFAR-10 objects (a mirrored car is still a car), unlike for handwritten digits. Applied to training images only.
* **Each technique tested independently** against the baseline (brief requirement), then one combined run as an extra.
* **Compare:** training accuracy, test accuracy and the gap. **Table + figure:** `figures/report/ex3_regularisation.png` and `ex3_validation_loss.png`.
* **Discussion points:** which technique closes the gap most, and why; whether test accuracy actually improves or only the gap shrinks (training accuracy can fall); augmentation adds new training views, so it helps generalisation more as the data gets more varied; possible limits (dropout on a small model can underfit; 20 epochs may be too short for augmentation to reach its best).

## 5. Exercise 4: Width and depth

**Setup:** `FlexibleCNN(channels)` builds the Exercise 2 CNN from a list of filter counts (Conv 3×3 + ReLU + MaxPool per layer, one FC layer). `(32, 64)` is the baseline and reproduces Ex2 exactly (68.46% test). Widths (16, 32), (64, 128), (128, 256); depths 1, 3 and 4 layers (extra layers 64 filters). Same seed, split, Adam 0.001, batch 64, 20 epochs.

| Model | Params | Val acc | Train loss | Test acc | Gap | Time (min) |
|---|---:|---:|---:|---:|---:|---:|
| Width 16, 32 | 25,578 | 68.36 | 0.5183 | 68.18 | 13.84 | 4.4 |
| **Baseline 32, 64** | 60,362 | 68.98 | 0.2135 | 68.46 | 24.11 | 4.4 |
| Width 64, 128 | 157,578 | 69.88 | 0.1318 | 69.88 | 25.43 | 4.5 |
| Width 128, 256 | 462,602 | 69.76 | 0.3524 | 70.01 | 17.50 | 4.6 |
| Depth 1 | 82,826 | 63.46 | 0.4349 | 62.78 | 22.59 | 4.3 |
| Depth 3 | 66,570 | 71.92 | 0.2038 | 72.29 | 20.21 | 4.7 |
| Depth 4 | 95,818 | 72.88 | 0.1673 | 72.61 | 21.32 | 4.7 |

**Key findings (full discussion in notebook Section 15):**

* More parameters ≠ better: depth 4 (95,818 params) beats width 128 (462,602) by 3.1 points.
* Width: diminishing returns (+0.6, +0.9, then nothing); mostly lowers training loss → more memorisation. Width 128 has higher training loss and is still improving at epoch 20 (same LR/epochs may not suit it; one run only).
* Depth: helps at every step (63.5 → 69.0 → 71.9 → 72.9). Likely reason: receptive field grows (about 4, 10, 22, 32+ pixels), hierarchy of features (Lecture 5). Depth 1 has more params than the baseline but is worst.
* Overfitting: every model's validation loss is lowest at epochs 6–8 then rises. Gap largest for width 64 (25.43), smallest for width 16 (13.84, because it fits less). Deeper models overfit a little less than the baseline.
* Computational cost (multiply–adds per image, Ex4 Section 8): baseline 5.6 M, width 16 1.6 M, width 64 20.7 M, width 128 79.2 M (14×), depth 1 1.0 M, depth 3 8.0 M, depth 4 8.6 M (1.5×). Depth: +4 points for 1.5× compute; width: +1 point for 14×.
* Time hardly changes (4.3–4.7 min on T4): small models, GPU parallelism, data loading hide the extra computation.
* Next step: combine depth with Ex3 regularisation.
* Limitations: one seed (T25 adds 3 seeds), depth also shrinks the FC layer, fixed LR and epochs.

**Figures:** `figures/report/ex4_width_depth.png` (report), notebook figures `figures/ex4_width_depth.png` and `figures/ex4_overfitting.png`.

## Repeat runs with three seeds (T25, `Repeat_Runs_Seeds.ipynb`)

Seeds 42, 1, 2; same split. Seed 42 check reproduces Ex2 exactly. Use these mean ± std values in the report tables (or cite them next to the seed-42 numbers).

| Model | Val acc (%) | Test acc (%) | Gap (points) |
|---|---:|---:|---:|
| MLP | 50.87 ± 0.14 | 51.04 ± 0.12 | 32.65 ± 0.66 |
| CNN (baseline) | 68.99 ± 0.81 | 68.95 ± 0.57 | 23.42 ± 1.03 |
| CNN + dropout | 74.54 ± 0.26 | 75.03 ± 0.55 | 9.68 ± 0.50 |
| CNN + augmentation | 74.43 ± 1.21 | 75.28 ± 1.53 | 2.24 ± 0.42 |
| CNN + dropout + augmentation | 73.71 ± 0.38 | 73.75 ± 0.27 | 1.98 ± 0.41 |
| Width 64, 128 | 69.67 ± 0.69 | 69.67 ± 0.31 | 25.93 ± 0.51 |
| Width 128, 256 | 70.07 ± 0.43 | 70.32 ± 0.32 | 18.66 ± 4.59 |
| Depth 3 | 72.86 ± 0.83 | 72.69 ± 0.35 | 20.72 ± 0.85 |
| Depth 4 | 73.05 ± 0.32 | 72.82 ± 0.33 | 21.87 ± 1.00 |

* All main conclusions hold. Not confirmed: augmentation > dropout in accuracy (tied; augmentation only wins on the gap) and depth 4 > depth 3 (tied).
* Width 128 training is unstable across seeds (final training loss 0.35 / 0.17 / 0.42).
* Ex1 hidden sizes (validation, seed 42): (256,128) best 52.64%, (512,256) 51.78%, (1024,512) 52.26%: under 1 point apart, so size is not the MLP's limit.
* Figure: `figures/seeds_validation_accuracy.png`.

## 6. Conclusion: points to make

* CNN beats MLP because of convolution, weight sharing and pooling *(confirm with Ex1 numbers)*.
* The baseline CNN overfits from epoch 6; regularisation *(Ex3 result)*.
* Capacity vs generalisation: depth helped far more than width; more parameters mostly meant more overfitting (Ex4).
* Limitations: three seeds only for the key models, fixed 20 epochs, small models, no learning-rate schedule.

## Figures checklist

| Figure | File | Status |
|---|---|---|
| CNN learning curves | `figures/report/ex2_cnn_curves.png` | ✓ Ready |
| MLP learning curves | `figures/report/ex1_mlp_curves.png` | ✓ Ready |
| MLP vs CNN | `figures/report/ex2_mlp_vs_cnn.png` | ✓ Ready |
| Regularisation comparison | `figures/report/ex3_regularisation.png` | ✓ Ready |
| Validation loss by technique | `figures/report/ex3_validation_loss.png` | ✓ Ready |
| Width and depth | `figures/report/ex4_width_depth.png` | ✓ Ready |
| Seed spread | `figures/seeds_validation_accuracy.png` | ✓ Ready |

Regenerate all of them with `python src/make_figures.py` after every new run.

## References (Harvard)

* Glorot, X. and Bengio, Y. (2010) 'Understanding the difficulty of training deep feedforward neural networks', *Proceedings of the 13th International Conference on Artificial Intelligence and Statistics*, pp. 249–256.
* Kingma, D.P. and Ba, J. (2015) 'Adam: a method for stochastic optimization', *International Conference on Learning Representations (ICLR)*.
* Krizhevsky, A. (2009) *Learning multiple layers of features from tiny images*. Technical report, University of Toronto.
* Krizhevsky, A., Sutskever, I. and Hinton, G.E. (2012) 'ImageNet classification with deep convolutional neural networks', *Advances in Neural Information Processing Systems*, 25.
* LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. (1998) 'Gradient-based learning applied to document recognition', *Proceedings of the IEEE*, 86(11), pp. 2278–2324.
* Paszke, A. et al. (2019) 'PyTorch: an imperative style, high-performance deep learning library', *Advances in Neural Information Processing Systems*, 32.
* Shorten, C. and Khoshgoftaar, T.M. (2019) 'A survey on image data augmentation for deep learning', *Journal of Big Data*, 6(1), p. 60.
* Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. (2014) 'Dropout: a simple way to prevent neural networks from overfitting', *Journal of Machine Learning Research*, 15(1), pp. 1929–1958.
* Module lectures: Singh, V. (2026) PUSL3123 Lectures 3–6, University of Plymouth.
