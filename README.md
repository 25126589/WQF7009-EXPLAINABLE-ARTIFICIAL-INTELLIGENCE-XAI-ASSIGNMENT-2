# WQF7009 Explainable AI: Assignment 2 (XAI on MRI Data)

**Student:** NG HONG HAN (25126589)
**Course:** WQF7009 Explainable Artificial Intelligence, Semester 1 2026/2027

Explaining a VGG16 brain-MRI classifier with two explainable AI (XAI) methods:
**Layer-wise Relevance Propagation (LRP)**, developed from `05_lrp.py` in
[deepfindr/xai-series](https://github.com/deepfindr/xai-series), and **Grad-CAM** as the second method.

The dataset is [SartajBhuvaji/Brain-Tumor-Classification-DataSet](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet)
(four classes: glioma, meningioma, no tumour, pituitary tumour; 2,870 training and 394 test images).

## Repository contents

```
.
├── assignment2_xai_brain_mri_code_25126589_NgHongHan.ipynb   # complete code, run on Google Colab (GPU)
├── results/                                                  # figures written by the notebook
│   ├── fig_training_curves.png    # training/validation loss and validation accuracy per epoch
│   ├── fig_confusion.png          # test confusion matrix
│   ├── caseA.png                  # Case A: correctly classified glioma, original / LRP / Grad-CAM
│   ├── caseB.png                  # Case B: glioma misclassified as meningioma, original / LRP / Grad-CAM
│   ├── fig_examples.png           # one correctly classified example per class, LRP and Grad-CAM
│   └── fig_deletion.png           # deletion tests (pixel level and 16x16 block level)
└── README.md
```

The dataset and the trained checkpoint (`best_vgg16.pt`) are **not** stored in this repository.
The notebook downloads the data and retrains the model. The written report is submitted separately.

## What the notebook does

| Section | Content |
|---|---|
| 1 | Task 1: clones the dataset and `xai-series` |
| 2 | Task 2: copies `Training`/`Testing` to `xai-series/data/brain_mri/training` and `testing`; exact-duplicate check (MD5) |
| 3 | Setup, data loaders, duplicate-aware validation split, VGG16 (ImageNet weights, final layer replaced by 4 classes) |
| 4 | Training with early stopping on validation loss; the best checkpoint is restored |
| 5 | Evaluation on the complete test set: accuracy, per-class metrics, confusion matrix, tumour-versus-no-tumour sensitivity and specificity, calibration, accuracy without duplicated test files |
| 6 | LRP (gamma, epsilon and LRP-0 rules of `05_lrp.py`), with a relevance-conservation check |
| 7 | Grad-CAM on `features[29]` (the last convolutional layer); selection of Case A and Case B; one example per class |
| 8 | Bonus: deletion tests, area over the perturbation curve (AOPC), and agreement between LRP and Grad-CAM |
| 9 | Bonus: clinical consequences of false negatives and false positives |
| 10 | Task 4: facts used in the doctor-to-patient and data-scientist-to-doctor explanations |

## How to run

1. Open the notebook in [Google Colab](https://colab.research.google.com/) and choose **Runtime > Change runtime type > GPU**.
2. Choose **Runtime > Run all**. The notebook clones both GitHub repositories itself, so no manual download is needed.
   Training stops early (maximum 30 epochs).
3. Figures are saved to `results/` and the best checkpoint to `results/best_vgg16.pt`.

The run behind the figures here used Python 3.13, PyTorch 2.14.1 and torchvision 0.29.1 on a Tesla T4.
A fixed seed (42) is set, but GPU operations are not fully deterministic, so repeated runs can differ slightly.

## Setup

- Input: 224x224 RGB, ImageNet normalisation. Training augmentation: random horizontal flip and rotation up to 10 degrees.
- Optimiser: Adam, learning rate 1e-5, batch size 32.
- Early stopping: patience 4 epochs on validation loss (minimum improvement 0.001).
  Stopped after epoch 18; the weights of epoch 14 were restored (validation loss 0.1225, validation accuracy 0.963).
- Validation set: about 14 percent of the training folder (2,461 train / 409 validation), grouped by file hash so that
  identical images never fall on both sides of the split. The Testing folder is never used for training or checkpoint selection.

## Main results (394 test images)

| Measure | Value |
|---|---|
| Accuracy | 0.749 (macro F1 0.716) |
| Accuracy without the 88 test files that duplicate training files | 0.676 (306 files) |
| Tumour-versus-no-tumour sensitivity / specificity | 0.896 / 0.990 |
| Recall: glioma / meningioma / no tumour / pituitary | 0.250 / 0.983 / 0.990 / 0.716 |
| Expected calibration error (10 bins) | 0.200 |

| Explanation findings | |
|---|---|
| LRP | Isolated, speckled spots; net relevance is only about 14 to 16 percent of the explained logit |
| Grad-CAM | Coarse regions; over the visible lesion in Case A |
| Agreement (100 correctly classified images) | Mean Spearman 0.15, mean top-20% overlap 0.19 |
| Block-level deletion (AOPC) | Grad-CAM 0.529, LRP 0.431, random 0.343 |
| Pixel-level deletion (AOPC) | LRP 0.454, Grad-CAM 0.569, random 0.587 (neither map beats random) |

## Limitations

- There are no tumour masks and no clinician review, so localisation by LRP and Grad-CAM was not validated.
  The heatmaps are not tumour segmentations and must not be used for diagnosis.
- 88 test files are byte-identical to training files, and the dataset has no patient identifiers, so patient-level
  independence cannot be verified. Test accuracy is probably optimistic.
- Glioma recall is only 0.25 and the softmax probabilities are poorly calibrated (they stay high on wrong predictions).
- The results come from a single training run, without confidence intervals.
- LRP follows the layer rules of `05_lrp.py`; the signed input pixels were not given a dedicated input-layer rule.

## References

- SartajBhuvaji. Brain-Tumor-Classification-DataSet. https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet
- deepfindr. xai-series (`05_lrp.py`). https://github.com/deepfindr/xai-series
