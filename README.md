# COSC 470 — Lab 6: Convolutional Neural Networks

Caleb Bodkin · Samford University · COSC 470 Artificial Intelligence

**Open [`LAB_6.ipynb`](LAB_6.ipynb)** for the modified code, results table, accuracy graph, parameter graph, and the engineering justification (last cell). The notebook was run end-to-end on a Google Colab T4 GPU.

## Result

**LeanCNN: 99.51% test accuracy with 35,674 parameters.** Both constraints are met (≥ 99% and ≤ 100,000).

| Model | Epochs | Test accuracy | Parameters | MACs / image |
|---|---:|---:|---:|---:|
| Dense (baseline) | 3 | 96.24% | 101,770 | 0.10 M |
| Small CNN (baseline) | 3 | 95.39% | 13,610 | 0.06 M |
| Medium CNN (baseline) | 3 | 98.48% | 56,714 | 0.71 M |
| Large CNN (baseline) | 3 | 98.85% | 467,818 | 18.7 M |
| TinyCNN (design iteration) | 3 | 97.80% | 9,202 | 1.4 M |
| LeanCNN without BatchNorm (design iteration) | 3 | 97.11% | 35,514 | 5.5 M |
| LeanCNN (design iteration) | 3 | 98.62% | 35,674 | 5.5 M |
| **LeanCNN (final)** | 10 | **99.51%** | **35,674** | 5.5 M |

**LeanCNN architecture:** five 3×3 conv layers with BatchNorm (16 → 16 → pool → 32 → 32 → pool → 64), then global average pooling, dropout 0.1, and `Linear(64, 10)`. The final run trains it with Adam plus a one-cycle LR schedule (max 0.003) for 10 epochs, with light rotation/shift augmentation.

The main idea: 86% of the Large CNN's parameters sit in its `Linear(3136, 128)` classifier. Replacing that layer with global average pooling frees almost the whole budget for convolutions. LeanCNN ends up with 13× fewer parameters and 3.4× less compute than the Large CNN, and is 0.66 points more accurate.

![Accuracy graph](accuracy_graph.png)
![Parameter graph](parameter_graph.png)

## Running it

Open the notebook in Colab (Runtime → Run all) or any Jupyter environment with PyTorch. It takes about 5 minutes on a GPU. The baseline models come from the course starting point, [`kartoone/cosc470_2026/startingpoints/lab6.ipynb`](https://github.com/kartoone/cosc470_2026/blob/main/startingpoints/lab6.ipynb).
