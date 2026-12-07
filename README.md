# Network Intrusion Detection with Machine Learning (NSL-KDD)

Team project for **BFOR516 – Advanced Data Analytics for Cybersecurity**, University at Albany (Spring 2026).
Original team repository: `nickyhill/BFOR516-Team-1`.

## Overview

This project compares classical machine learning and deep learning models for detecting malicious network connections in the [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) dataset.

| Script | Model | Task |
|---|---|---|
| `decision_tree.py` | Decision Tree (depth-limited, class-balanced) | Binary: normal vs attack |
| `random_forest.py` | Random Forest (100 trees, class-balanced) | Binary: normal vs attack |
| `main.py` | Feed-forward neural network with dropout + early stopping | Binary |
| `transformer.py` | Text-based Transformer (connection features serialized as text) | Binary |
| `transformers.py` | Numeric Transformer + Isolation Forest anomaly score | Binary |
| `all.py` | Multi-class neural network | normal / DoS / Probe / R2L / U2R |
| `nids_models.ipynb` | All models in a single notebook | — |

## My contribution

Built and evaluated the Decision Tree and Random Forest classifiers: preprocessing (one-hot encoding, scaling, train/test column alignment), class-imbalance handling, and evaluation with classification reports and confusion matrices.

## Results

| Multi-class neural network | Random Forest |
|---|---|
| ![](images/multiclass_nn_confusion.png) | ![](images/random_forest_confusion.png) |

| Binary neural network | Binary neural network (KDDTest) |
|---|---|
| ![](images/binary_nn_confusion.png) | ![](images/binary_nn_confusion_test.png) |

## Project structure

```
data/      NSL-KDD train/test files (KDDTrain.txt, KDDTest.txt, KDDTrain+.txt, KDDTest+.txt)
models/    shared column definitions (vars.py)
images/    confusion matrices
```

## How to run

```bash
pip install -r requirements.txt
python decision_tree.py      # or random_forest.py, main.py, transformer.py, transformers.py, all.py
```

## Tech stack

Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · Matplotlib · Seaborn

## Dataset

NSL-KDD, Canadian Institute for Cybersecurity, University of New Brunswick.
