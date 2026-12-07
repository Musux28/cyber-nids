# Network Intrusion Detection with Machine Learning (NSL-KDD)

Team project for **BFOR516 – Advanced Data Analytics for Cybersecurity**, University at Albany (Spring 2026).
Original team repository: `nickyhill/BFOR516-Team-1`.

## Problem

A Network Intrusion Detection System (NIDS) has to decide, for every network connection, whether it is normal traffic or an attack. Rule- and signature-based systems miss new attack patterns, so this project tests whether machine learning models can learn to separate normal and malicious traffic from connection-level features, and how well they **generalize to attacks they have never seen**.

## Dataset

[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) (Canadian Institute for Cybersecurity, University of New Brunswick), an improved version of KDD Cup '99 with duplicate records removed.

| File | Records | Notes |
|---|---|---|
| `KDDTrain.txt` / `KDDTrain+.txt` | 125,973 | Training set (the `+` version adds a difficulty score) |
| `KDDTest.txt` / `KDDTest+.txt` | 22,544 | Official test set, includes attack types **not present in training** |

Each record has 41 features describing a connection (duration, protocol, service, TCP flag, bytes sent and received, failed logins, connection-rate statistics, etc.) and a label: `normal` or one of ~40 specific attack names.

## Methodology

**Preprocessing**
- Removed rows with missing values and the non-feature `difficulty` column
- Binary target: `normal` → 0, any attack → 1
- Multi-class target: attacks grouped into the 4 standard categories: **DoS**, **Probe**, **R2L** (remote-to-local), **U2R** (user-to-root)
- One-hot encoding of categorical features (`protocol_type`, `service`, `flag`)
- Test set columns realigned to match training columns (some services appear only in one set)
- `StandardScaler` fitted on training data only, to avoid data leakage
- Class weighting to handle class imbalance

**Models**

| Script | Model | Task | Key design choices |
|---|---|---|---|
| `decision_tree.py` | Decision Tree | Binary | `max_depth=20`, `min_samples_split=10`, balanced class weights |
| `random_forest.py` | Random Forest | Binary | 100 trees, balanced class weights |
| `main.py` | Feed-forward neural network | Binary | 5 hidden layers (128 → 512 → 64), dropout 0.3, early stopping; 15-feature subset |
| `transformer.py` | Text-based Transformer | Binary | Each connection serialized as text (`duration: 0 \| protocol_type: tcp \| ...`), tokenized, then 2 Transformer encoder blocks with multi-head self-attention |
| `transformers.py` | Numeric Transformer + Isolation Forest | Binary | Each feature treated as a token; Isolation Forest anomaly score added as an extra feature |
| `all.py` | Multi-class neural network | 5 classes | Softmax output over normal / DoS / Probe / R2L / U2R |
| `nids_models.ipynb` | All of the above | — | Single notebook with shared preprocessing |

## Results

**Binary classification on the official test set (KDDTest, 22,544 connections)**

| Model | Accuracy | Precision (attack) | Recall (attack) | Recall (normal) |
|---|---|---|---|---|
| Decision Tree | 0.80 | 0.97 | 0.68 | 0.97 |
| Random Forest | 0.78 | 0.97 | 0.63 | 0.97 |
| Neural network (`main.py`) | ~0.80 | 0.92 | 0.70 | 0.92 |

**Multi-class neural network (20% held-out split of KDDTrain+, 25,195 connections):** ~99.5% accuracy. DoS, Normal and Probe are classified almost perfectly. The rare classes are harder: R2L 191/224 correct, U2R 4/11.

| Multi-class neural network | Binary model, held-out training split |
|---|---|
| ![](images/multiclass_nn_confusion.png) | ![](images/random_forest_confusion.png) |

| Neural network on KDDTest (run 1) | Neural network on KDDTest (run 2) |
|---|---|
| ![](images/binary_nn_confusion.png) | ![](images/binary_nn_confusion_test.png) |

## Key findings

1. **Generalization gap.** Models reach ~99% accuracy on a held-out split of the training data but drop to ~78–80% on the official test set. The test set contains attack types the models never saw during training, which is exactly the situation a real NIDS faces with zero-day attacks.
2. **High precision, lower recall.** When the models flag an attack they are right ~97% of the time, but they miss roughly 30–37% of attacks in the test set. In a security context, missed attacks (false negatives) are usually more costly than false alarms, so the decision threshold should be tuned toward recall (the Transformer scripts lower it to 0.3 for this reason).
3. **Simple models are competitive.** A single Decision Tree matched or beat the Random Forest and neural network on the test set, and it is fast and easy to explain to an analyst.
4. **Rare attacks are the hardest.** U2R and R2L have very few training examples, so even a model with ~99.5% overall accuracy misclassifies many of them.

## Limitations and next steps

- Try SMOTE or other oversampling for the rare R2L and U2R classes
- Tune the classification threshold on a validation set to trade precision for recall
- Validate on a more recent dataset (e.g. CIC-IDS2017) since NSL-KDD traffic dates from the late 1990s
- Add feature-importance analysis (e.g. SHAP) to explain which features drive detections

## My contribution

Built and evaluated the Decision Tree and Random Forest classifiers: preprocessing (one-hot encoding, scaling, train/test column alignment), class-imbalance handling, and evaluation with classification reports and confusion matrices.

## Project structure

```
data/      NSL-KDD train and test files
models/    shared column definitions (vars.py)
images/    confusion matrices
*.py       one script per model
nids_models.ipynb   all models in one notebook
```

## How to run

```bash
pip install -r requirements.txt
python decision_tree.py      # or random_forest.py, main.py, transformer.py, transformers.py, all.py
```

## Tech stack

Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · Matplotlib · Seaborn
