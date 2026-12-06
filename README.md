# Network Intrusion Detection System (NIDS)

IT 371: Applied AI for IT, George Mason University
Team: Scott Ewart, Connor, Jordan

We train machine learning models to label each network connection in the NSL-KDD dataset as **normal** or as one of four attack families: **DoS, Probe, R2L, or U2R**.

## Final project submission

| Required item | Where it is |
| --- | --- |
| PowerPoint slides | `slides/NIDS_Final_Presentation.pptx` (PDF copy: `slides/NIDS_Final_Presentation.pdf`). Speaker notes hold the script for each presenter. |
| All the code | `NIDS_Final_Project.ipynb` (saved with all outputs) and the same code as `NIDS_Final_Project.py` |
| Input dataset | `data/KDDTrain+.txt`, `data/KDDTest+.txt` (raw NSL-KDD), plus `data/train_preprocessed.csv.gz`, `data/test_preprocessed.csv.gz` |
| All the results (Word) | `report/NIDS_Final_Results.docx` |
| Raw result tables and charts | `results/` (CSV + `summary.json`) and `figs/` (PNG) |

Earlier work: `NIDS_Update_Il-FINISHED.ipynb` and `slides/NIDS_Project_Update_I.pptx`, `slides/NIDS_Project_Update_II.pptx`.

## Final results (KDDTest+, never used for training or tuning)

| Model | Accuracy | Macro F1 | Detection rate | False alarm rate |
| --- | --- | --- | --- | --- |
| Logistic Regression (baseline) | 75.4% | 0.527 | 64.2% | 7.2% |
| Decision Tree | 76.1% | 0.528 | 64.5% | 2.8% |
| Random Forest (tuned) | 76.4% | 0.510 | 63.1% | 3.0% |
| XGBoost (tuned) | 79.4% | 0.577 | 70.4% | 2.9% |
| **MLP ensemble (final model)** | **78.6%** | **0.591** | **68.9%** | **3.7%** |
| MLP + Isolation Forest (hybrid) | n/a | n/a | 74.5% | 4.3% |

* Final model: 5 MLP neural networks (107 → 128 ReLU → 64 ReLU → 5 softmax; Adam, learning rate 0.001, batch size 1024, L2 alpha 0.0001, early stopping) trained on SMOTE-balanced data, with their probabilities averaged.
* R2L recall rose from 4.9% to 15.7% and U2R recall from 7.5% to 13.0% compared with the baseline.
* Hyperparameters were tuned on a validation set that holds out 9 whole attack types, so tuning rewards generalization to unseen attacks.

## How to run it

**Google Colab:** upload `NIDS_Final_Project.ipynb`, run `!pip install -q xgboost imbalanced-learn`, then **Runtime > Run all**. If the `data/` folder isn't there, the notebook downloads the raw files itself. A full run takes about 30 to 40 minutes on a 2-core CPU.

**Locally:**

```bash
pip install -r requirements.txt
jupyter notebook NIDS_Final_Project.ipynb
```

## Pipeline

1. **EDA:** class balance, data quality, summary statistics, skew and outliers, correlations
2. **Preprocess:** map labels to 5 classes; drop `num_outbound_cmds` and `difficulty`; log(1 + x) on 14 skewed columns; one-hot encode protocol, service and flag; Min-Max scale (fit on train only); 121 → 107 features
3. **Split:** official KDDTrain+ / KDDTest+; validation set with 9 attack types held out; SMOTE on training rows only
4. **Models:** Logistic Regression and Decision Tree baseline, Random Forest, XGBoost, MLP neural network, Isolation Forest
5. **Tuning:** grid search for Random Forest and XGBoost, staged search for the MLP
6. **Evaluation:** accuracy, macro precision/recall/F1, per-class recall, confusion matrix, detection and false alarm rates, known vs unseen attacks, sample predictions

## Data source

Canadian Institute for Cybersecurity, University of New Brunswick. NSL-KDD dataset: https://www.unb.ca/cic/datasets/nsl.html
Files from the public mirror at https://github.com/defcom17/NSL_KDD
