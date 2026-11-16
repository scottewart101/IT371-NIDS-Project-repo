# Network Intrusion Detection System (NIDS)

IT 371: Applied AI for IT, George Mason University
Team: Jordan, Scott, Connor

We train machine learning models to label each network connection in the NSL-KDD dataset as **normal** or as one of four attack families: **DoS, Probe, R2L, or U2R**.

## What's in this repo

| Path | Contents |
| --- | --- |
| `NIDS_Update_II.ipynb` | EDA, preprocessing, feature selection, and the baseline model. Saved with all outputs. |
| `data/KDDTrain+.txt`, `data/KDDTest+.txt` | Original NSL-KDD files (125,973 and 22,544 rows, no header row) |
| `data/train_preprocessed.csv.gz`, `data/test_preprocessed.csv.gz` | Preprocessed data: 107 features plus `attack_class` |
| `figs/` | EDA charts, confusion matrix, and result tables (CSV) |
| `slides/` | Project Update I and Project Update II decks |
| `PRESENTATION_SCRIPT.md` | Slide-by-slide script for Scott, Connor, and Jordan |

## How to run it

**Google Colab:** upload `NIDS_Update_II.ipynb` and click **Runtime > Run all**. If the `data/` folder isn't there, the notebook downloads the raw files itself. A full run takes about 2 minutes.

**Locally:**

```bash
pip install -r requirements.txt
jupyter notebook NIDS_Update_II.ipynb
```

## Pipeline so far

1. **Load:** add the 41 feature names, since the files have no header row
2. **EDA:** class balance, data quality, summary statistics, skew and outliers, correlations
3. **Preprocess:**
   - map 23 raw training labels to 5 classes
   - drop `num_outbound_cmds` (constant) and `difficulty` (not a traffic feature)
   - apply log(1 + x) to 14 skewed columns
   - one-hot encode protocol, service, and flag
   - Min-Max scale, fit on training data only
4. **Feature selection:** 41 raw features become 121 after encoding, then 107 after dropping
   - 5 near-duplicate features (correlation above 0.95)
   - 9 near-empty one-hot columns

   The remaining features are ranked by mutual information and chi-square.
5. **Baseline:** Logistic Regression, plus a Decision Tree for reference

## Baseline results

| Metric | Logistic Regression | Decision Tree |
| --- | --- | --- |
| 5-fold CV accuracy (KDDTrain+) | 99.1% | 99.8% |
| Test accuracy (KDDTest+) | 75.4% | 76.1% |
| Test macro F1 | 0.53 | 0.53 |
| R2L recall | 4.9% | 5.3% |
| U2R recall | 7.5% | 8.0% |
| False alarm rate | 7.2% | 2.8% |

KDDTest+ includes 17 attack types that never appear in training. That gap explains most of the drop from cross-validation to the test set.

## Next steps

- Train Random Forest (primary model), XGBoost, and an MLP neural network
- Try Isolation Forest as a stretch goal for attacks the classifiers never saw
- Handle class imbalance with class weights and SMOTE
- Compare all models on macro F1, recall for each class, and false alarm rate

## Data source

Canadian Institute for Cybersecurity, University of New Brunswick. NSL-KDD dataset: https://www.unb.ca/cic/datasets/nsl.html
Files from the public mirror at https://github.com/defcom17/NSL_KDD
