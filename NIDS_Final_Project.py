#!/usr/bin/env python
# coding: utf-8

# # IT 371 · Network Intrusion Detection System (NIDS) · Final Project
# **Team:** Scott Ewart, Connor, Jordan
# **Dataset:** NSL-KDD (Canadian Institute for Cybersecurity, University of New Brunswick)
# 
# **Goal:** classify each network connection as `normal` or one of four attack families (`DoS`, `Probe`, `R2L`, `U2R`) so a SOC analyst gets an alert they can act on.
# 
# | Section | Content | Owner |
# |---|---|---|
# | 0–1 | Setup, dataset overview, EDA | Scott |
# | 2–3 | Preprocessing, feature selection, train / validation / test strategy | Connor |
# | 4 | Baseline: Logistic Regression + Decision Tree (from Update II) | Jordan |
# | 5–8 | Class imbalance (SMOTE), Random Forest, XGBoost, MLP neural network, tuning | Connor (models) / Jordan (tuning) |
# | 9–11 | Final comparison, confusion matrix, testing outputs, Isolation Forest safety net | Jordan |
# 
# Runtime: about 25–35 minutes on a 2-core CPU (Google Colab free tier is similar). All outputs are saved to `figs/` and `results/`.

# ## 0. Setup

# In[1]:


# Uncomment on Google Colab if xgboost / imbalanced-learn are missing
# !pip install -q xgboost imbalanced-learn


# In[2]:


import os, urllib.request, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif, chi2
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import time, json
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
os.makedirs("data", exist_ok=True)
os.makedirs("figs", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Chart style used for every figure in the deck
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 13,
})
CLASS_ORDER  = ["normal", "DoS", "Probe", "R2L", "U2R"]
CLASS_COLORS = {"normal": "#12A38A", "DoS": "#E4572E", "Probe": "#F2A541",
                "R2L": "#3E7CB1", "U2R": "#2A4152"}
MODEL_COLORS = {"Logistic Regression": "#9A94B5", "Decision Tree": "#B3A9F5", "Random Forest": "#38A3D1",
                "XGBoost": "#F2B134", "MLP (single run)": "#8E80EE", "MLP ensemble (final)": "#6C5CE7"}


# In[3]:


BASE = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
for f in ["KDDTrain+.txt", "KDDTest+.txt"]:
    if not os.path.exists(f"data/{f}"):
        urllib.request.urlretrieve(BASE + f, f"data/{f}")
print(os.listdir("data"))


# ## 1. Dataset overview and EDA  *(Scott)*

# In[4]:


COLS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
"wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
"root_shell","su_attempted","num_root","num_file_creations","num_shells",
"num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count",
"srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
"same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count",
"dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
"dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
"dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
"label","difficulty"]

train_raw = pd.read_csv("data/KDDTrain+.txt", names=COLS)
test_raw  = pd.read_csv("data/KDDTest+.txt",  names=COLS)
print("Train:", train_raw.shape, " Test:", test_raw.shape)
train_raw.head()


# In[5]:


# Data types: 3 text (categorical) columns, the rest numeric
feat_cols = COLS[:41]
cat_cols  = ["protocol_type", "service", "flag"]
binary_cols = [c for c in feat_cols if c not in cat_cols and set(train_raw[c].unique()) <= {0, 1}]
num_cols  = [c for c in feat_cols if c not in cat_cols]
print(f"Categorical: {len(cat_cols)}  |  Numeric: {len(num_cols)} (of which binary 0/1: {len(binary_cols)})")
print("Binary flags:", binary_cols)
print("Unique values  protocol:", train_raw.protocol_type.nunique(),
      " service:", train_raw.service.nunique(), " flag:", train_raw.flag.nunique())


# ### Target variable: 5 classes

# In[6]:


ATTACK_MAP = {
 **{a: "DoS" for a in ["back","land","neptune","pod","smurf","teardrop","apache2",
                       "mailbomb","processtable","udpstorm","worm"]},
 **{a: "Probe" for a in ["ipsweep","nmap","portsweep","satan","mscan","saint"]},
 **{a: "R2L" for a in ["ftp_write","guess_passwd","imap","multihop","phf","spy",
                       "warezclient","warezmaster","named","sendmail","snmpgetattack",
                       "snmpguess","xlock","xsnoop"]},
 **{a: "U2R" for a in ["buffer_overflow","loadmodule","perl","rootkit","ps",
                       "sqlattack","xterm","httptunnel"]},
 "normal": "normal",
}
for df in (train_raw, test_raw):
    df["attack_class"] = df["label"].map(ATTACK_MAP)
assert train_raw.attack_class.notna().all() and test_raw.attack_class.notna().all()

unseen = sorted(set(test_raw.label) - set(train_raw.label))
print(f"Attack names in train: {train_raw.label.nunique()-1} | in test: {test_raw.label.nunique()-1}")
print(f"{len(unseen)} attack names appear ONLY in the test set:", unseen)
print(f"Test rows using those unseen attacks: {test_raw.label.isin(unseen).sum():,}")

dist = pd.DataFrame({
    "train": train_raw.attack_class.value_counts(),
    "train_%": (train_raw.attack_class.value_counts(normalize=True)*100).round(2),
    "test": test_raw.attack_class.value_counts(),
    "test_%": (test_raw.attack_class.value_counts(normalize=True)*100).round(2),
}).loc[CLASS_ORDER]
dist


# In[7]:


fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, df) in zip(axes, [("Training set", train_raw), ("Test set", test_raw)]):
    counts = df.attack_class.value_counts().reindex(CLASS_ORDER)
    bars = ax.bar(CLASS_ORDER, counts, color=[CLASS_COLORS[c] for c in CLASS_ORDER])
    ax.set_yscale("log"); ax.set_title(f"{name} ({len(df):,} rows)")
    ax.set_ylabel("Records (log scale)")
    for b, v in zip(bars, counts):
        ax.text(b.get_x()+b.get_width()/2, v*1.15, f"{v:,}", ha="center", fontsize=9)
    ax.set_ylim(10, counts.max()*4)
plt.suptitle("Class distribution: heavily imbalanced", fontweight="bold")
plt.tight_layout(); plt.savefig("figs/fig1_class_distribution.png"); plt.show()


# ### Data quality: missing values, duplicates, constant columns

# In[8]:


quality = {
    "missing values (train)": int(train_raw.isna().sum().sum()),
    "missing values (test)":  int(test_raw.isna().sum().sum()),
    "duplicate rows (train)": int(train_raw[feat_cols+['label']].duplicated().sum()),
    "duplicate rows (test)":  int(test_raw[feat_cols+['label']].duplicated().sum()),
}
const_cols = [c for c in feat_cols if train_raw[c].nunique() == 1]
quality["constant columns"] = const_cols
for k, v in quality.items(): print(f"{k:28s} {v}")

rare = {c: round(train_raw[c].mean()*100, 3) for c in binary_cols}
print("\n% of training rows where each binary flag = 1:", rare)


# ### Summary statistics

# In[9]:


summary = train_raw[num_cols].describe().T
summary["skew"] = train_raw[num_cols].skew()
summary["zero_%"] = (train_raw[num_cols] == 0).mean()*100
summary = summary[["mean","std","min","50%","max","skew","zero_%"]].round(2)
summary.sort_values("skew", ascending=False).head(12)


# In[10]:


def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    return ((s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)).mean()*100
for c in ["duration", "src_bytes", "dst_bytes"]:
    print(f"{c:10s} max={train_raw[c].max():>13,}  median={train_raw[c].median():>6,.0f}  "
          f"IQR outliers={iqr_outliers(train_raw[c]):.1f}%")


# In[11]:


fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(train_raw.src_bytes, bins=60, color="#2A4152")
axes[0].set_yscale("log"); axes[0].set_title("src_bytes (raw): one huge spike near 0")
axes[0].set_xlabel("Bytes sent by source"); axes[0].set_ylabel("Records (log)")
d = train_raw.assign(log_src=np.log1p(train_raw.src_bytes))
sns.boxplot(data=d, x="attack_class", y="log_src", order=CLASS_ORDER,
            palette=CLASS_COLORS, ax=axes[1], fliersize=1.5)
axes[1].set_title("log(1 + src_bytes) by class"); axes[1].set_xlabel("")
axes[1].set_ylabel("log(1 + bytes)")
plt.tight_layout(); plt.savefig("figs/fig2_src_bytes_outliers.png"); plt.show()


# In[12]:


ct = pd.crosstab(train_raw.protocol_type, train_raw.attack_class)[CLASS_ORDER]
ct_pct = ct.div(ct.sum(axis=1), axis=0)*100
ax = ct_pct.plot(kind="barh", stacked=True, figsize=(9, 3.2),
                 color=[CLASS_COLORS[c] for c in CLASS_ORDER], width=0.7)
ax.set_xlabel("% of connections"); ax.set_ylabel("")
ax.set_title("Traffic mix by protocol")
ax.legend(ncol=5, bbox_to_anchor=(0.5, -0.32), loc="upper center", frameon=False)
for i, p in enumerate(ct.index):
    ax.text(101, i, f"{ct.loc[p].sum():,}", va="center", fontsize=9)
plt.tight_layout(); plt.savefig("figs/fig3_protocol_by_class.png"); plt.show()
ct


# In[13]:


rate_cols = [c for c in num_cols if c.endswith("_rate")] + ["count", "srv_count",
             "dst_host_count", "dst_host_srv_count"]
corr = train_raw[rate_cols].corr()
plt.figure(figsize=(10, 8.5))
sns.heatmap(corr, cmap="RdBu_r", vmin=-1, vmax=1, square=True,
            cbar_kws={"shrink": .7, "label": "Pearson r"}, linewidths=.3)
plt.title("Correlation of traffic-rate features")
plt.tight_layout(); plt.savefig("figs/fig4_correlation_heatmap.png"); plt.show()

pairs = (corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
         .loc[lambda s: s.abs() > 0.95].sort_values(ascending=False))
print(f"{len(pairs)} feature pairs with |r| > 0.95:\n", pairs.round(3))


# ## 2. Preprocessing and feature selection  *(Connor)*

# In[14]:


train = train_raw.copy(); test = test_raw.copy()

drop = ["label", "difficulty"] + const_cols
train.drop(columns=drop, inplace=True); test.drop(columns=drop, inplace=True)

assert train.isna().sum().sum() == 0 and test.isna().sum().sum() == 0

skewed = [c for c in num_cols if c not in const_cols and c not in binary_cols
          and not c.endswith("_rate") and train_raw[c].skew() > 2]
for df in (train, test):
    df[skewed] = np.log1p(df[skewed])
print(f"log1p applied to {len(skewed)} skewed columns:", skewed)


# In[15]:


X_train = pd.get_dummies(train.drop(columns="attack_class"), columns=cat_cols, dtype=int)
X_test  = pd.get_dummies(test.drop(columns="attack_class"),  columns=cat_cols, dtype=int)
X_test  = X_test.reindex(columns=X_train.columns, fill_value=0)
y_train, y_test = train.attack_class, test.attack_class
print("After one-hot encoding:", X_train.shape[1], "columns")

scaler = MinMaxScaler().fit(X_train)
X_train = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns)
X_test  = pd.DataFrame(scaler.transform(X_test),  columns=X_train.columns).clip(0, 1)


# In[16]:


num_after = [c for c in X_train.columns if c in num_cols]
c = X_train[num_after].corr().abs()
upper = c.where(np.triu(np.ones(c.shape, bool), 1))
redundant = [col for col in upper.columns if (upper[col] > 0.95).any()]
print("Redundant (dropped):", redundant)

sparse = [col for col in X_train.columns if col not in num_cols and X_train[col].mean() < 1e-4]
print(f"Near-empty one-hot columns (dropped): {len(sparse)}")

X_train_sel = X_train.drop(columns=redundant + sparse)
X_test_sel  = X_test.drop(columns=redundant + sparse)
print(f"Final feature count: {X_train_sel.shape[1]}  (from 41 raw -> {X_train.shape[1]} encoded)")


# In[17]:


mi = pd.Series(mutual_info_classif(X_train_sel, y_train, random_state=RANDOM_STATE,
                                   discrete_features="auto"),
               index=X_train_sel.columns).sort_values(ascending=False)
chi_scores, _ = chi2(X_train_sel, y_train)          # works because every feature is scaled to 0-1
chi = pd.Series(chi_scores, index=X_train_sel.columns).sort_values(ascending=False)
overlap = set(mi.head(15).index) & set(chi.head(15).index)
print(f"Top-15 overlap between mutual information and chi-square: {len(overlap)} of 15")

top = mi.head(15)[::-1]
plt.figure(figsize=(8, 5.5))
plt.barh(top.index, top.values, color="#12A38A")
plt.title("Top 15 features by mutual information"); plt.xlabel("Mutual information with class")
plt.tight_layout(); plt.savefig("figs/fig5_feature_importance_mi.png"); plt.show()
mi.head(15).round(3).to_csv("figs/top15_mutual_information.csv")
mi.head(15).round(3)


# In[18]:


pd.concat([X_train_sel, y_train.rename("attack_class")], axis=1).to_csv("data/train_preprocessed.csv.gz", index=False)
pd.concat([X_test_sel, y_test.reset_index(drop=True).rename("attack_class")], axis=1).to_csv("data/test_preprocessed.csv.gz", index=False)
print("Saved data/train_preprocessed.csv.gz and data/test_preprocessed.csv.gz")


# ## 3. Train / validation / test strategy  *(Connor)*
# * **Test set:** the official `KDDTest+` file (22,544 rows). It is never used for training or tuning; each final model scores on it once.
# * **Training set:** the official `KDDTrain+` file (125,973 rows).
# * **Why a special validation set:** in Update II, 5-fold CV said 99% while the test set said 75%. Ordinary CV only checks attack types the model has already seen. So for tuning we hold out **9 whole attack types** (plus a stratified 20% of everything else). That validation set behaves like the test set: it contains attacks the model has never seen.
# * After tuning, every model is retrained on the **full** training set before it is scored on `KDDTest+`.

# In[19]:


HOLDOUT_ATTACKS = ["back", "teardrop",                                  # DoS
                   "nmap",                                              # Probe
                   "guess_passwd", "warezmaster", "imap", "multihop",   # R2L
                   "rootkit", "perl"]                                   # U2R
held = train_raw.label.isin(HOLDOUT_ATTACKS).values
rest = np.where(~held)[0]
fit_idx, val_idx = train_test_split(rest, test_size=0.2, stratify=y_train.values[rest],
                                    random_state=RANDOM_STATE)
val_idx = np.concatenate([val_idx, np.where(held)[0]])
X_fit, y_fit = X_train_sel.iloc[fit_idx], y_train.values[fit_idx]
X_val, y_val = X_train_sel.iloc[val_idx], y_train.values[val_idx]
y_test_arr = y_test.values

split_tbl = pd.DataFrame({"fit (tuning)": pd.Series(y_fit).value_counts(),
                          "validation":   pd.Series(y_val).value_counts(),
                          "full train":   y_train.value_counts(),
                          "test (KDDTest+)": y_test.value_counts()}).loc[CLASS_ORDER]
split_tbl.loc["total"] = split_tbl.sum()
split_tbl.to_csv("results/split_sizes.csv")
print(f"Held-out attack types: {len(HOLDOUT_ATTACKS)}  |  held-out rows: {held.sum():,}")
split_tbl


# ### Shared helpers: SMOTE and evaluation
# SMOTE (Chawla et al., 2002) creates synthetic R2L and U2R rows by interpolating between real neighbours. It is applied **only to training data**, never to validation or test rows.

# In[20]:


SMOTE_TARGET = {"R2L": 10_000, "U2R": 5_000}

def smote(X, y):
    return SMOTE(sampling_strategy=SMOTE_TARGET, random_state=RANDOM_STATE).fit_resample(X, y)

seen_mask = ~test_raw.label.isin(unseen).values      # test rows whose attack name appears in training

def evaluate(y_true, y_pred, full=False):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    out = {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p,
           "macro_recall": r, "macro_f1": f,
           "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0)}
    if full:   # extra security metrics, test set only
        yb, pb = (np.asarray(y_true) != "normal"), (np.asarray(y_pred) != "normal")
        out["detection_rate"] = (yb & pb).sum() / yb.sum()
        out["false_alarm_rate"] = (~yb & pb).sum() / (~yb).sum()
        out["acc_known_attacks"] = accuracy_score(np.asarray(y_true)[seen_mask], np.asarray(y_pred)[seen_mask])
        out["acc_unseen_attacks"] = accuracy_score(np.asarray(y_true)[~seen_mask], np.asarray(y_pred)[~seen_mask])
    return out

X_fit_sm, y_fit_sm = smote(X_fit, y_fit)
X_train_sm, y_train_sm = smote(X_train_sel, y_train.values)
print("Fit set after SMOTE:  ", pd.Series(y_fit_sm).value_counts().reindex(CLASS_ORDER).to_dict())
print("Full train after SMOTE:", pd.Series(y_train_sm).value_counts().reindex(CLASS_ORDER).to_dict())


# ## 4. Baseline: Logistic Regression and Decision Tree  *(from Update II)*

# In[21]:


def evaluate_basic(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p,
            "macro_recall": r, "macro_f1": f}

models = {
    "Logistic Regression (baseline)": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Decision Tree (reference)":      DecisionTreeClassifier(random_state=RANDOM_STATE),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows, preds = [], {}
for name, model in models.items():
    cvs = cross_validate(model, X_train_sel, y_train, cv=cv, n_jobs=-1,
                         scoring={"acc": "accuracy", "f1": "f1_macro"})
    model.fit(X_train_sel, y_train)
    preds[name] = model.predict(X_test_sel)
    t = evaluate_basic(y_test, preds[name])
    rows.append({"model": name,
                 "cv_accuracy": cvs["test_acc"].mean(), "cv_accuracy_std": cvs["test_acc"].std(),
                 "cv_macro_f1": cvs["test_f1"].mean(),
                 **{f"test_{k}": v for k, v in t.items()}})
results = pd.DataFrame(rows).set_index("model").round(4)
baseline_name = "Logistic Regression (baseline)"
lr, pred = models[baseline_name], preds[baseline_name]
results.T


# In[22]:


print("Logistic Regression on KDDTest+\n")
print(classification_report(y_test, pred, labels=CLASS_ORDER, digits=3, zero_division=0))
per_class = pd.DataFrame(classification_report(y_test, pred, labels=CLASS_ORDER,
                         output_dict=True, zero_division=0)).T.loc[CLASS_ORDER].round(3)
per_class_dt = pd.DataFrame(classification_report(y_test, preds["Decision Tree (reference)"], labels=CLASS_ORDER,
                            output_dict=True, zero_division=0)).T.loc[CLASS_ORDER].round(3)
per_class


# In[23]:


cm = confusion_matrix(y_test, pred, labels=CLASS_ORDER)
cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
annot = np.array([[f"{cm_pct[i,j]:.1f}%\n({cm[i,j]:,})" for j in range(5)] for i in range(5)])
plt.figure(figsize=(7.2, 6))
sns.heatmap(cm_pct, annot=annot, fmt="", cmap=sns.light_palette("#12A38A", as_cmap=True), cbar=False,
            xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER, annot_kws={"fontsize": 10},
            linewidths=1, linecolor="white")
plt.xlabel("Predicted class"); plt.ylabel("Actual class")
plt.title("Logistic Regression: confusion matrix (KDDTest+)")
plt.tight_layout(); plt.savefig("figs/fig6_confusion_matrix.png"); plt.show()


# In[24]:


for name, p_ in preds.items():
    yb, pb = (y_test.values != "normal"), (p_ != "normal")
    tp, fn = (yb & pb).sum(), (yb & ~pb).sum(); fp, tn = (~yb & pb).sum(), (~yb & ~pb).sum()
    print(f"{name}")
    print(f"  accuracy on KNOWN attack types:  {accuracy_score(y_test[seen_mask], p_[seen_mask]):.3f}")
    print(f"  accuracy on UNSEEN attack types: {accuracy_score(y_test[~seen_mask], p_[~seen_mask]):.3f}")
    print(f"  attack detection rate: {tp/(tp+fn):.3f}   false alarm rate: {fp/(fp+tn):.3f}")


# In[25]:


sample = test_raw.loc[[0, 1, 2, 3, 5, 7, 9, 10], ["protocol_type","service","src_bytes","label","attack_class"]].copy()
sample["predicted"] = pred[sample.index]
sample["correct"] = np.where(sample.attack_class == sample.predicted, "yes", "no")
sample


# ## 5. Random Forest: tuning on the held-out-attack validation set  *(Connor builds, Jordan tunes)*

# In[26]:


rf_grid = list(ParameterGrid({"max_depth": [None, 20], "min_samples_leaf": [1, 3],
                              "max_features": ["sqrt", 0.3], "class_weight": [None, "balanced"]}))
rf_rows = []
t0 = time.time()
for g in rf_grid:
    m = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=RANDOM_STATE, **g).fit(X_fit, y_fit)
    rf_rows.append({**{k: str(v) for k, v in g.items()}, **{f"val_{k}": v for k, v in evaluate(y_val, m.predict(X_val)).items()}})
rf_tune = pd.DataFrame(rf_rows).sort_values("val_macro_f1", ascending=False).round(4)
rf_tune.to_csv("results/tuning_random_forest.csv", index=False)
print(f"{len(rf_grid)} settings in {time.time()-t0:.0f}s")
rf_best = rf_grid[int(pd.DataFrame(rf_rows)["val_macro_f1"].idxmax())]
print("Best RF settings:", rf_best)
rf_tune.head(8)


# ## 6. XGBoost: tuning  *(Connor builds, Jordan tunes)*

# In[27]:


le = LabelEncoder().fit(CLASS_ORDER)
xgb_grid = [{"max_depth": 4, "learning_rate": 0.1}, {"max_depth": 6, "learning_rate": 0.1},
            {"max_depth": 8, "learning_rate": 0.1}, {"max_depth": 6, "learning_rate": 0.05},
            {"max_depth": 6, "learning_rate": 0.3}]
def fit_xgb(X, y, balanced=True, **p):
    m = XGBClassifier(n_estimators=300, tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE, **p)
    m.fit(X, le.transform(y), sample_weight=compute_sample_weight("balanced", y) if balanced else None)
    return m
xgb_rows = []
t0 = time.time()
for g in xgb_grid:
    m = fit_xgb(X_fit, y_fit, **g)
    xgb_rows.append({**g, "class_weights": "balanced", **{f"val_{k}": v for k, v in evaluate(y_val, le.inverse_transform(m.predict(X_val))).items()}})
best_g = xgb_grid[int(np.argmax([r["val_macro_f1"] for r in xgb_rows]))]
m = fit_xgb(X_fit, y_fit, balanced=False, **best_g)
xgb_rows.append({**best_g, "class_weights": "none", **{f"val_{k}": v for k, v in evaluate(y_val, le.inverse_transform(m.predict(X_val))).items()}})
xgb_tune = pd.DataFrame(xgb_rows).sort_values("val_macro_f1", ascending=False).round(4)
xgb_tune.to_csv("results/tuning_xgboost.csv", index=False)
xgb_best = xgb_tune.iloc[0]
xgb_best = {"max_depth": int(xgb_best.max_depth), "learning_rate": float(xgb_best.learning_rate),
            "balanced": xgb_best.class_weights == "balanced"}
print(f"{len(xgb_rows)} settings in {time.time()-t0:.0f}s  |  best:", xgb_best)
xgb_tune


# ## 7. MLP neural network  *(Connor builds, Jordan tunes)*
# A fully connected feed-forward network (scikit-learn `MLPClassifier`):
# * **Input layer:** 107 features (scaled 0–1)
# * **Hidden layers:** Dense + ReLU (sizes chosen by tuning)
# * **Output layer:** 5 units with **softmax** (one probability per class); loss = cross-entropy
# * **Optimizer:** Adam; mini-batches; L2 penalty `alpha`; **early stopping** on an internal 10% validation split (patience 8 epochs, max 100 epochs)
# 
# **Tuning plan (staged search).** We change one hyperparameter at a time, keep the winner, and move to the next stage. Each setting is trained twice (2 random seeds) and scored on the held-out-attack validation set by macro F1, because single runs are noisy.

# In[28]:


MLP_FIXED = dict(solver="adam", early_stopping=True, validation_fraction=0.1,
                 n_iter_no_change=8, max_iter=100)
# MLPs are trained on integer-coded labels (le: 0=DoS ... 4=normal, same order scikit-learn uses
# internally). Older scikit-learn versions (e.g. Google Colab's) crash during early stopping when
# the labels are strings, so we encode before fit and decode after predict.
def fit_mlp(X, y, seed, **cfg):
    return MLPClassifier(random_state=seed, **MLP_FIXED, **cfg).fit(X, le.transform(y))

def mlp_predict(m, X):
    return le.inverse_transform(m.predict(X))

mlp_cfg = dict(hidden_layer_sizes=(128, 64), activation="relu", learning_rate_init=1e-3,
               batch_size=256, alpha=1e-4)
STAGES = [("hidden_layer_sizes", [(64,), (128, 64), (256, 128), (256, 128, 64)]),
          ("activation", ["relu", "tanh"]),
          ("learning_rate_init", [1e-2, 1e-3, 3e-4]),
          ("batch_size", [64, 256, 1024]),
          ("alpha", [1e-4, 1e-3])]
cache, mlp_rows = {}, []
def score_cfg(cfg, seeds=(0, 1)):
    key = json.dumps(cfg, sort_keys=True, default=str)
    if key not in cache:
        f1s, accs, its = [], [], []
        for s in seeds:
            m = fit_mlp(X_fit_sm, y_fit_sm, s, **cfg)
            e = evaluate(y_val, mlp_predict(m, X_val)); f1s.append(e["macro_f1"]); accs.append(e["accuracy"]); its.append(m.n_iter_)
        cache[key] = (np.mean(f1s), np.std(f1s), np.mean(accs), np.mean(its))
    return cache[key]
t0 = time.time()
for param, values in STAGES:
    results_stage = {}
    for v in values:
        cfg = {**mlp_cfg, param: v}
        f1m, f1s, accm, it = score_cfg(cfg)
        results_stage[v] = f1m
        mlp_rows.append({"stage": param, "value": str(v), "val_macro_f1": f1m, "val_f1_std": f1s,
                         "val_accuracy": accm, "epochs": it})
        print(f"{param:20s} {str(v):16s} val macro F1 = {f1m:.4f} ± {f1s:.4f}   acc = {accm:.4f}   epochs = {it:.0f}", flush=True)
    mlp_cfg[param] = max(results_stage, key=results_stage.get)
    print(f"  -> keep {param} = {mlp_cfg[param]}\n")
mlp_tune = pd.DataFrame(mlp_rows).round(4)
mlp_tune.to_csv("results/tuning_mlp.csv", index=False)
print(f"Staged search finished in {(time.time()-t0)/60:.1f} min")
print("Selected MLP configuration:", mlp_cfg)


# In[29]:


# Imbalance handling check for the selected MLP: no resampling vs SMOTE (same validation set)
imb_rows = []
for name, (Xa, ya) in {"no resampling": (X_fit, y_fit), "SMOTE": (X_fit_sm, y_fit_sm)}.items():
    m = fit_mlp(Xa, ya, 0, **mlp_cfg)
    pv = mlp_predict(m, X_val)
    rec = pd.Series(precision_recall_fscore_support(y_val, pv, labels=CLASS_ORDER, zero_division=0)[1], index=CLASS_ORDER)
    imb_rows.append({"training data": name, **evaluate(y_val, pv), "R2L_recall": rec["R2L"], "U2R_recall": rec["U2R"]})
imbalance_tbl = pd.DataFrame(imb_rows).set_index("training data").round(4)
imbalance_tbl.to_csv("results/imbalance_smote_check.csv")
imbalance_tbl


# In[30]:


# Tuning chart: validation macro F1 for every setting, grouped by stage
fig, axes = plt.subplots(1, len(STAGES), figsize=(15, 3.6), sharey=True)
for ax, (param, values) in zip(axes, STAGES):
    d = mlp_tune[mlp_tune.stage == param]
    chosen = str(mlp_cfg[param])
    cols = ["#6C5CE7" if v == chosen else "#DCD9E8" for v in d.value]
    ax.bar(d.value, d.val_macro_f1, yerr=d.val_f1_std, color=cols, capsize=3)
    ax.set_title(param.replace("_", " ").replace("hidden layer sizes", "hidden layers"), fontsize=11)
    ax.tick_params(axis="x", rotation=30, labelsize=9)
    ax.set_ylim(0.6, 0.85)
axes[0].set_ylabel("Validation macro F1")
plt.suptitle("MLP staged hyperparameter search (purple = kept)", fontweight="bold")
plt.tight_layout(); plt.savefig("figs/fig7_mlp_tuning.png"); plt.show()


# ## 8. Train final models on the full training set
# * Random Forest and XGBoost: best validation settings, class weights as selected.
# * MLP: selected configuration, trained on SMOTE-balanced full training data. Neural networks change with the random starting weights, so we train **5 copies with different seeds** and average their softmax probabilities (the final model). We also report the mean ± std of the 5 single runs.

# In[31]:


final_preds, final_proba, timings = {}, {}, {}
t0 = time.time()
rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE, **rf_best).fit(X_train_sel, y_train)
final_preds["Random Forest"] = rf.predict(X_test_sel); timings["Random Forest"] = time.time() - t0

t0 = time.time()
xgb = fit_xgb(X_train_sel, y_train.values, balanced=xgb_best["balanced"],
              max_depth=xgb_best["max_depth"], learning_rate=xgb_best["learning_rate"])
final_preds["XGBoost"] = le.inverse_transform(xgb.predict(X_test_sel)); timings["XGBoost"] = time.time() - t0

t0 = time.time()
mlps, probs, single = [], [], []
for s in range(5):
    m = fit_mlp(X_train_sm, y_train_sm, s, **mlp_cfg)
    mlps.append(m); pr = m.predict_proba(X_test_sel); probs.append(pr)
    single.append(evaluate(y_test_arr, le.inverse_transform(m.classes_[pr.argmax(1)]), full=True))
timings["MLP ensemble (final)"] = time.time() - t0
mlp_classes = le.inverse_transform(mlps[0].classes_)
final_proba["MLP ensemble (final)"] = np.mean(probs, axis=0)
final_preds["MLP ensemble (final)"] = mlp_classes[final_proba["MLP ensemble (final)"].argmax(1)]
final_preds["MLP (single run)"] = mlp_classes[probs[0].argmax(1)]
seed_tbl = pd.DataFrame(single, index=[f"seed {s}" for s in range(5)])
seed_tbl.loc["mean"] = seed_tbl.mean(); seed_tbl.loc["std"] = seed_tbl.iloc[:5].std()
seed_tbl = seed_tbl.round(4); seed_tbl.to_csv("results/mlp_seed_stability.csv")
print({k: f"{v:.0f}s" for k, v in timings.items()})
seed_tbl[["accuracy", "macro_f1", "detection_rate", "false_alarm_rate"]]


# In[32]:


# MLP architecture and parameter count
m0 = mlps[0]
layer_sizes = [X_train_sel.shape[1], *mlp_cfg["hidden_layer_sizes"], len(mlp_classes)]
n_params = sum(w.size for w in m0.coefs_) + sum(b.size for b in m0.intercepts_)
arch = pd.DataFrame({"layer": ["input"] + [f"hidden {i+1}" for i in range(len(layer_sizes) - 2)] + ["output"],
                     "units": layer_sizes,
                     "activation": ["-"] + [mlp_cfg["activation"]] * (len(layer_sizes) - 2) + [m0.out_activation_]})
arch.to_csv("results/mlp_architecture.csv", index=False)
print("Trainable parameters:", n_params)
print("Epochs run per seed:", [m.n_iter_ for m in mlps])
arch


# In[33]:


# Training curves for seed 0: cross-entropy loss and internal validation accuracy per epoch
fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(range(1, len(m0.loss_curve_) + 1), m0.loss_curve_, color="#6C5CE7", lw=2, label="training loss")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-entropy loss", color="#6C5CE7")
ax2 = ax1.twinx(); ax2.spines["right"].set_visible(True)
ax2.plot(range(1, len(m0.validation_scores_) + 1), m0.validation_scores_, color="#E0475B", lw=2, label="validation accuracy")
ax2.set_ylabel("Internal validation accuracy", color="#E0475B")
best_ep = int(np.argmax(m0.validation_scores_)) + 1
ax2.axvline(best_ep, color="#9A94B5", ls="--", lw=1); ax2.text(best_ep + .3, min(m0.validation_scores_), f"best epoch {best_ep}", fontsize=9, color="#6E6A85")
plt.title("MLP training curve (early stopping)")
plt.tight_layout(); plt.savefig("figs/fig8_mlp_training_curve.png"); plt.show()
pd.DataFrame({"epoch": range(1, len(m0.loss_curve_) + 1), "train_loss": m0.loss_curve_,
              "val_accuracy": m0.validation_scores_}).round(5).to_csv("results/mlp_training_curve.csv", index=False)


# ## 9. Final comparison on KDDTest+  *(Jordan)*

# In[34]:


all_preds = {"Logistic Regression": preds["Logistic Regression (baseline)"],
             "Decision Tree": preds["Decision Tree (reference)"], **final_preds}
order = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost", "MLP (single run)", "MLP ensemble (final)"]
comparison = pd.DataFrame({k: evaluate(y_test_arr, all_preds[k], full=True) for k in order}).T.round(4)
comparison.to_csv("results/final_model_comparison.csv")
comparison


# In[35]:


recall_tbl = pd.DataFrame({k: precision_recall_fscore_support(y_test_arr, all_preds[k], labels=CLASS_ORDER, zero_division=0)[1]
                           for k in order}, index=CLASS_ORDER).T.round(4)
recall_tbl.to_csv("results/recall_by_class_all_models.csv")
final_name = "MLP ensemble (final)"
final_report = pd.DataFrame(classification_report(y_test_arr, all_preds[final_name], labels=CLASS_ORDER,
                            output_dict=True, zero_division=0)).T.round(4)
final_report.to_csv("results/final_classification_report.csv")
print(classification_report(y_test_arr, all_preds[final_name], labels=CLASS_ORDER, digits=3, zero_division=0))
recall_tbl


# In[36]:


# Chart: accuracy and macro F1 by model
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(order)); w = 0.38
b1 = ax.bar(x - w/2, comparison.accuracy, w, color="#DCD9E8", label="Accuracy")
b2 = ax.bar(x + w/2, comparison.macro_f1, w, color=[MODEL_COLORS[k] for k in order], label="Macro F1")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + .01, f"{b.get_height():.3f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels([o.replace(" (", "\n(") for o in order], fontsize=9.5)
ax.set_ylim(0, 1); ax.set_ylabel("Score on KDDTest+"); ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title("Model comparison on the official test set")
plt.tight_layout(); plt.savefig("figs/fig9_model_comparison.png"); plt.show()


# In[37]:


# Confusion matrix of the final model
cmf = confusion_matrix(y_test_arr, all_preds[final_name], labels=CLASS_ORDER)
cmf_pct = cmf / cmf.sum(axis=1, keepdims=True) * 100
annot = np.array([[f"{cmf_pct[i,j]:.1f}%\n({cmf[i,j]:,})" for j in range(5)] for i in range(5)])
plt.figure(figsize=(7.2, 6))
sns.heatmap(cmf_pct, annot=annot, fmt="", cmap=sns.light_palette("#6C5CE7", as_cmap=True), cbar=False,
            xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER, annot_kws={"fontsize": 10}, linewidths=1, linecolor="white")
plt.xlabel("Predicted class"); plt.ylabel("Actual class")
plt.title("Final MLP ensemble: confusion matrix (KDDTest+)")
plt.tight_layout(); plt.savefig("figs/fig10_confusion_matrix_final.png"); plt.show()
pd.DataFrame(cmf, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv("results/confusion_matrix_final.csv")


# In[38]:


# Recall heatmap: every model x every class
plt.figure(figsize=(8, 4.2))
sns.heatmap(recall_tbl * 100, annot=True, fmt=".1f", cmap=sns.light_palette("#6C5CE7", as_cmap=True),
            cbar_kws={"label": "Recall (%)"}, linewidths=1, linecolor="white", vmin=0, vmax=100)
plt.title("Recall by class on KDDTest+ (%)"); plt.ylabel(""); plt.xlabel("")
plt.tight_layout(); plt.savefig("figs/fig11_recall_heatmap.png"); plt.show()


# ## 10. Stretch goal: Isolation Forest safety net for unseen attacks  *(Jordan)*

# In[39]:


# Trained ONLY on normal training traffic; it flags anything that looks unusual.
# contamination=0.05 means we allow it to flag the 5% most unusual normal training rows.
iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=RANDOM_STATE, n_jobs=-1)
iso.fit(X_train_sel[y_train.values == "normal"])
iso_flag = iso.predict(X_test_sel) == -1
mlp_flag = all_preds[final_name] != "normal"
hybrid_flag = mlp_flag | iso_flag
yb = y_test_arr != "normal"
rows = []
for name, f in {"Isolation Forest alone": iso_flag, "MLP ensemble alone": mlp_flag,
                "MLP + Isolation Forest (hybrid)": hybrid_flag}.items():
    rows.append({"system": name, "detection_rate": f[yb].mean(), "false_alarm_rate": f[~yb].mean(),
                 "detection_known_attacks": f[yb & seen_mask].mean(), "detection_unseen_attacks": f[yb & ~seen_mask].mean()})
hybrid_tbl = pd.DataFrame(rows).set_index("system").round(4)
hybrid_tbl.to_csv("results/isolation_forest_hybrid.csv")
hybrid_tbl


# ## 11. Testing outputs: sample predictions from the final model  *(Jordan)*

# In[40]:


proba = final_proba[final_name]
picks = []
for lbl in ["neptune", "normal", "satan", "smurf", "guess_passwd", "warezmaster", "buffer_overflow", "mscan", "snmpgetattack", "apache2"]:
    picks.append(int(np.where(test_raw.label.values == lbl)[0][0]))
sample = test_raw.loc[picks, ["protocol_type", "service", "src_bytes", "label", "attack_class"]].copy()
sample["seen_in_training"] = np.where(seen_mask[picks], "yes", "no")
sample["predicted"] = all_preds[final_name][picks]
sample["confidence"] = (proba[picks].max(1) * 100).round(1)
sample["IF_flag"] = np.where(iso_flag[picks], "anomaly", "-")
sample["correct"] = np.where(sample.attack_class == sample.predicted, "yes", "no")
sample.to_csv("results/sample_predictions.csv")
sample


# In[41]:


# Error analysis: where do missed attacks go, known vs unseen?
ka = pd.DataFrame({k: [accuracy_score(y_test_arr[seen_mask], all_preds[k][seen_mask]),
                       accuracy_score(y_test_arr[~seen_mask], all_preds[k][~seen_mask])] for k in order},
                  index=["known attack types + normal", "17 unseen attack types"]).T
fig, ax = plt.subplots(figsize=(9, 3.8))
ka.plot(kind="bar", ax=ax, color=["#6C5CE7", "#E0475B"], width=0.75)
ax.set_xticklabels([o.replace(" (", "\n(") for o in order], rotation=0, fontsize=9)
ax.set_ylim(0, 1); ax.set_ylabel("Accuracy"); ax.legend(frameon=False, loc="upper left")
for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=8)
ax.set_title("Accuracy on attack types seen vs never seen in training")
plt.tight_layout(); plt.savefig("figs/fig12_known_vs_unseen.png"); plt.show()
ka.round(4).to_csv("results/known_vs_unseen_accuracy.csv")


# In[42]:


# Save every key number for the slides and the results document
summary_out = {
    "mlp_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in mlp_cfg.items()},
    "mlp_fixed": MLP_FIXED, "mlp_params": int(n_params), "mlp_epochs": [int(m.n_iter_) for m in mlps],
    "rf_best": {k: str(v) for k, v in rf_best.items()}, "xgb_best": xgb_best,
    "feature_count": int(X_train_sel.shape[1]), "timings_sec": {k: round(v, 1) for k, v in timings.items()},
    "smote_target": SMOTE_TARGET, "holdout_attacks": HOLDOUT_ATTACKS,
    "comparison": comparison.to_dict(orient="index"), "recall": recall_tbl.to_dict(orient="index"),
    "hybrid": hybrid_tbl.to_dict(orient="index"), "seed_stability": seed_tbl.to_dict(orient="index"),
    "baseline_cv": results.to_dict(orient="index"),
}
json.dump(summary_out, open("results/summary.json", "w"), indent=2, default=str)
results.to_csv("results/baseline_results.csv"); dist.to_csv("results/class_distribution.csv")
summary.to_csv("results/summary_statistics.csv")
print("Done. Figures in figs/, tables in results/")

