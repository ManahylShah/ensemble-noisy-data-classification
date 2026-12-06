# ensemble-noisy-data-classification

# Multi-Model Ensemble for Noisy Data Classification

Complex Computing Problem (CLO 2): a complete machine learning pipeline that handles a noisy real-world dataset, trains three supervised models, improves them with ensemble methods, and analyzes overfitting.

**Dataset:** Titanic (891 passengers, predict `survived`)
**Notebook:** [`Complex_Computing_Problem_Ensemble.ipynb`](Complex_Computing_Problem_Ensemble.ipynb)

---

## Results at a glance

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Decision Tree (tuned) | 0.777 | 0.809 | 0.551 | 0.655 |
| Naive Bayes (tuned) | 0.749 | 0.658 | 0.725 | 0.690 |
| SVM (tuned) | 0.799 | 0.851 | 0.580 | 0.690 |
| **Bagging (Trees)** | **0.804** | 0.827 | 0.623 | **0.711** |
| AdaBoost | 0.782 | 0.742 | 0.667 | 0.702 |

**Best model: Bagging**, with the highest accuracy and F1 on the unseen test set.

![Model comparison](images/model_comparison.png)

---

## Project structure

```
.
├── Complex_Computing_Problem_Ensemble.ipynb   # full code, outputs and plots
├── README.md
└── images/                                    # plots used in this README
```

## How to run

```bash
pip install numpy pandas seaborn matplotlib scikit-learn jupyter
jupyter notebook Complex_Computing_Problem_Ensemble.ipynb
```

The dataset loads automatically through `seaborn.load_dataset("titanic")`, so an internet connection is needed on first run.

---

## Pipeline

### 1. Data preprocessing

**Imports and seed**

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import seaborn as sns, matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, ConfusionMatrixDisplay)

RS = 42  # random seed for reproducibility
```

**Load and inspect**

```python
df = sns.load_dataset("titanic")
print(df.shape)
missing = df.isnull().sum()
print(missing[missing > 0])
```

Output:

```
(891, 15)
age            177
embarked         2
deck           688
embark_town      2
dtype: int64
```

`age` is about 20% missing, `deck` is about 77% missing, and `embarked` has 2 missing values.

**Handle missing values**

```python
# 'deck' is ~77% empty -> drop it. Other columns duplicate information.
df = df.drop(columns=["deck", "alive", "who", "adult_male", "class", "embark_town", "alone"])

df["age"] = df["age"].fillna(df["age"].median())                  # numeric -> median
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])  # categorical -> mode
print("Missing values left:", df.isnull().sum().sum())
```

Output:

```
Missing values left: 0
```

**Handle outliers (IQR method with clipping)**

```python
def clip_iqr(s):
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    return s.clip(q1 - 1.5*iqr, q3 + 1.5*iqr)

for col in ["fare", "age"]:
    df[col] = clip_iqr(df[col])
```

![Fare outliers before and after clipping](images/fare_outliers.png)

Clipping keeps all 891 rows while limiting the effect of extreme fares.

**Encode categorical features**

```python
df = pd.get_dummies(df, columns=["sex", "embarked"], drop_first=True, dtype=int)
X, y = df.drop(columns="survived"), df["survived"]
print(X.columns.tolist())
```

Output:

```
['pclass', 'age', 'sibsp', 'parch', 'fare', 'sex_male', 'embarked_Q', 'embarked_S']
```

**Feature selection (correlation and SelectKBest)**

```python
plt.figure(figsize=(7, 5))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.show()

sel = SelectKBest(f_classif, k="all").fit(X, y)
scores = pd.Series(sel.scores_, index=X.columns).sort_values(ascending=False)
print(scores.round(1))

top = scores.index[:6].tolist()
print("Selected features:", top)
X = X[top]
```

Output:

```
sex_male      372.4
pclass        115.0
fare           99.6
embarked_S     20.4
parch           6.0
age             3.3
sibsp           1.1
embarked_Q      0.0

Selected features: ['sex_male', 'pclass', 'fare', 'embarked_S', 'parch', 'age']
```

![Correlation heatmap](images/correlation_heatmap.png)

`sex_male`, `pclass` and `fare` are the strongest signals. The two weakest features (`sibsp`, `embarked_Q`) are dropped to reduce noise.

**Train/test split and normalization**

The scaler is placed inside each pipeline, so it is fitted only on training data. This avoids data leakage.

```python
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RS, stratify=y)
print(Xtr.shape, Xte.shape)
```

Output:

```
(712, 6) (179, 6)
```

---

### 2. Model development (3 supervised models)

```python
models = {
    "Decision Tree": make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=RS)),
    "Naive Bayes":   make_pipeline(StandardScaler(), GaussianNB()),
    "SVM":           make_pipeline(StandardScaler(), SVC(probability=True, random_state=RS)),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)

for name, m in models.items():
    s = cross_val_score(m, Xtr, ytr, cv=cv, scoring="accuracy")
    print(f"{name:14s} CV accuracy: {s.mean():.3f} (+/- {s.std():.3f})")
```

Output:

```
Decision Tree  CV accuracy: 0.781 (+/- 0.006)
Naive Bayes    CV accuracy: 0.763 (+/- 0.027)
SVM            CV accuracy: 0.823 (+/- 0.024)
```

5-fold stratified cross-validation gives a more honest estimate than one train/test split.

---

### 3. Model optimization and ensemble

**Hyperparameter tuning with Grid Search**

```python
from sklearn.model_selection import GridSearchCV

grids = {
    "Decision Tree": (models["Decision Tree"], {"decisiontreeclassifier__max_depth": [3, 4, 5, 6, 8, None],
                                                 "decisiontreeclassifier__min_samples_leaf": [1, 5, 10]}),
    "Naive Bayes":   (models["Naive Bayes"],   {"gaussiannb__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]}),
    "SVM":           (models["SVM"],           {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.1, 0.01]}),
}
tuned = {}
for name, (pipe, grid) in grids.items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy").fit(Xtr, ytr)
    tuned[name] = gs.best_estimator_
    print(f"{name:14s} best CV acc = {gs.best_score_:.3f} | {gs.best_params_}")
```

Output:

```
Decision Tree  best CV acc = 0.815 | {'decisiontreeclassifier__max_depth': 4, 'decisiontreeclassifier__min_samples_leaf': 5}
Naive Bayes    best CV acc = 0.764 | {'gaussiannb__var_smoothing': 0.001}
SVM            best CV acc = 0.823 | {'svc__C': 1, 'svc__gamma': 'scale'}
```

**Ensemble methods**

```python
bagging = make_pipeline(StandardScaler(),
    BaggingClassifier(DecisionTreeClassifier(max_depth=5), n_estimators=100, random_state=RS))
boosting = make_pipeline(StandardScaler(),
    AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=100, learning_rate=0.5, random_state=RS))

tuned["Bagging (Trees)"] = bagging
tuned["AdaBoost"] = boosting

for name in ["Bagging (Trees)", "AdaBoost"]:
    s = cross_val_score(tuned[name], Xtr, ytr, cv=cv)
    print(f"{name:16s} CV accuracy: {s.mean():.3f} (+/- {s.std():.3f})")
```

Output:

```
Bagging (Trees)  CV accuracy: 0.815 (+/- 0.012)
AdaBoost         CV accuracy: 0.802 (+/- 0.023)
```

**Why these ensembles?**

- **Bagging** trains many trees on random bootstrap samples and averages their votes. This **reduces variance**, which suits noisy data because single trees tend to memorize noise.
- **Boosting (AdaBoost)** trains weak learners one after another, each focusing on the previous mistakes. This **reduces bias**, but it can chase noisy labels.

---

### 4. Performance analysis

**Metrics on the unseen test set**

```python
rows, fitted = [], {}
for name, m in tuned.items():
    m.fit(Xtr, ytr); fitted[name] = m
    p = m.predict(Xte)
    rows.append({"Model": name,
                 "Accuracy": accuracy_score(yte, p),
                 "Precision": precision_score(yte, p),
                 "Recall": recall_score(yte, p),
                 "F1": f1_score(yte, p)})
results = pd.DataFrame(rows).set_index("Model").round(3)
print(results)
```

Output:

```
                 Accuracy  Precision  Recall     F1
Model                                              
Decision Tree       0.777      0.809   0.551  0.655
Naive Bayes         0.749      0.658   0.725  0.690
SVM                 0.799      0.851   0.580  0.690
Bagging (Trees)     0.804      0.827   0.623  0.711
AdaBoost            0.782      0.742   0.667  0.702
```

**Confusion matrices**

```python
fig, axes = plt.subplots(1, 5, figsize=(20, 3.5))
for ax, (name, m) in zip(axes, fitted.items()):
    ConfusionMatrixDisplay.from_estimator(m, Xte, yte, ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name)
plt.tight_layout(); plt.show()
```

![Confusion matrices](images/confusion_matrices.png)

**Detailed report for the best model (Bagging)**

```python
best = results["F1"].idxmax()
print("Best model by F1:", best)
print(classification_report(yte, fitted[best].predict(Xte), target_names=["Died", "Survived"]))
```

Output:

```
Best model by F1: Bagging (Trees)
              precision    recall  f1-score   support

        Died       0.80      0.92      0.85       110
    Survived       0.83      0.62      0.71        69

    accuracy                           0.80       179
   macro avg       0.81      0.77      0.78       179
weighted avg       0.81      0.80      0.80       179
```

**Observations**

- Bagging gave the best accuracy and F1. SVM had the highest precision.
- Naive Bayes had the best recall, so it finds the most survivors, but it makes more false alarms.
- All models are better at predicting "Died" than "Survived", because the data has more passengers who died.

---

### 5. Overfitting, pruning and regularization

**Overfitting** means the model memorizes training data (including noise) and fails on new data. The signature is high train accuracy with much lower test accuracy.

```python
# An unrestricted decision tree is the classic overfitter
full = DecisionTreeClassifier(random_state=RS).fit(Xtr, ytr)
print(f"Unpruned tree  -> train: {full.score(Xtr, ytr):.3f} | test: {full.score(Xte, yte):.3f} | depth: {full.get_depth()}")

# Pruning: limit depth and leaf size
pruned = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=RS).fit(Xtr, ytr)
print(f"Pruned tree    -> train: {pruned.score(Xtr, ytr):.3f} | test: {pruned.score(Xte, yte):.3f} | depth: {pruned.get_depth()}")
```

Output:

```
Unpruned tree  -> train: 0.980 | test: 0.816 | depth: 23
Pruned tree    -> train: 0.831 | test: 0.777 | depth: 4
```

![Overfitting as tree depth grows](images/overfitting_depth.png)

**Regularization in SVM (parameter C)**

```python
for C in [0.01, 0.1, 1, 10, 100, 1000]:
    m = make_pipeline(StandardScaler(), SVC(C=C)).fit(Xtr, ytr)
    print(f"SVM C={C:<6} train: {m.score(Xtr, ytr):.3f} | test: {m.score(Xte, yte):.3f}")
```

Output:

```
SVM C=0.01   train: 0.617 | test: 0.615
SVM C=0.1    train: 0.805 | test: 0.788
SVM C=1      train: 0.834 | test: 0.799
SVM C=10     train: 0.854 | test: 0.777
SVM C=100    train: 0.875 | test: 0.777
SVM C=1000   train: 0.889 | test: 0.749
```

**Explanation**

- The unpruned tree reaches 98% train accuracy at depth 23 but only 82% on test data. That 16-point gap means it memorized noise.
- **Pruning** (`max_depth`, `min_samples_leaf`) forces a simpler tree of depth 4. The gap shrinks to about 5 points, so the model is more stable. Test accuracy on a small split (179 rows) can move either way, so the real benefit is the smaller gap and lower variance.
- **Regularization** in SVM works the same way. As `C` grows, train accuracy keeps rising (0.834 to 0.889) while test accuracy falls (0.799 to 0.749). The best balance is at `C = 1`.
- **Ensembles** such as bagging also fight overfitting by averaging many models, so the noise one tree fits is cancelled out by the others.

---

## Conclusion

- Preprocessing (imputation, outlier clipping, scaling, feature selection) was essential for handling noisy data.
- Bagging gave the best overall result (accuracy 0.804, F1 0.711), followed by AdaBoost and SVM.
- Overfitting was controlled through pruning, regularization (`C`), cross-validation and ensembling.
- Possible future work: try Random Forest and Gradient Boosting, handle class imbalance (for example with SMOTE), and test on the Bank Marketing dataset.

## Tools used

Python, pandas, NumPy, scikit-learn, seaborn, matplotlib, Jupyter Notebook
