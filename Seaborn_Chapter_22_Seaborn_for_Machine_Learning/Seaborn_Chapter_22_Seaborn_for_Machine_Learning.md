# Chapter 22: Seaborn for Machine Learning

## Chapter promise

Use Seaborn as a diagnostic and communication layer throughout a machine-learning workflow from target inspection and feature screening to split validation, error analysis, and model interpretation without confusing exploratory plots with model evaluation.

## Learning Objectives
- Connect EDA to supervised-learning problem formulation and define the prediction unit, target, horizon, and deployment context.
- Use Seaborn to inspect target balance, feature distributions, feature-target relationships, interactions, and potential redundancy.
- Detect data-quality problems, leakage, class imbalance, and train/test distribution mismatch before fitting a model.
- Visualize classification and regression errors using confusion matrices, residuals, calibration, and subgroup diagnostics.
- Use plots to support feature engineering and model interpretation without treating association as causation.
- Build a reproducible diagnostic workflow and communicate model limitations.

## 1. Where Seaborn Fits in an ML Workflow
Seaborn is a statistical visualization library built on Matplotlib. It does not train machine-learning models. Its role is to make data structure, model behavior, and diagnostic evidence easier to inspect.

| ML stage | Questions | Useful Seaborn views |
|---|---|---|
| Problem formulation | What is predicted, for whom, and when? | Target counts, time plots |
| Data audit | Are values valid and representative? | Histograms, count plots, boxplots |
| Feature screening | Which variables may contain signal or redundancy? | KDE, scatter, heatmap, facets |
| Split validation | Do train and test represent comparable populations? | Overlaid distributions, count plots |
| Model diagnostics | Where does the model fail? | Confusion matrix heatmap, residual plots |
| Interpretation | How does behavior vary by feature or segment? | Facets, boxplots, response plots |
| Communication | What evidence supports the conclusions? | Focused, annotated figures |

A visually strong relationship is not proof of predictive usefulness. A feature must be available at prediction time, add value under a valid evaluation design, and generalize beyond the sample.

## 2. Define the ML Problem Before Plotting
For every supervised-learning task, specify the prediction unit, target, prediction timestamp, outcome horizon, eligible population, and deployment action. A customer-level dataset with one row per customer is not interchangeable with a transaction-level dataset containing many rows per customer.

This chapter uses a synthetic customer-exit dataset with `Exited` as a binary target (`0 = stayed`, `1 = exited`). The data is illustrative, not empirical business evidence.

| Column | Role | Notes |
|---|---|---|
| `CustomerId` | Identifier | Join key; not automatically a model feature |
| `Tenure` | Numeric feature | Months with the service |
| `MonthlyCharges` | Numeric feature | Current monthly charge |
| `TotalCharges` | Numeric feature | Accumulated charge; depends on tenure |
| `Contract` | Categorical feature | Contract category |
| `PaymentMethod` | Categorical feature | Payment method |
| `InternetService` | Categorical feature | Service category |
| `Exited` | Binary target | Outcome label |

## 3. Reproducible Setup and Data Audit
```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve,
    precision_recall_curve, roc_auc_score, average_precision_score
)

sns.set_theme(style="whitegrid", context="notebook")
df = pd.read_csv("customers.csv")
```

Inspect structure and quality before modeling:
```python
print("Shape:", df.shape)
df.info()
display(df.head())
display(df.describe(include="all").T)

audit = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing_count": df.isna().sum(),
    "missing_fraction": df.isna().mean(),
    "unique": df.nunique(dropna=True)
})
display(audit.sort_values("missing_fraction", ascending=False))
print("Duplicate rows:", df.duplicated().sum())
if "CustomerId" in df:
    print("Duplicate IDs:", df["CustomerId"].duplicated().sum())
assert df["Exited"].dropna().isin([0, 1]).all()
```
Keep an untouched raw copy. Do not silently drop duplicates, coerce categories, or impute missing values before understanding what they represent.

## 4. Target Analysis and Class Imbalance
Inspect both absolute class counts and class prevalence:
```python
counts = df["Exited"].value_counts().sort_index()
rates = df["Exited"].value_counts(normalize=True).sort_index()
display(pd.concat([counts.rename("count"), rates.rename("fraction")], axis=1))
sns.countplot(data=df, x="Exited", color="#4C78A8")
plt.title("Target class balance")
plt.xlabel("Exited (0 = stayed, 1 = exited)")
plt.tight_layout()
```
![Target class balance](Seaborn_Chapter_22_Assets/ml_target_class_balance.png)

Class imbalance makes accuracy potentially misleading. A majority-class classifier can achieve high accuracy while detecting almost none of the positive cases. Do not automatically rebalance: establish natural prevalence, error costs, evaluation objective, and whether any resampling or class weighting is justified. Apply resampling only within training folds.

## 5. Feature Distributions by Target
Compare conditional distributions of important numeric features:
```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col in zip(axes, ["Tenure", "MonthlyCharges"]):
    sns.histplot(data=df, x=col, hue="Exited", stat="density",
                 common_norm=False, kde=True, element="step",
                 fill=False, ax=ax)
    ax.set_title(f"{col} by target")
plt.tight_layout()
```
![Feature distributions by target](Seaborn_Chapter_22_Assets/ml_feature_distributions_by_target.png)

Ask whether there is a location shift, overlap, long tails, multiple modes, small-group effects, or differences in population composition. A feature with visibly different class-conditional distributions may be useful, but this is only a screening signal; validate it with a leakage-safe model and held-out data.

## 6. Feature–Target and Feature–Feature Relationships
### 6.1 Numeric features and correlation
```python
numeric = ["Tenure", "MonthlyCharges", "TotalCharges", "Exited"]
corr = df[numeric].corr(method="spearman")
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0)
plt.title("Spearman association screening")
plt.tight_layout()
```
![Feature correlation heatmap](Seaborn_Chapter_22_Assets/ml_feature_correlation_heatmap.png)

Correlation can screen for redundancy and monotonic relationships. It does not capture every nonlinear dependency or establish causality. Correlated predictors can still be useful depending on the estimator and regularization.

### 6.2 Categorical features and target rates
For a binary target, the mean within a category is the observed positive-class rate:
```python
contract_rate = (
    df.groupby("Contract", observed=True)["Exited"]
      .agg(exit_rate="mean", sample_size="size")
      .sort_values("exit_rate", ascending=False)
)
display(contract_rate)
sns.barplot(data=df, x="Contract", y="Exited", estimator="mean",
            errorbar=("ci", 95), color="#F58518")
plt.ylabel("Observed exit rate")
plt.title("Exit rate by contract")
plt.xticks(rotation=15)
plt.tight_layout()
```
![Categorical feature target rates](Seaborn_Chapter_22_Assets/ml_categorical_target_rate.png)

Show group sample sizes when categories are rare. A high estimated rate from a tiny subgroup may be unstable.

### 6.3 Feature-space plots
```python
sns.scatterplot(
    data=df.sample(min(900, len(df)), random_state=17),
    x="Tenure", y="MonthlyCharges", hue="Exited", alpha=.55
)
plt.title("Feature space colored by target")
plt.tight_layout()
```
![Feature space scatter](Seaborn_Chapter_22_Assets/ml_feature_space_scatter.png)

A two-dimensional view cannot represent the complete feature space. Apparent separation may disappear after conditioning on another variable.

## 7. Interactions and Segment Diagnostics
A global relationship can hide segment-specific patterns:
```python
sns.relplot(
    data=df.sample(min(900, len(df)), random_state=17),
    x="Tenure", y="MonthlyCharges", hue="Exited",
    col="Contract", kind="scatter", alpha=.6, height=3.5
)
```
Investigate whether relationships change across segments, whether a feature is predictive only in one group, and whether subgroup sample sizes are sufficient. Searching many subgroups until one looks exceptional creates multiple-comparisons risk.

## 8. Train/Test Split: Check the Split, Not Just the Model
For an ordinary IID classification task, stratification helps preserve class proportions:
```python
X = df.drop(columns=["Exited", "CustomerId"])
y = df["Exited"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
```
For time-dependent or entity-repeated data, random splitting may be invalid. Use chronological or group-aware splitting when required by deployment.

### 8.1 Compare train and test feature distributions
```python
split_view = pd.concat([
    X_train.assign(Split="Train"),
    X_test.assign(Split="Test")
], ignore_index=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col in zip(axes, ["Tenure", "MonthlyCharges"]):
    sns.histplot(data=split_view, x=col, hue="Split",
                 stat="density", common_norm=False,
                 element="step", fill=False, ax=ax)
plt.tight_layout()
```
![Train test feature distributions](Seaborn_Chapter_22_Assets/ml_train_test_distribution_check.png)

Large differences may indicate a split problem, temporal drift, group leakage, or a genuinely different test population. Do not change random seeds repeatedly until plots look favorable; choose a strategy that matches deployment.

## 9. Leakage and Preprocessing Boundaries
Leakage occurs when information unavailable at prediction time influences training or evaluation. Common sources include post-outcome fields, future aggregates, duplicates or related entities crossing splits, preprocessing fitted on the full dataset, unsafe target encoding, and target-derived columns.

Fit imputation, scaling, encoding, feature selection, and resampling using training data only. A scikit-learn `Pipeline` and `ColumnTransformer` help enforce this boundary.

## 10. A Baseline Classification Pipeline
This example demonstrates a simple logistic-regression baseline, not a final model-selection recipe:
```python
numeric_features = X_train.select_dtypes(include="number").columns.tolist()
categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])
model = Pipeline([
    ("preprocess", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_score = model.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_score))
print("Average precision:", average_precision_score(y_test, y_score))
```
Preprocessing is fitted inside the pipeline, preventing the imputer, scaler, and encoder from learning from test data.

## 11. Visualizing Classification Errors
### 11.1 Confusion matrix
```python
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.title("Confusion matrix")
plt.tight_layout()
```
True negatives and true positives are correct classifications; false positives and false negatives are errors. Also examine precision, recall, F1, specificity, and precision–recall curves. Choose metrics based on error costs and operational constraints.

### 11.2 Threshold is a decision rule
The default threshold of 0.5 is not universally optimal. Changing it changes predicted labels, precision, recall, and the confusion matrix. Select a threshold using validation data and a documented cost or capacity criterion, never by tuning on the final test set.

## 12. ROC, Precision–Recall, and Calibration
Seaborn can style metric data calculated by scikit-learn:
```python
fpr, tpr, _ = roc_curve(y_test, y_score)
precision, recall, _ = precision_recall_curve(y_test, y_score)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.lineplot(x=fpr, y=tpr, ax=axes[0])
axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
sns.lineplot(x=recall, y=precision, ax=axes[1])
axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve")
plt.tight_layout()
```
ROC-AUC measures ranking across thresholds. Average precision summarizes the precision–recall curve and is often informative when the positive class is rare. Neither guarantees useful probability estimates.

Calibration asks whether predicted probabilities match observed frequencies. Among cases assigned probability near 0.7, roughly 70% should experience the event in a well-calibrated model. Inspect calibration curves and proper scoring rules such as Brier score on data not used to fit the model.

## 13. Regression Diagnostics with Seaborn
For regression, compare actual and predicted values and inspect residuals:
```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

# y_reg and y_pred_reg are actual and predicted values for a regression task.
residuals = np.asarray(y_reg) - np.asarray(y_pred_reg)
sns.scatterplot(x=y_pred_reg, y=residuals, alpha=.6)
plt.axhline(0, color="black", linestyle="--")
plt.xlabel("Predicted value")
plt.ylabel("Residual (actual - predicted)")
plt.title("Residuals versus predictions")
plt.tight_layout()
print("MAE:", mean_absolute_error(y_reg, y_pred_reg))
print("RMSE:", mean_squared_error(y_reg, y_pred_reg) ** 0.5)
```
Look for curvature, changing variance, clusters, and systematic bias. Random-looking residuals are reassuring but do not prove the model is correct.

## 14. Model Interpretation: What Plots Can and Cannot Say
Useful visualization approaches include coefficient plots for linear models, permutation-importance plots on held-out data, partial-dependence or accumulated-local-effects plots, SHAP summary and dependence plots, and subgroup error/calibration views.

Feature importance is model-dependent and does not establish a causal effect. Correlated features can divide or distort importance. Assess subgroup performance, representativeness, uncertainty, and potential harm for consequential applications.

## 15. Common ML Visualization Mistakes
| Mistake | Why it fails | Better approach |
|---|---|---|
| Treating target correlation as feature value | Correlation is incomplete and can be confounded | Validate in a leakage-safe model |
| Comparing counts across unequal groups | Counts hide differences in group size | Compare within-group rates |
| Resampling before splitting | Synthetic or duplicated points can leak | Resample training folds only |
| Fitting preprocessing on all rows | Test information influences training | Use pipelines |
| Using accuracy alone on imbalanced data | Majority prediction can look strong | Use class-aware metrics |
| Tuning threshold on test data | Test set becomes part of model selection | Tune on validation data |
| Random split for temporal prediction | Future information may leak backward | Use chronological evaluation |
| Interpreting importance causally | Predictive association is not intervention effect | Use causal design for causal questions |
| Plotting every feature pair | Creates clutter and false discoveries | Select plots from hypotheses |

## 16. Practical Exercises
1. Define the prediction unit, target, prediction timestamp, and outcome horizon.
2. Create a target balance plot with counts and percentages.
3. Explain why accuracy can mislead on an imbalanced target.
4. Plot numeric feature distributions by target and identify overlap.
5. Compare class-conditional medians and quantiles.
6. Calculate target rates by category and include group sizes.
7. Compare Pearson and Spearman correlation matrices.
8. Identify a nonlinear pattern that a correlation matrix misses.
9. Use facets to inspect whether a relationship differs by segment.
10. Identify identifier columns and justify their treatment.
11. Create a leakage checklist for candidate features.
12. Compare stratified and unstratified splits for target prevalence.
13. Compare train/test feature distributions and explain differences.
14. Build a preprocessing pipeline with numeric and categorical branches.
15. Plot a confusion matrix and calculate precision and recall.
16. Explain how thresholds change false positives and false negatives.
17. Plot ROC and precision–recall curves and compare interpretation.
18. Create a calibration plot and explain poor calibration.
19. For regression, plot residuals versus predictions.
20. Compare model errors across at least three meaningful subgroups.
21. Investigate whether a high-importance feature is redundant.
22. Re-run with a chronological split where appropriate.
23. Write a model-diagnostic report with limitations and next steps.

## 17. Mini-Project: Customer Exit Prediction Diagnostics
**Objective:** Prepare a leakage-safe baseline classification workflow and a visual diagnostic report.

Tasks:
1. Define the customer-level prediction task and prediction timestamp.
2. Audit target values, keys, missingness, category domains, and duplicates.
3. Visualize class prevalence and class-conditional distributions.
4. Compare numeric and categorical features against the target using correct denominators.
5. Investigate feature redundancy and segment-specific relationships.
6. Create a split appropriate to deployment; justify stratified, group, or chronological splitting.
7. Fit preprocessing and a baseline classifier inside a pipeline.
8. Evaluate with a confusion matrix, precision, recall, F1, ROC-AUC, and average precision.
9. Inspect threshold trade-offs and calibration using validation data.
10. Report subgroup errors, leakage risks, limitations, and recommended experiments.

Deliverables: reproducible notebook/script, data-quality and leakage audit, six or more labeled plots, baseline evaluation report, subgroup error analysis, and next-iteration recommendation.

| Evaluation criterion | Weight |
|---|---:|
| Problem definition and data audit | 15% |
| Feature and target diagnostics | 20% |
| Leakage-safe split and preprocessing | 20% |
| Evaluation and error analysis | 25% |
| Reproducibility and communication | 20% |

## 18. Summary
Seaborn supports machine learning by exposing data structure and model behavior through focused statistical graphics. Use it to inspect target prevalence, class-conditional distributions, feature relationships, subgroup interactions, split representativeness, and error patterns. Keep the evaluation boundary rigorous: fit preprocessing on training data, prevent leakage, select metrics based on the task, and reserve the test set for final evaluation. Visual evidence guides investigation; held-out evaluation establishes whether a model generalizes.

## 19. Further Reading
- [Seaborn User Guide](https://seaborn.pydata.org/tutorial.html)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Scikit-learn: Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- [Scikit-learn: Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [An Introduction to Statistical Learning](https://www.statlearning.com/)
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)
