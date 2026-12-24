# Chapter 21: Seaborn for Exploratory Data Analysis (EDA)

## Chapter promise

Build a disciplined, reproducible EDA workflow that turns an unfamiliar tabular dataset into defensible findings, diagnostic questions, and clear next steps.

## Learning Objectives

By the end of this chapter, you will be able to:
- Define an analytical objective, observational unit, target, and relevant business questions before plotting.
- Audit dataset structure, types, uniqueness, missingness, duplicates, ranges, and category domains.
- Select univariate, bivariate, and multivariate visualizations based on the question and denominator.
- Investigate target imbalance, subgroup rates, missingness, outliers, time patterns, confounding, and leakage.
- Separate descriptive evidence from causal claims and confirmatory inference.
- Produce a concise EDA report with evidence, interpretation, limitations, and recommended actions.

## 1. EDA: Purpose and Boundaries

Exploratory data analysis is an iterative process of understanding the data-generating structure, detecting quality problems, discovering patterns, and deciding what should be investigated next. It is not simply producing a large collection of plots.

EDA is primarily descriptive and diagnostic. It can reveal associations and anomalies, but an observed association does not establish causality. Confirmatory analysis tests pre-specified hypotheses with an appropriate design and inferential procedure. Feature engineering transforms information into model-ready variables; it should be informed by EDA but must respect the prediction-time information boundary.

| Activity | Main question | Typical output |
|---|---|---|
| EDA | What is present in this dataset? | Profiles, plots, quality findings |
| Confirmatory analysis | Does the evidence support a specified claim? | Estimates, intervals, tests |
| Feature engineering | How should available information be represented? | Validated model features |

### 1.1 Define the observational unit

Before computing anything, state what one row represents: a customer, transaction, device-day, patient visit, or another unit. Then identify:
- **Entity key:** what should uniquely identify a row?
- **Outcome/target:** what event or quantity is being studied?
- **Observation window:** when were predictors measured?
- **Outcome window:** when was the outcome observed?
- **Population:** which entities are included and excluded?

A customer-level dataset with one row per customer is not interchangeable with a transaction-level dataset containing many rows per customer. Confusing the unit changes denominators, uncertainty, and interpretation.

## 2. A Reproducible EDA Lifecycle

Use the following sequence. It is a workflow, not a rigid one-pass checklist; later findings often send you back to earlier checks.

1. Translate the business objective into measurable questions.
2. Load the data and preserve an untouched raw copy.
3. Inspect shape, schema, types, memory, and sample records.
4. Validate keys, duplicates, missingness, ranges, and allowed categories.
5. Profile each variable independently.
6. Examine pairs of variables and the target.
7. Investigate interactions, segments, and confounding.
8. Inspect time structure where timestamps exist.
9. Investigate unusual observations and possible anomalies.
10. Record findings, limitations, and follow-up analyses.

### 2.1 Questions before charts

For a customer-exit problem, useful questions include:
- What fraction of customers exited during the defined outcome window?
- Do tenure and monthly charges differ between customers who stayed and exited?
- Does the exit rate vary by contract type or payment method?
- Are missing values concentrated in particular outcome groups?
- Do relationships differ across contract types or regions?
- Are any columns identifiers, post-outcome fields, or proxies for the target?

Write questions first. This prevents plots from becoming decoration.

## 3. Dataset Used in This Chapter

The examples use a reproducible synthetic customer dataset. The target is explicitly named `Exited`, where `0` means stayed and `1` means exited. This avoids confusing a target label with a raw count or an unrelated column.

| Column | Meaning | Expected type |
|---|---|---|
| `CustomerId` | Unique customer identifier | Integer |
| `Tenure` | Customer tenure in months | Integer |
| `MonthlyCharges` | Monthly billed amount | Float |
| `TotalCharges` | Accumulated billed amount | Float, may be missing |
| `Contract` | Contract category | Category/string |
| `PaymentMethod` | Payment method | Category/string |
| `InternetService` | Internet service category | Category/string |
| `Region` | Customer region | Category/string |
| `SignupDate` | Customer signup date | Datetime |
| `Exited` | Outcome: 0 stayed, 1 exited | Binary integer |

The synthetic relationships are illustrative, not empirical evidence about a real business. If you have a real dataset, substitute it and validate its data dictionary.

## 4. Load, Preserve, and Inspect

```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid", context="notebook")

df = pd.read_csv("customers.csv")
raw_df = df.copy(deep=True)  # preserve the unmodified input

print("Shape:", df.shape)
display(df.head())
df.info()
display(df.describe(include="all").T)
```

`describe()` is a starting summary, not a data-quality certificate. For numeric fields, inspect quantiles and range. For categorical fields, inspect cardinality and rare levels.

```python
profile = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing_count": df.isna().sum(),
    "missing_pct": df.isna().mean().mul(100).round(2),
    "unique_non_null": df.nunique(dropna=True)
})
display(profile.sort_values("missing_pct", ascending=False))
```

### 4.1 Identify feature groups explicitly

```python
target = "Exited"
id_cols = ["CustomerId"]

numeric_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()

numeric_features = [c for c in numeric_cols if c not in id_cols + [target]]
categorical_features = [c for c in categorical_cols if c != target]

print("Numeric:", numeric_features)
print("Categorical:", categorical_features)
print("Datetime:", datetime_cols)
```

Do not assume every numeric column is a meaningful measurement. IDs, postal codes, product codes, and integer-encoded categories may be numeric in storage but categorical in meaning.

## 5. Data Quality and Validation

### 5.1 Duplicate rows and key uniqueness

```python
print("Exact duplicate rows:", df.duplicated().sum())
print("Duplicate customer IDs:", df["CustomerId"].duplicated().sum())

# Inspect before removing; duplicates may represent legitimate repeated events.
duplicate_records = df[df.duplicated(subset=["CustomerId"], keep=False)]
display(duplicate_records.head(20))
```

Do not automatically drop duplicates. First determine whether they are accidental copies or valid repeated observations.

### 5.2 Domain and range checks

```python
assert df["Exited"].dropna().isin([0, 1]).all()

checks = {
    "negative_tenure": df["Tenure"] < 0,
    "negative_monthly_charges": df["MonthlyCharges"] < 0,
    "negative_total_charges": df["TotalCharges"] < 0,
    "tenure_above_120_months": df["Tenure"] > 120,
}
for name, mask in checks.items():
    print(name, int(mask.sum()))
```

A range violation is a reason to investigate, not proof that the row is wrong. Business rules and units determine plausibility.

### 5.3 Category domains and rare levels

```python
for col in categorical_features:
    print(f"\\n{col}")
    print(df[col].value_counts(dropna=False).head(20))
```

Check inconsistent spelling, whitespace, capitalization, obsolete labels, and categories that appear only once. Normalize only after deciding which values are genuinely equivalent.

### 5.4 Datetime parsing

```python
df["SignupDate"] = pd.to_datetime(df["SignupDate"], errors="coerce")
print("Unparseable dates:", df["SignupDate"].isna().sum())
```

`errors="coerce"` converts unparseable values to `NaT`; always count and inspect them rather than silently accepting the conversion.

## 6. Univariate Analysis

Univariate analysis asks how one variable behaves on its own.

### 6.1 Numeric variables

Inspect center, spread, shape, tails, and impossible values. Use a histogram for shape, an ECDF for quantiles, and boxplots for a compact spread summary.

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=df, x="MonthlyCharges", kde=True, ax=axes[0])
sns.ecdfplot(data=df, x="MonthlyCharges", ax=axes[1])
axes[0].set_title("Monthly charge distribution")
axes[1].set_title("Monthly charge ECDF")
plt.tight_layout()
```

Useful summaries:

```python
display(df[numeric_features].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T)
display(df[numeric_features].skew().rename("skewness"))
```

Skewness can motivate a closer look or a transformed diagnostic axis. It does not automatically justify transforming a feature.

### 6.2 Categorical variables

```python
for col in categorical_features:
    counts = df[col].value_counts(dropna=False)
    print(f"\\n{col}: {counts.shape[0]} observed levels")
    display(counts.to_frame("count").head(15))
```

A count plot shows volume. It does not show the probability of an outcome within a category unless the statistic and denominator are explicitly defined.

### 6.3 Target balance

```python
target_counts = df[target].value_counts(dropna=False).sort_index()
target_rates = df[target].value_counts(normalize=True, dropna=False).sort_index()
print(pd.concat([target_counts.rename("count"), target_rates.rename("proportion")], axis=1))

sns.countplot(data=df, x=target)
plt.title("Customer outcome counts")
plt.xlabel("Exited (0 = stayed, 1 = exited)")
plt.tight_layout()
```

Class imbalance affects evaluation and sampling strategy. It does not, by itself, mean that the data is defective.

![Target balance](Seaborn_Chapter_21_Assets/eda_target_balance.png)

## 7. Bivariate Analysis

Choose the plot according to the variable types and the question.

| Variable pair | Useful diagnostics |
|---|---|
| Numeric × numeric | Scatter, hexbin, regression diagnostic, correlation |
| Numeric × categorical | Box, violin, strip, ECDF by group |
| Categorical × categorical | Crosstab, normalized bar chart, heatmap |
| Feature × binary target | Class-conditional distribution and subgroup event rate |

### 7.1 Numeric versus numeric

```python
sns.scatterplot(data=df, x="Tenure", y="MonthlyCharges", hue="Exited", alpha=.55)
plt.title("Tenure and monthly charges by outcome")
plt.tight_layout()
```

For dense data, use `hexbin` or a two-dimensional histogram rather than hiding observations under opaque points.

Correlation is a summary of association, not a complete relationship model:

```python
pearson = df[numeric_features + [target]].corr(method="pearson")
spearman = df[numeric_features + [target]].corr(method="spearman")
```

Pearson measures linear association; Spearman measures rank-monotonic association. Both can miss nonlinear structure, subgroup effects, and confounding.

### 7.2 Numeric versus target

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(data=df, x="Exited", y="Tenure", ax=axes[0])
sns.violinplot(data=df, x="Exited", y="MonthlyCharges", inner="quart", ax=axes[1])
plt.tight_layout()
```

Compare distributions, not just means. Look for shifts in medians, spread, tails, multimodality, and overlap.

![Numeric distributions by target](Seaborn_Chapter_21_Assets/eda_numeric_distributions_by_target.png)

### 7.3 Categorical versus target: calculate the correct denominator

For a binary target, the within-category event rate is:

$$
\\text{Exit rate}(g)=\\frac{\\text{Number of exited customers in group }g}{\\text{All customers in group }g}
$$

```python
exit_rate = df.groupby("Contract", observed=True)["Exited"].mean().sort_values(ascending=False)
display(exit_rate.rename("exit_rate").to_frame())

sns.barplot(data=df, x="Contract", y="Exited", estimator="mean", errorbar=("ci", 95))
plt.ylabel("Exit rate")
plt.title("Exit rate by contract")
plt.xticks(rotation=15)
plt.tight_layout()
```

The mean of a 0/1 variable is the event proportion. A raw count plot answers “how many customers?”; the mean answers “what fraction exited?” These are different questions.

![Categorical exit rates](Seaborn_Chapter_21_Assets/eda_categorical_exit_rate.png)

### 7.4 Categorical × categorical

```python
counts = pd.crosstab(df["Contract"], df["Exited"])
row_rates = pd.crosstab(df["Contract"], df["Exited"], normalize="index")
display(counts)
display(row_rates)
```

Use row normalization when the question is the outcome composition within each contract group. Use column normalization when asking how each outcome group is composed.

## 8. Multivariate Analysis and Subgroup Structure

A relationship can change across a third variable. Inspect interactions rather than assuming one global pattern applies to every segment.

```python
sns.relplot(
    data=df.sample(min(700, len(df)), random_state=7),
    x="Tenure", y="MonthlyCharges",
    hue="Exited", style="Exited",
    col="Contract", kind="scatter",
    alpha=.65, height=3.5
)
```

![Multivariate facets](Seaborn_Chapter_21_Assets/eda_multivariate_facets.png)

A pair plot can help screen a small set of numeric variables:

```python
selected = ["Tenure", "MonthlyCharges", "TotalCharges", "Exited"]
sns.pairplot(df[selected].dropna().sample(min(500, df[selected].dropna().shape[0]), random_state=7),
             hue="Exited", corner=True, diag_kind="hist")
```

Avoid pair plots over dozens of columns: the grid grows quadratically and becomes difficult to interpret.

### 8.1 Correlation heatmaps

```python
corr = df[["Tenure", "MonthlyCharges", "TotalCharges", "Exited"]].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="vlag", center=0)
plt.title("Spearman correlation matrix")
plt.tight_layout()
```

![Correlation heatmap](Seaborn_Chapter_21_Assets/eda_correlation_heatmap.png)

Correlation does not imply causation. A third variable can produce or reverse an aggregate relationship (including Simpson's paradox). Always inspect relevant segments and the data-collection process.

## 9. Missingness as a Data Signal

Start by measuring missingness globally and by meaningful groups:

```python
missing_summary = pd.DataFrame({
    "count": df.isna().sum(),
    "fraction": df.isna().mean()
}).sort_values("fraction", ascending=False)
display(missing_summary)

df["TotalChargesMissing"] = df["TotalCharges"].isna()
display(df.groupby("Exited")["TotalChargesMissing"].mean())
```

![Missingness by target](Seaborn_Chapter_21_Assets/eda_missingness_by_target.png)

Missingness mechanisms are often described as:
- **MCAR:** missingness is independent of observed and unobserved data.
- **MAR:** missingness depends on observed variables.
- **MNAR:** missingness depends on the missing value itself or other unobserved information.

These mechanisms cannot generally be identified from a missingness heatmap alone. Investigate collection procedures and group patterns. Do not blindly impute before understanding why values are absent.

## 10. Outliers and Anomalies

An outlier is an observation unusual relative to a reference distribution. An anomaly is unusual relative to a domain or process model. They are not synonyms for errors.

### 10.1 IQR screening

$$
IQR = Q_{0.75}-Q_{0.25}
$$

$$
\text{Lower fence}=Q_{0.25}-1.5(IQR),\\
\\text{Upper fence}=Q_{0.75}+1.5(IQR)
$$

```python
col = "MonthlyCharges"
q1, q3 = df[col].quantile([.25, .75])
iqr = q3 - q1
lower, upper = q1 - 1.5*iqr, q3 + 1.5*iqr
flagged = df[df[col].lt(lower) | df[col].gt(upper)]
print("IQR-screened rows:", len(flagged))
display(flagged[[col, "Contract", "InternetService", "Exited"]].head())
```

The fences are screening heuristics, not universal error thresholds. A valid high-value customer may be statistically unusual. Investigate units, business rules, data entry, and segment membership before modifying or removing rows.

## 11. Time-Based EDA

When timestamps exist, validate timezone, granularity, gaps, and event ordering before aggregating.

```python
df["SignupDate"] = pd.to_datetime(df["SignupDate"], errors="coerce")
monthly_signups = (
    df.dropna(subset=["SignupDate"])
      .set_index("SignupDate")
      .resample("MS")
      .size()
)
monthly_signups.plot(figsize=(10, 4), title="Monthly customer signups")
plt.ylabel("New customers")
plt.tight_layout()
```

For time-dependent prediction, use only information available at the prediction timestamp. Random train/test splits can leak future patterns into training. Use chronological or group-aware splits when the deployment scenario requires them. Cohort analysis should define cohort membership and follow-up windows explicitly.

## 12. Leakage, Identifiers, and Target-Derived Columns

Before modeling, inspect every candidate feature for information that would not be available at prediction time.

Common leakage risks:
- A cancellation reason recorded after the customer exits.
- A final account status updated after the outcome.
- A feature computed using the full observation period, including future records.
- A target-derived flag or aggregate that directly encodes the label.
- Duplicate entities appearing across train and test partitions.

Identifiers often have high cardinality and can encourage memorization. They may be useful for joins or grouping but are not automatically predictive features. Decide based on the data-generating process and validation design.

## 13. A Complete End-to-End EDA Script

The following script assumes the CSV has the schema described in Section 3. It performs a compact audit and creates diagnostic plots. It deliberately does not automatically drop rows or impute missing values.

```python
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

DATA_PATH = Path("customers.csv")
OUTPUT_DIR = Path("eda_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
df = pd.read_csv(DATA_PATH)
raw = df.copy(deep=True)

# 1. Schema and profile
print("Shape:", df.shape)
df.info()
profile = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing": df.isna().sum(),
    "missing_pct": (100 * df.isna().mean()).round(2),
    "unique": df.nunique(dropna=True)
})
profile.to_csv(OUTPUT_DIR / "data_profile.csv")
print(profile)

# 2. Structural validation
assert "Exited" in df.columns, "Expected target column 'Exited' was not found."
assert set(df["Exited"].dropna().unique()).issubset({0, 1})
if "CustomerId" in df:
    print("Duplicate IDs:", df["CustomerId"].duplicated().sum())
print("Exact duplicate rows:", df.duplicated().sum())

# 3. Missingness and descriptive summaries
missing = df.isna().mean().sort_values(ascending=False)
missing.to_csv(OUTPUT_DIR / "missingness.csv")
df.describe(include="all").T.to_csv(OUTPUT_DIR / "descriptive_summary.csv")

# 4. Target prevalence
target_rate = df["Exited"].mean()
print(f"Overall exit rate: {target_rate:.3%}")

fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x="Exited", ax=ax)
ax.set(title="Target distribution", xlabel="Exited (0/1)", ylabel="Rows")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "target_distribution.png", dpi=160)
plt.close(fig)

# 5. Numeric feature distributions
numeric = df.select_dtypes(include="number").columns.tolist()
numeric = [c for c in numeric if c not in ["CustomerId", "Exited"]]
for col in numeric:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x=col, hue="Exited", kde=True,
                 stat="density", common_norm=False, ax=ax)
    ax.set_title(f"{col} by outcome")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{col}_by_outcome.png", dpi=160)
    plt.close(fig)

# 6. Categorical subgroup rates
categorical = df.select_dtypes(include=["object", "category", "bool"]).columns
for col in categorical:
    rates = df.groupby(col, dropna=False, observed=False)["Exited"].agg(["mean", "count"])
    rates.to_csv(OUTPUT_DIR / f"{col}_exit_rates.csv")

# 7. Correlation diagnostic
corr_cols = numeric + ["Exited"]
corr = df[corr_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
ax.set_title("Spearman correlation")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=160)
plt.close(fig)

# 8. Save a machine-readable audit profile
profile.to_json(OUTPUT_DIR / "profile.json", orient="table", indent=2)
print(f"EDA outputs saved to: {OUTPUT_DIR.resolve()}")
```

For a different dataset, adapt the target name, identifier columns, valid domains, and business constraints. Do not copy the example's assumptions blindly.

## 14. Visualization Selection and Interpretation Rules

- Match the chart to the analytical question; do not choose a chart merely because it is visually attractive.
- Label the target mapping (`0 = stayed`, `1 = exited`) and define the denominator for every rate.
- Show sample sizes when subgroup sizes vary substantially.
- Use consistent colors for the same classes across plots.
- Avoid truncated axes that exaggerate small differences; if truncation is necessary, disclose it.
- Use transparency, sampling, aggregation, or hexbin plots for dense observations.
- Keep units and time windows explicit.
- Distinguish counts, proportions, rates, means, medians, and uncertainty intervals.
- Do not interpret confidence intervals as prediction intervals.
- Document filtering and transformations so another analyst can reproduce the view.

## 15. EDA Findings Report Template

For every material finding, record:

| Field | What to write |
|---|---|
| Question | The precise business or analytical question |
| Evidence | Dataset slice, denominator, statistic, and plot |
| Interpretation | What the observed pattern suggests |
| Limitations | Missingness, confounding, sample size, selection, or uncertainty |
| Action | Data check, stakeholder question, experiment, or modeling step |

Example: “Month-to-month customers show a higher observed exit rate than customers on longer contracts. The denominator is all customers in each contract group. This is an association, not evidence that changing contract type alone will cause retention to improve. Investigate tenure, pricing, acquisition channel, and contract-selection effects.”

## 16. Common EDA Mistakes

| Mistake | Why it is problematic | Better practice |
|---|---|---|
| Plotting before defining the question | Produces noise and confirmation bias | State the question and unit first |
| Treating missing as zero | Changes the meaning and distribution | Investigate missingness mechanism |
| Using raw counts to compare group risk | Group sizes differ | Compare within-group rates |
| Treating correlation as causation | Confounding and reverse causality | Use domain knowledge and causal design |
| Deleting every IQR outlier | Removes valid rare cases | Investigate each flagged pattern |
| Using IDs as ordinary measurements | Numeric codes have no metric meaning | Exclude or treat as identifiers |
| Random splitting time-dependent data | Can leak future information | Match split to deployment timeline |
| Ignoring subgroup patterns | Aggregate trends can mislead | Stratify and inspect interactions |
| Overloading dashboards | Hides the key evidence | Prioritize a small set of questions |

## 17. Practical Exercises

1. Load a dataset and write a one-sentence definition of its observational unit.
2. Identify the entity key, target, observation window, and outcome window.
3. Build a profile table containing dtype, missing count, missing percentage, and unique count.
4. Identify columns that are numeric in storage but categorical in meaning.
5. Test key uniqueness and inspect duplicate entities without immediately deleting them.
6. Write at least five domain-validity checks for numeric columns.
7. Find inconsistent category labels and propose a normalization policy.
8. Plot the target distribution and report both counts and prevalence.
9. Compare two numeric features using histograms and ECDFs.
10. Identify skewed numeric features and explain whether a transformation is justified.
11. Compare a numeric feature across target classes using boxplots and violin plots.
12. Calculate exit rates by contract and include group sample sizes.
13. Create row-normalized and column-normalized crosstabs; explain the difference.
14. Compare Pearson and Spearman correlations and identify where they disagree.
15. Investigate a nonlinear relationship that correlation may fail to summarize.
16. Measure missingness by target and by one categorical segment.
17. Flag IQR outliers and manually investigate a sample of flagged rows.
18. Create a faceted relationship plot and describe how the relationship changes by segment.
19. Inspect a time column for gaps, invalid dates, and temporal concentration.
20. Identify at least three possible leakage columns in a hypothetical churn dataset.
21. Rebuild the EDA with a different target and explain how the workflow changes.
22. Create a one-page findings report with evidence and limitations.
23. Audit whether each plot has a clear title, units, class mapping, and denominator.
24. Re-run the notebook from a clean kernel and confirm reproducibility.

## 18. Mini-Project: Customer Exit EDA

**Objective:** Deliver a reproducible EDA report for a customer-exit dataset and recommend the next analytical steps.

### Tasks
1. Document the business question, observational unit, target definition, and prediction timestamp.
2. Validate keys, duplicates, types, domains, missingness, and impossible values.
3. Profile target prevalence and numeric/categorical feature distributions.
4. Compare class-conditional numeric distributions.
5. Calculate within-category exit rates with sample sizes for contract, payment method, internet service, and region.
6. Inspect multivariate patterns using facets and a carefully selected pair plot.
7. Investigate missingness and outliers without automatic deletion.
8. Identify leakage risks and variables unavailable at prediction time.
9. Produce at least six labeled plots and a data-quality summary.
10. Write five evidence-based findings, each with a limitation and a next action.

### Deliverables
- Reproducible notebook or Python script.
- Data-quality profile CSV.
- Six or more plots.
- One-page EDA findings report.
- A short list of modeling hypotheses and validation risks.

### Evaluation Rubric

| Criterion | Weight |
|---|---:|
| Correct data understanding and validation | 20% |
| Appropriate statistical summaries and denominators | 20% |
| Clear, accurate visualizations | 20% |
| Missingness, outlier, and leakage investigation | 20% |
| Reproducibility and communication | 20% |

## 19. Summary

EDA is a disciplined cycle of asking questions, validating data, visualizing distributions and relationships, investigating anomalies, and communicating uncertainty. The most important habits are to define the observational unit, preserve raw data, verify the target and denominators, inspect subgroup structure, distinguish association from causation, and guard against leakage. A strong EDA does not end with attractive plots; it ends with traceable evidence and a defensible plan for what to do next.

## 20. Further Reading

- [Seaborn User Guide](https://seaborn.pydata.org/tutorial.html)
- [Seaborn API Reference](https://seaborn.pydata.org/api.html)
- [Pandas User Guide](https://pandas.pydata.org/docs/user_guide/)
- [Matplotlib Tutorials](https://matplotlib.org/stable/tutorials/)
- [An Introduction to Statistical Learning](https://www.statlearning.com/)
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)

