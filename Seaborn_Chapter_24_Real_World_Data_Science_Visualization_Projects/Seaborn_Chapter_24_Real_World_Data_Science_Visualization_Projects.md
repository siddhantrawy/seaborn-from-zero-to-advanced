# Chapter 24: Real-World Data Science Visualization Projects

## Chapter promise

Apply Seaborn to complete, decision-oriented data science projects—from framing an analytical question and validating data to producing visual evidence, communicating findings, and recommending next actions.

## Learning Objectives
- Plan a visualization project around a stakeholder decision.
- Build reproducible workflows from raw data through validation, transformation, visualization, and reporting.
- Create business-focused visualizations for retail, customer segmentation, time-series monitoring, and model diagnostics.
- Choose defensible denominators, aggregation levels, uncertainty displays, and visual encodings.
- Distinguish descriptive findings from causal claims and document limitations.
- Deliver professional, reproducible project artifacts.

## 1. From Charts to Complete Projects

A professional visualization project is not a gallery of unrelated plots. It is a structured argument connecting data to a decision.

1. **Decision context:** Who will use the analysis, and what decision is being considered?
2. **Analytical questions:** Translate the decision into answerable questions.
3. **Data contract:** Define the observational unit, fields, units, time coverage, and expected domains.
4. **Data audit:** Inspect missingness, duplicates, invalid values, and coverage.
5. **Transformation:** Create defensible derived measures and aggregation levels.
6. **Exploration:** Discover patterns, anomalies, and subgroup differences.
7. **Validation:** Check denominators, sample sizes, alternative explanations, and robustness.
8. **Communication:** Present decision-relevant evidence in a clear sequence.
9. **Reproducibility:** Preserve code, environment, provenance, and outputs.

Before plotting, complete: “We need to help **[audience]** decide **[decision]** by understanding **[outcome]** across **[population, segments, time period]**.” Define the primary metric, formula, unit of analysis, comparison groups, reference period, and reliability requirements.

## 2. Project Environment and Structure

A practical project layout:

```text
data-visualization-project/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/analysis.ipynb
├── src/
│   ├── load_data.py
│   ├── validate_data.py
│   └── metrics.py
├── outputs/
│   ├── figures/
│   └── tables/
├── reports/executive_summary.md
├── requirements.txt
└── README.md
```

Install dependencies and capture the environment:

```bash
python -m pip install pandas numpy seaborn matplotlib scikit-learn
python -m pip freeze > requirements.txt
```

```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook")
```

A seed does not guarantee identical results across every library, hardware platform, or algorithm. Record package versions and data provenance.

## 3. Project 1 — Retail Sales and Profitability Analytics

### Business scenario and schema

A retail team wants to understand revenue and profitability across product categories, regions, channels, and time. A transaction-level table may contain:

| Column | Meaning | Type |
|---|---|---|
| `Date` | Transaction date | Datetime |
| `Region` | Sales region | Categorical |
| `Category` | Product category | Categorical |
| `Channel` | Online or store | Categorical |
| `Units` | Units sold | Integer |
| `UnitPrice` | Price per unit | Numeric |
| `Discount` | Discount fraction | Numeric |
| `Revenue` | Transaction revenue | Numeric |
| `Profit` | Transaction profit | Numeric |

The figures in this chapter use synthetic data and are illustrative, not real business findings.

### 3.1 Load and validate

```python
df = pd.read_csv("retail_transactions.csv", parse_dates=["Date"])
required = {
    "Date", "Region", "Category", "Channel",
    "Units", "UnitPrice", "Discount", "Revenue", "Profit"
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

print(df.shape)
print(df.dtypes)
print(df.isna().mean().sort_values(ascending=False))
print("Duplicate rows:", df.duplicated().sum())

assert (df["Units"].dropna() >= 0).all()
assert (df["UnitPrice"].dropna() >= 0).all()
assert df["Discount"].dropna().between(0, 1).all()
```

Confirm whether revenue includes tax, shipping, returns, refunds, and discounts. Do not infer a business formula from column names alone.

### 3.2 Define metrics correctly

A simple transaction revenue definition is:

$$
Revenue = Units \times UnitPrice \times (1 - Discount)
$$

For an aggregate profit margin, use the ratio of sums:

$$
ProfitMargin = \frac{\sum Profit}{\sum Revenue}
$$

Do not average transaction-level margins when the question concerns total business margin.

```python
df["ProfitMargin"] = df["Profit"] / df["Revenue"].replace(0, np.nan)
summary = (
    df.groupby("Category", observed=True)
      .agg(revenue=("Revenue", "sum"),
           profit=("Profit", "sum"),
           transactions=("Revenue", "size"),
           units=("Units", "sum"))
)
summary["profit_margin"] = summary["profit"] / summary["revenue"]
display(summary.sort_values("revenue", ascending=False))
```

### 3.3 Monthly revenue trend

```python
monthly = (
    df.set_index("Date").resample("MS")["Revenue"]
      .sum().rename("Revenue").reset_index()
)
sns.lineplot(data=monthly, x="Date", y="Revenue", marker="o")
plt.title("Monthly revenue")
plt.ylabel("Revenue")
plt.tight_layout()
```

![Monthly revenue trend](Seaborn_Chapter_24_Assets/project_retail_monthly_revenue.png)

Investigate seasonality, incomplete months, unusual periods, price changes, promotions, product availability, and changes in transaction volume. A trend is descriptive; it does not identify its cause.

### 3.4 Category performance

```python
category_metrics = (
    df.groupby("Category", observed=True)
      .agg(Revenue=("Revenue", "sum"), Profit=("Profit", "sum"))
      .reset_index()
)
long_metrics = category_metrics.melt(
    id_vars="Category", var_name="Metric", value_name="Amount"
)
sns.barplot(data=long_metrics, x="Category", y="Amount", hue="Metric")
plt.title("Revenue and profit by category")
plt.tight_layout()
```

![Category performance](Seaborn_Chapter_24_Assets/project_retail_category_performance.png)

Revenue and profit have different meanings and may have very different scales. Use separate aligned panels if one metric overwhelms the other; avoid misleading dual axes.

### 3.5 Discount and margin relationship

```python
sample = df.sample(min(1000, len(df)), random_state=RANDOM_STATE)
sns.scatterplot(data=sample, x="Discount", y="ProfitMargin",
                hue="Category", alpha=.6)
plt.title("Discount versus transaction profit margin")
plt.tight_layout()
```

![Discount and profit margin](Seaborn_Chapter_24_Assets/project_retail_discount_margin.png)

This association is not a causal estimate of discount impact. Discounts may be assigned to different products, customers, or periods. Investigate product mix, selection effects, and promotion policy before recommending a change.

### 3.6 Regional category mix

```python
regional = (
    df.groupby(["Region", "Category"], observed=True)["Revenue"]
      .sum().rename("Revenue").reset_index()
)
regional["RevenueShare"] = (
    regional["Revenue"] /
    regional.groupby("Region")["Revenue"].transform("sum")
)
sns.barplot(data=regional, x="Region", y="RevenueShare", hue="Category")
plt.ylabel("Share of regional revenue")
plt.title("Category mix within region")
plt.tight_layout()
```

![Regional category mix](Seaborn_Chapter_24_Assets/project_retail_regional_mix.png)

A share describes composition, not absolute market size. Retain both the share and underlying revenue table.

**Project 1 deliverables:** data-quality report, metric definitions, monthly trend, category performance, regional mix, discount/margin investigation, and a concise recommendation with caveats.

## 4. Project 2 — Customer Segmentation and RFM Analysis

RFM represents **Recency** (time since last purchase), **Frequency** (purchase count in a defined window), and **Monetary** (total spend in that window).

Assume transactions contain `CustomerID`, `InvoiceDate`, and `Revenue`.

```python
transactions = pd.read_csv("transactions.csv", parse_dates=["InvoiceDate"])
snapshot_date = transactions["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = transactions.groupby("CustomerID").agg(
    last_purchase=("InvoiceDate", "max"),
    frequency=("InvoiceDate", "nunique"),
    monetary=("Revenue", "sum")
)
rfm["recency_days"] = (snapshot_date - rfm["last_purchase"]).dt.days
```

The frequency calculation counts distinct purchase dates, not invoices. Select and document the definition that matches the business process.

```python
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["recency_days", "frequency", "monetary"]):
    sns.histplot(data=rfm, x=col, kde=True, ax=ax)
    ax.set_title(col)
plt.tight_layout()
```

A simple exploratory segmentation might be:

```python
rfm["segment"] = np.select(
    [
        (rfm["frequency"] >= rfm["frequency"].quantile(.75)) &
        (rfm["monetary"] >= rfm["monetary"].quantile(.75)),
        rfm["recency_days"] >= rfm["recency_days"].quantile(.75)
    ],
    ["High value", "At risk"],
    default="Regular"
)

sns.scatterplot(
    data=rfm.reset_index(), x="frequency", y="monetary",
    hue="segment", size="recency_days", sizes=(20, 150), alpha=.65
)
plt.title("Customer segments: frequency and monetary value")
plt.tight_layout()
```

![Customer segmentation](Seaborn_Chapter_24_Assets/project_customer_segments.png)

These segment labels are illustrative, not universal definitions. Evaluate segment stability, support, interpretability, and business usefulness. Segments should be actionable, not merely visually separated.

**Project 2 deliverables:** documented observation window and RFM definitions, customer-level RFM table, distribution plots, segment profile table, proposed actions, and privacy/fairness considerations.

## 5. Project 3 — Time-Series Performance Monitoring

An operations team may need to monitor daily or weekly performance and investigate unusual changes.

```python
daily = (
    df.set_index("Date").resample("D")
      .agg(revenue=("Revenue", "sum"),
           transactions=("Revenue", "size"),
           profit=("Profit", "sum"))
      .reset_index()
)
daily["revenue_7d_mean"] = daily["revenue"].rolling(7, min_periods=7).mean()
daily["revenue_7d_std"] = daily["revenue"].rolling(7, min_periods=7).std()

sns.lineplot(data=daily, x="Date", y="revenue", alpha=.35, label="Daily")
sns.lineplot(data=daily, x="Date", y="revenue_7d_mean", label="7-day mean")
plt.title("Daily revenue and rolling average")
plt.tight_layout()
```

Choose a grain appropriate to the process. Daily data can be noisy; monthly data can hide short-lived failures. A rolling average smooths noise but delays detection; it is not a causal model or formal control chart.

Compare like periods (weekday to weekday, month to same month in prior years) and normalize by exposure when needed, such as active stores, operating hours, or eligible users.

**Project 3 deliverables:** time-grain decision, completeness audit, trend/seasonality/rolling plots, anomaly investigation log, and monitoring proposal with thresholds and escalation rules.

## 6. Project 4 — Machine-Learning Model Diagnostics

For classification, inspect class support, target prevalence, confusion matrix, class-wise precision/recall, ROC and precision–recall curves, calibration, threshold trade-offs, and subgroup errors.

For regression, inspect actual versus predicted values, residuals versus predictions, residual distributions, and error by subgroup.

```python
diagnostics = pd.DataFrame({
    "predicted": y_pred,
    "residual": np.asarray(y_true) - np.asarray(y_pred)
})
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.scatterplot(data=diagnostics, x="predicted", y="residual",
                alpha=.6, ax=axes[0])
axes[0].axhline(0, linestyle="--", color="black")
axes[0].set_title("Residuals versus prediction")
sns.histplot(data=diagnostics, x="residual", kde=True,
             ax=axes[1], color="#4C78A8")
axes[1].set_title("Residual distribution")
plt.tight_layout()
```

![Model residual diagnostics](Seaborn_Chapter_24_Assets/project_model_residual_diagnostics.png)

`y_true` and `y_pred` must come from an untouched evaluation set. Residual plots can reveal bias and changing variance, but cannot certify model quality.

For subgroup diagnostics, report support and uncertainty:

```python
error_table = (
    predictions.assign(correct=lambda x: x["actual"] == x["predicted"])
    .groupby("segment", observed=True)
    .agg(support=("correct", "size"), accuracy=("correct", "mean"))
)
display(error_table)
```

For classification, add precision, recall, and false-negative rates by segment. Small groups can have unstable estimates. Consider whether the comparison is appropriate and whether the model is used in a consequential setting.

**Project 4 deliverables:** evaluation protocol, metric definitions, error plots, subgroup performance, error analysis, and explicit deployment limitations.

## 7. Project 5 — Public Health or Social Data Story

Possible sources include public health surveillance, education outcomes by district, environmental measurements, census indicators, or labor-market statistics.

Safeguards:
- Use valid population denominators when comparing populations of different sizes.
- Distinguish counts, prevalence, incidence, and risk.
- Check changes in case definitions, collection systems, and reporting completeness.
- Avoid implying that geographic differences are causal.
- Aggregate or suppress small cells when privacy or disclosure risk requires it.
- State source, date, geography, and limitations.

**Project 5 deliverables:** source and data dictionary, coverage audit, three to five focused plots, plain-language narrative, limitations, ethical considerations, and responsible next steps.

## 8. Building a Professional Visualization Report

A report should follow a deliberate sequence:

1. **Executive question:** the decision or issue.
2. **Key findings:** three to five concise findings.
3. **Data and methods:** source, population, dates, definitions, exclusions.
4. **Evidence:** figures with clear titles, labels, units, and denominators.
5. **Interpretation:** what the evidence supports.
6. **Limitations:** uncertainty, missingness, bias, confounding, coverage.
7. **Recommendations:** actions proportionate to the evidence.
8. **Appendix:** code, definitions, detailed tables, reproducibility notes.

### Figure quality checklist
- One primary analytical message per figure.
- Titles describe the question or finding, not merely the chart type.
- Axes show units and time grain.
- Categories have stable ordering and consistent colors.
- Rates show denominators or group support.
- Uncertainty is included where it materially affects interpretation.
- Labels remain legible at the intended display size.
- Color is not the only way to distinguish categories.
- Source and transformation notes are available.

## 9. Reusable Project Functions

```python
def style_axes(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", weight="bold")
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    sns.despine(ax=ax)
    return ax

def save_figure(fig, path, dpi=160):
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
```

Keep analytical transformations out of styling functions. Metric calculations should remain explicit and testable.

## 10. Common Project-Level Mistakes

| Mistake | Consequence | Better practice |
|---|---|---|
| Starting with plots instead of a decision | Analysis lacks focus | Define audience and decision |
| Mixing transaction and customer grain | Invalid counts and rates | Declare unit and aggregate explicitly |
| Averaging ratios incorrectly | Distorted aggregate metrics | Recompute from numerator and denominator |
| Comparing raw counts across unequal populations | Misleading comparison | Use valid rates and denominators |
| Ignoring incomplete periods | False trend changes | Audit coverage and completeness |
| Overstating causality | Unsupported recommendations | State association and alternatives |
| Showing too many charts | Key findings become hard to see | Prioritize a narrative |
| Omitting provenance | Results cannot be reproduced | Record source, versions, transformations |
| Hiding small subgroup support | Unstable rates appear certain | Show support and uncertainty |
| Saving only images | Analysis cannot be audited | Include code, definitions, environment |

## 11. Practical Exercises

1. Choose a business or public-interest decision and define its audience.
2. Write five analytical questions before inspecting data.
3. Define the observational unit and aggregation grain.
4. Create a data dictionary with types, units, and valid domains.
5. Build a missingness and duplicate audit.
6. Calculate a ratio metric from its numerator and denominator.
7. Compare monthly and weekly trend views.
8. Create category performance plots with consistent ordering.
9. Compare group composition using within-group proportions.
10. Investigate a discount or pricing relationship without claiming causality.
11. Construct an RFM table and document the observation window.
12. Create customer segments and profile their distributions.
13. Build a rolling time-series summary and explain its lag.
14. Create a confusion matrix and subgroup error table.
15. Build regression residual diagnostics for a held-out set.
16. Audit a public dataset for denominator and reporting changes.
17. Create a reusable plotting function and test it on two datasets.
18. Export figures with consistent dimensions and resolution.
19. Write an executive summary with no more than five findings.
20. Reproduce the complete project from a clean environment.
21. Ask a reviewer to identify the decision supported by each figure.
22. Remove any figure that does not support a defined question.
23. Document three limitations that could change the interpretation.

## 12. Capstone — End-to-End Data Science Visualization Portfolio

Complete three projects using different data structures:
- One business analytics project (retail, sales, customer, or operations).
- One time-series or public-data project.
- One machine-learning or model-diagnostics project.

For each project submit:
1. Problem statement and audience.
2. Data dictionary and provenance.
3. Reproducible validation and transformation workflow.
4. At least six carefully selected visualizations.
5. Findings report with evidence and limitations.
6. README with environment and execution instructions.
7. Short presentation or walkthrough.

| Criterion | Weight |
|---|---:|
| Problem framing and analytical relevance | 15% |
| Data quality and metric correctness | 20% |
| Statistical and visualization choices | 20% |
| Interpretation and limitations | 15% |
| Reproducibility and code quality | 15% |
| Communication and decision usefulness | 15% |

## 13. Summary

Professional data visualization is an end-to-end analytical practice. It starts with a decision, uses a clearly defined data unit and metric, validates the data, builds focused visual evidence, tests alternative explanations, and communicates conclusions with limitations. The retail, RFM, time-series, model-diagnostic, and public-data projects demonstrate how Seaborn supports different data science workflows. The objective is not to create the most charts; it is to create the smallest set of trustworthy views that helps an audience make a better-informed decision.

## 14. Further Reading

- [Seaborn User Guide](https://seaborn.pydata.org/tutorial.html)
- [Pandas User Guide](https://pandas.pydata.org/docs/user_guide/)
- [Matplotlib Tutorials](https://matplotlib.org/stable/tutorials/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [The Data Visualization Catalogue](https://datavizcatalogue.com/)
- [Storytelling with Data](https://www.storytellingwithdata.com/)

