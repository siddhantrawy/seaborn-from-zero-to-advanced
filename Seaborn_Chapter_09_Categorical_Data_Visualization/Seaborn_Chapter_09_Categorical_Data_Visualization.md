# Chapter 9: Categorical Data Visualization

## Chapter Promise

By the end of this chapter, you will be able to visualize categorical variables and compare numerical distributions across categories using strip plots, swarm plots, box plots, violin plots, boxen plots, and count plots in Seaborn.

## Learning Objectives

After completing this chapter, you will be able to:

1. Distinguish categorical variables from numerical variables and identify nominal, ordinal, and binary categories.
2. Choose a suitable plot for categorical counts or numerical values grouped by categories.
3. Create strip plots with `sns.stripplot()` and control jitter, dodge, and point size.
4. Create swarm plots with `sns.swarmplot()` and understand their computational and display limitations.
5. Interpret box plots, quartiles, IQR, whiskers, and potential outliers.
6. Interpret violin plots as smoothed distribution displays and understand their bandwidth and scale settings.
7. Use boxen plots for distribution detail, particularly with larger datasets.
8. Use count plots to compare category frequencies.
9. Control category order, hue, palettes, orientation, and faceting.
10. Avoid misleading comparisons caused by inconsistent category order, sample sizes, or normalization.
11. Apply categorical plots to exploratory data analysis and machine-learning workflows.

## 1. Introduction to Categorical Data Visualization

A categorical variable represents membership in a finite set of groups or labels. Examples include:

- Customer segment: `Basic`, `Standard`, `Premium`.
- Product category: `Electronics`, `Clothing`, `Furniture`.
- Region: `North`, `South`, `East`, `West`.
- Payment method: `Cash`, `Card`, `UPI`.
- Outcome: `Churned`, `Retained`.

Categorical visualization helps answer two broad classes of questions:

1. **Category frequency:** How many observations belong to each category?
2. **Numerical distribution by category:** How does a numerical variable vary across categories?

Seaborn provides several plot families for these tasks. The correct plot depends on the data type and the analytical question.

### 1.1 Types of categorical variables

| Type | Meaning | Example | Ordering |
|---|---|---|---|
| Nominal | Labels with no intrinsic order | Region, color, payment method | No natural order |
| Ordinal | Categories with a meaningful order | Low, Medium, High | Ordered |
| Binary | Exactly two possible categories | Yes/No, Churn/Retained | Two levels |
| Discrete count | Integer-valued count | Number of purchases | Numeric order, not a label by default |

Do not treat every integer-coded column as continuous. A column containing `0`, `1`, and `2` may encode categories rather than measurements. Check the data dictionary.

### 1.2 Categorical plot families

| Analytical question | Suitable plot |
|---|---|
| Show every observation in each category | Strip plot |
| Show every observation with reduced overlap | Swarm plot |
| Compare median, quartiles, and spread | Box plot |
| Compare distribution shape and density | Violin plot |
| Inspect distribution quantiles in detail | Boxen plot |
| Compare category frequencies | Count plot |
| Compare proportions | Count plot with a suitable normalization step, or a calculated proportion chart |

## 2. Preparing Categorical Data

Before plotting, validate category labels, missing values, category order, and sample sizes.

```python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset("tips")

print(df["day"].value_counts(dropna=False))
print(df["day"].dtype)
print(df["day"].isna().sum())
```

### 2.1 Explicit category order

By default, Seaborn may infer category order from the data or use categorical dtype ordering. For comparisons, define the order explicitly.

```python
day_order = ["Thur", "Fri", "Sat", "Sun"]

sns.countplot(
    data=df,
    x="day",
    order=day_order
)
plt.show()
```

For ordinal data, the order should follow the real-world scale rather than alphabetical order.

### 2.2 Convert a column to an ordered categorical dtype

```python
from pandas.api.types import CategoricalDtype

plan_type = CategoricalDtype(
    categories=["Basic", "Standard", "Premium"],
    ordered=True
)

df["plan"] = df["plan"].astype(plan_type)
```

This makes the intended order explicit in the DataFrame and helps keep plots consistent.

### 2.3 Missing categories

Missing values may be omitted from categorical plots unless they are handled explicitly. Decide whether missingness is a separate analytical category or whether rows should be excluded.

```python
df["day_with_missing_label"] = df["day"].astype("object").fillna("Unknown")
```

Use an explicit label only when it is meaningful to analyze missingness as its own group. Do not silently convert missing values into a valid category.

## 3. Strip Plots

### 3.1 Concept

A strip plot displays individual observations along a categorical axis. Each point represents one row. Since many observations can share the same category position, points may overlap.

Strip plots are useful when:

- The sample size is small or moderate.
- Individual observations matter.
- You want to see clusters, gaps, or unusual values.
- A summary-only plot would hide important detail.

### 3.2 Basic strip plot

```python
tips = sns.load_dataset("tips")

sns.stripplot(
    data=tips,
    x="day",
    y="total_bill"
)

plt.title("Total bill by day")
plt.xlabel("Day")
plt.ylabel("Total bill")
plt.show()
```

### 3.3 Jitter

`jitter` adds a small random displacement along the categorical axis so overlapping points become visible. It does not change the underlying measurement values.

```python
sns.stripplot(
    data=tips,
    x="day",
    y="total_bill",
    jitter=0.25,
    alpha=0.65
)
plt.show()
```

Jitter is a display technique. Do not interpret horizontal displacement as a meaningful numerical difference.

### 3.4 Hue and dodge

```python
sns.stripplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex",
    dodge=True,
    jitter=0.2,
    alpha=0.65
)
plt.show()
```

- `hue` separates groups by color.
- `dodge=True` shifts hue groups into separate positions within each category.
- `jitter` reduces point overlap.

### 3.5 Important stripplot parameters

| Parameter | Purpose |
|---|---|
| `data` | Input data |
| `x`, `y` | Categorical and numerical variables |
| `hue` | Additional grouping variable |
| `order` | Category order |
| `hue_order` | Hue category order |
| `jitter` | Amount of categorical-axis displacement |
| `dodge` | Separate hue groups within each category |
| `size` | Marker size |
| `alpha` | Transparency |
| `palette` | Category color mapping |
| `orient` | Plot orientation |

A strip plot can become difficult to read with thousands of observations. Use a sample, transparency, a swarm plot for manageable data, or a distribution summary.

## 4. Swarm Plots

### 4.1 Concept

A swarm plot displays individual observations while arranging points to reduce overlap. Unlike a strip plot's random jitter, the point positions are adjusted to avoid collisions as far as the layout permits.

Swarm plots are useful when individual values matter and the dataset is not too large.

### 4.2 Basic swarm plot

```python
sns.swarmplot(
    data=tips,
    x="day",
    y="total_bill",
    size=4
)

plt.title("Total bill distribution by day")
plt.show()
```

### 4.3 Grouped swarm plot

```python
sns.swarmplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex",
    dodge=True,
    size=3.5
)
plt.show()
```

### 4.4 Strip plot versus swarm plot

| Property | Strip plot | Swarm plot |
|---|---|---|
| Point placement | Random jitter | Collision-aware arrangement |
| Overlap | Can remain | Reduced where possible |
| Large datasets | Usually more scalable | Can become slow or crowded |
| Interpretation | Shows individual observations | Shows individual observations |
| Main trade-off | Overlap | Computation and limited display space |

Swarm plots can issue warnings when points cannot be placed without overlap. This is a limitation of the available plotting space, not necessarily a data error. Reduce marker size, use a subset, or switch to a box/violin plot.

## 5. Box Plots

### 5.1 Concept

A box plot summarizes a numerical distribution using quartiles and whiskers.

Let the ordered observations be:

$$
x_{(1)} \le x_{(2)} \le \cdots \le x_{(n)}
$$

The main components are:

- \(Q_1\): first quartile, or 25th percentile.
- \(Q_2\): median, or 50th percentile.
- \(Q_3\): third quartile, or 75th percentile.
- IQR: interquartile range.

$$
IQR = Q_3 - Q_1
$$

The box extends from \(Q_1\) to \(Q_3\), and the line inside the box represents the median.

### 5.2 Whiskers and potential outliers

Under the common Tukey rule, the lower and upper fences are:

$$
L = Q_1 - 1.5 \times IQR
$$

$$
U = Q_3 + 1.5 \times IQR
$$

Whiskers extend to the most extreme observed values within these fences. Values beyond the whiskers are plotted individually as potential outliers.

**Important:** A point beyond a whisker is not automatically an error. It is an observation that is unusual under this rule and should be investigated in context.

### 5.3 Basic box plot

```python
sns.boxplot(
    data=tips,
    x="day",
    y="total_bill"
)

plt.title("Total bill by day")
plt.show()
```

### 5.4 Grouped box plot

```python
sns.boxplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex"
)
plt.show()
```

### 5.5 Important boxplot parameters

| Parameter | Purpose |
|---|---|
| `data` | Input DataFrame |
| `x`, `y` | Category and numerical variable |
| `hue` | Additional grouping variable |
| `order` | Category order |
| `hue_order` | Hue order |
| `orient` | Plot orientation |
| `width` | Box width |
| `whis` | Whisker rule or percentile range |
| `fliersize` | Outlier marker size |
| `showfliers` | Show or hide points beyond whiskers |
| `linewidth` | Line width |
| `dodge` | Separate hue groups |

Changing `whis` changes the whisker definition. State the rule when the plot is used in a report.

### 5.6 Reading box plots correctly

When comparing categories, examine:

1. Median differences.
2. IQR differences.
3. Whisker lengths and asymmetry.
4. Potential outliers.
5. Overlap between groups.
6. Sample sizes.

A box plot does not show the full distribution shape. Two groups can have similar quartiles but very different multimodality or density structure.

## 6. Violin Plots

### 6.1 Concept

A violin plot combines a categorical layout with a smoothed density estimate. Its width represents the estimated density at different numerical values.

The underlying density estimate is based on kernel density estimation (KDE), introduced in Chapter 6. A violin plot is therefore sensitive to bandwidth and sample size.

### 6.2 Basic violin plot

```python
sns.violinplot(
    data=tips,
    x="day",
    y="total_bill"
)

plt.title("Total bill distribution by day")
plt.show()
```

### 6.3 Inner representations

The `inner` parameter controls the marks drawn inside each violin.

| `inner` | Display |
|---|---|
| `"box"` | Miniature box plot |
| `"quart"` | Quartile lines |
| `"point"` | Individual observations |
| `"stick"` | Small lines for observations |
| `None` | No internal marks |

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, inner in zip(axes, ["box", "quart", None]):
    sns.violinplot(
        data=tips,
        x="day",
        y="total_bill",
        inner=inner,
        ax=ax
    )
    ax.set_title(f"inner={inner}")

plt.tight_layout()
plt.show()
```

### 6.4 Split violins

A split violin can display two hue groups on opposite sides of the same category when the configuration supports it.

```python
sns.violinplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex",
    split=True,
    inner="quart"
)
plt.show()
```

Split violins are useful for compact comparisons, but ensure that the group assignment and legend are clear. For many hue levels, use separate panels instead.

### 6.5 Violin plot parameters

| Parameter | Purpose |
|---|---|
| `inner` | Internal marks |
| `split` | Split violins by hue groups |
| `bw_method` / `bw_adjust` | KDE bandwidth controls, depending on Seaborn version |
| `cut` | Extend the density beyond observed extrema by bandwidth multiples |
| `density_norm` | Normalize violin widths |
| `common_norm` | Normalize density across groups |
| `scale` / `scale_hue` | Older-version normalization parameters |
| `gridsize` | Density evaluation grid resolution |
| `width` | Maximum violin width |
| `order` | Category order |

Seaborn's violinplot API changed across versions. Newer versions use `density_norm` and `bw_method`/`bw_adjust`; older versions may expose `scale`, `scale_hue`, and `bw`. Check the installed version and its API documentation.

### 6.6 Violin normalization

Width normalization changes what the violin width communicates. Depending on the normalization setting, widths may be comparable across groups or scaled relative to each group's own distribution.

Do not assume that a wider violin always means a larger sample size. State the normalization choice and show group counts when sample size matters.

## 7. Boxen Plots

### 7.1 Concept

A boxen plot, also called a letter-value plot, extends the box plot by displaying additional quantile regions. It can reveal more distribution detail in large datasets, especially in the tails.

A standard box plot emphasizes the median and quartiles. A boxen plot recursively displays deeper quantile intervals, allowing the viewer to inspect more of the distribution without plotting every observation.

### 7.2 Basic boxen plot

```python
sns.boxenplot(
    data=tips,
    x="day",
    y="total_bill"
)

plt.title("Letter-value plot of total bill by day")
plt.show()
```

### 7.3 Grouped boxen plot

```python
sns.boxenplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex"
)
plt.show()
```

### 7.4 Important parameters

| Parameter | Purpose |
|---|---|
| `k_depth` | Controls the number/depth of quantile levels |
| `width` | Width of the boxen plot |
| `outlier_prop` | Controls outlier proportion behavior |
| `trust_alpha` | Confidence-related depth control |
| `showfliers` | Display points beyond the letter-value regions |
| `scale` | Older-version scaling option |
| `hue` | Compare additional groups |

Parameter availability can vary by Seaborn version. Consult the installed version's `boxenplot()` documentation.

### 7.5 Box plot versus boxen plot

| Feature | Box plot | Boxen plot |
|---|---|---|
| Main summary | Median and quartiles | Multiple quantile levels |
| Tail detail | Limited | More detailed |
| Readability | Familiar and compact | More complex |
| Typical use | General group comparison | Larger samples and distribution detail |
| Individual points | Usually only fliers | Not all observations |

## 8. Count Plots

### 8.1 Concept

A count plot displays the number of observations in each category. It is useful for checking class balance, customer segment sizes, product counts, and categorical feature frequencies.

### 8.2 Basic count plot

```python
sns.countplot(
    data=tips,
    x="day"
)

plt.title("Number of records by day")
plt.ylabel("Count")
plt.show()
```

### 8.3 Grouped count plot

```python
sns.countplot(
    data=tips,
    x="day",
    hue="sex"
)

plt.title("Records by day and sex")
plt.show()
```

### 8.4 Horizontal count plot

```python
sns.countplot(
    data=tips,
    y="day",
    order=["Thur", "Fri", "Sat", "Sun"]
)
plt.show()
```

Horizontal bars are often easier to read when category labels are long.

### 8.5 Count plot versus bar plot

| Function | Input | Main behavior |
|---|---|---|
| `sns.countplot()` | Raw categorical observations | Counts observations in each category |
| `sns.barplot()` | Categorical x and numerical y | Estimates a statistic of the numerical variable |

A count plot answers how many records belong to each category. A bar plot answers what a numerical summary looks like across categories. Do not use them interchangeably.

### 8.6 Category proportions

A count plot shows raw counts. When comparing groups of different sizes, proportions may be more informative.

```python
proportions = (
    tips.groupby("day", observed=False)
    .size()
    .div(len(tips))
    .rename("proportion")
    .reset_index()
)

sns.barplot(
    data=proportions,
    x="day",
    y="proportion"
)

plt.ylabel("Proportion of all records")
plt.title("Share of records by day")
plt.show()
```

For within-group proportions, calculate the denominator within each group. Always state the denominator: proportion of all records, proportion within a region, or proportion within a target class are different quantities.

## 9. Category Ordering, Hue, and Faceting

### 9.1 Consistent category order

```python
plan_order = ["Basic", "Standard", "Premium"]

sns.boxplot(
    data=df,
    x="plan",
    y="monthly_spend",
    order=plan_order
)
plt.show()
```

Use the same order in every plot that is intended to be compared.

### 9.2 Explicit hue order

```python
sns.violinplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex",
    hue_order=["Female", "Male"]
)
plt.show()
```

### 9.3 Faceting with categorical plots

Figure-level categorical functions such as `catplot()` support multiple panels.

```python
g = sns.catplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex",
    col="time",
    kind="box",
    height=4,
    aspect=1
)

g.set_axis_labels("Day", "Total bill")
g.set_titles("{col_name}")
plt.show()
```

`catplot()` can use categorical plot kinds such as `"strip"`, `"swarm"`, `"box"`, `"violin"`, `"boxen"`, `"point"`, `"bar"`, and `"count"`, subject to the relevant variable requirements.

## 10. Choosing the Right Categorical Plot

| Plot | Shows individual values? | Shows distribution summary? | Shows category counts? | Best use |
|---|---:|---:|---:|---|
| Strip | Yes | No | Indirectly | Small/moderate samples |
| Swarm | Yes | No | Indirectly | Individual values with reduced overlap |
| Box | Only potential fliers | Yes | No | Median, IQR, spread |
| Violin | No | Yes, smoothed density | No | Distribution shape and multimodality |
| Boxen | Usually not all values | Yes, multiple quantiles | No | Detailed quantile structure |
| Count | No | No | Yes | Category frequency |

A strong EDA workflow often combines a summary plot with an observation-level plot. For example, a box plot plus a strip plot can show both quartiles and individual data points.

## 11. Combining Categorical Plots

A box plot can be overlaid with a strip plot to provide both summary statistics and raw observations.

```python
fig, ax = plt.subplots(figsize=(9, 6))

sns.boxplot(
    data=tips,
    x="day",
    y="total_bill",
    showfliers=False,
    ax=ax
)

sns.stripplot(
    data=tips,
    x="day",
    y="total_bill",
    color="black",
    alpha=0.35,
    jitter=0.18,
    size=3,
    ax=ax
)

ax.set_title("Box plot with individual observations")
plt.tight_layout()
plt.show()
```

When overlaying plots, ensure that their category order, orientation, and hue positioning match. Avoid combining several dense layers that obscure each other.

## 12. Categorical Visualization for Machine-Learning EDA

Categorical plots are essential for understanding how features and target labels vary across groups.

### 12.1 Class balance

For a binary classification target:

```python
sns.countplot(
    data=df,
    x="converted"
)
plt.title("Target class distribution")
plt.show()
```

Inspect class imbalance before model training. A count plot reveals frequency but does not itself determine the correct resampling or evaluation strategy.

### 12.2 Numerical feature versus target class

```python
sns.boxplot(
    data=df,
    x="converted",
    y="monthly_spend"
)
plt.title("Monthly spend by conversion outcome")
plt.show()
```

This compares the distribution of a numerical feature across target classes. It may reveal differences in median, spread, or outliers.

### 12.3 Categorical feature versus target

```python
sns.countplot(
    data=df,
    x="plan",
    hue="converted"
)
plt.title("Conversion counts by plan")
plt.show()
```

Raw counts can be misleading when category sizes differ. Calculate within-category conversion rates as well:

```python
conversion_rate = (
    df.groupby("plan", observed=False)["converted"]
    .mean()
    .rename("conversion_rate")
    .reset_index()
)

sns.barplot(
    data=conversion_rate,
    x="plan",
    y="conversion_rate"
)
plt.ylim(0, 1)
plt.ylabel("Conversion rate")
plt.title("Conversion rate by plan")
plt.show()
```

For a binary target encoded as 0 and 1, the mean is the positive-class proportion. Confirm the encoding before interpreting it.

### 12.4 Leakage and split-aware EDA

When comparing training and test distributions, preserve the split and avoid using target information to make decisions that should be based only on training data. Use categorical plots to identify distribution shifts, rare categories, and missingness patterns, but do not tune preprocessing based on held-out test labels.

## 13. Common Mistakes and Best Practices

| Mistake | Why it is problematic | Better practice |
|---|---|---|
| Treating nominal categories as ordered | Implies a false ranking | Define a meaningful order or use nominal ordering |
| Ignoring missing category values | Hides data-quality patterns | Inspect missingness and document handling |
| Using swarm plots for huge datasets | Can be slow and crowded | Use strip with alpha or summary plots |
| Treating jitter as a real measurement | Jitter is only a display displacement | Interpret only the original numerical axis |
| Calling every boxplot flier an error | The 1.5 IQR rule is only a flagging convention | Investigate observations in context |
| Interpreting violin width without checking normalization | Width meaning depends on scaling | State normalization and group sizes |
| Comparing raw counts across unequal groups | Larger groups naturally have more counts | Compare within-group proportions when appropriate |
| Using inconsistent category order | Makes visual comparisons difficult | Set `order` and `hue_order` explicitly |
| Overloading hue groups | Creates cluttered legends and marks | Use facets or separate panels |
| Confusing countplot and barplot | They summarize different quantities | Choose based on the analytical question |

## 14. Code Reference: Essential Functions

| Function | Level | Main purpose |
|---|---|---|
| `sns.stripplot()` | Axes-level | Individual points with jitter |
| `sns.swarmplot()` | Axes-level | Individual points with collision-aware placement |
| `sns.boxplot()` | Axes-level | Quartile and whisker summary |
| `sns.violinplot()` | Axes-level | Smoothed distribution shape |
| `sns.boxenplot()` | Axes-level | Detailed quantile structure |
| `sns.countplot()` | Axes-level | Category counts |
| `sns.catplot()` | Figure-level | Categorical plots with faceting |

### 14.1 Reusable distribution comparison function

```python
def plot_category_distribution(
    data,
    category,
    value,
    kind="box",
    order=None,
    hue=None
):
    fig, ax = plt.subplots(figsize=(9, 6))

    plot_functions = {
        "strip": sns.stripplot,
        "swarm": sns.swarmplot,
        "box": sns.boxplot,
        "violin": sns.violinplot,
        "boxen": sns.boxenplot
    }

    if kind not in plot_functions:
        raise ValueError(
            f"Unsupported kind: {kind}. "
            f"Choose from {list(plot_functions)}"
        )

    plot_functions[kind](
        data=data,
        x=category,
        y=value,
        order=order,
        hue=hue,
        ax=ax
    )

    ax.set(
        title=f"{kind.title()} plot of {value} by {category}",
        xlabel=category,
        ylabel=value
    )

    fig.tight_layout()
    return fig, ax
```

Usage:

```python
fig, ax = plot_category_distribution(
    tips,
    category="day",
    value="total_bill",
    kind="box",
    order=["Thur", "Fri", "Sat", "Sun"]
)
plt.show()
```

## 15. Visual Reference Gallery

The following plots were generated with Seaborn using a deterministic synthetic dataset. The six PNG assets are included in the ZIP archive.

### 15.1 Strip plot with jitter and hue

![Strip plot](Seaborn_Chapter_09_Assets/stripplot_jittered.png)

### 15.2 Swarm plot

![Swarm plot](Seaborn_Chapter_09_Assets/swarmplot_points.png)

### 15.3 Box plot comparison

![Box plot](Seaborn_Chapter_09_Assets/boxplot_group_comparison.png)

### 15.4 Split violin plot

![Violin plot](Seaborn_Chapter_09_Assets/violinplot_split.png)

### 15.5 Boxen plot

![Boxen plot](Seaborn_Chapter_09_Assets/boxenplot_comparison.png)

### 15.6 Count plot

![Count plot](Seaborn_Chapter_09_Assets/countplot_grouped.png)

## 16. Exercises

### Conceptual Questions

1. What is the difference between nominal, ordinal, and binary variables?
2. When should you use a strip plot rather than a box plot?
3. How does jitter improve a strip plot, and why must it not be interpreted as data?
4. How does a swarm plot position points differently from a strip plot?
5. Define \(Q_1\), median, \(Q_3\), and IQR.
6. Explain the 1.5 IQR rule for boxplot whiskers.
7. Why is a potential outlier not necessarily an error?
8. How does a violin plot represent distribution shape?
9. Why does violin bandwidth matter?
10. How does a boxen plot extend the information in a standard box plot?
11. What is the difference between `countplot()` and `barplot()`?
12. Why should proportions sometimes be preferred over raw counts?

### Coding Exercises

13. Load `tips` and create a strip plot of total bill by day.
14. Add jitter, hue, and dodge to the strip plot.
15. Create a swarm plot and compare it with the strip plot.
16. Create a box plot of total bill by day and interpret the medians.
17. Change `whis` and observe how whiskers and fliers change.
18. Create a violin plot with `inner="quart"` and `inner="box"`.
19. Create a split violin plot by sex.
20. Create a boxen plot and compare its quantile detail with a box plot.
21. Create a count plot of day and meal time.
22. Calculate within-category proportions and visualize them.
23. Use `catplot()` to create faceted box plots.
24. Overlay a strip plot on a box plot.

### Analytical Exercises

25. Choose a real dataset with an ordinal feature and set the category order explicitly.
26. Compare a numerical feature across at least three categories.
27. Identify whether two categories differ in median, spread, or distribution shape.
28. Compare category counts and within-category proportions.
29. Inspect class balance in a classification dataset and describe its implications.
30. Write a short report explaining the strengths and limitations of each plot used.

## 17. Mini-Project: Categorical Feature Analysis for Customer Segmentation

### Objective

Analyze categorical features and compare numerical behavior across customer groups.

### Dataset

Use a customer dataset containing:

- At least two categorical columns.
- At least two numerical columns.
- One target or outcome column, if available.

Alternatively, use the synthetic dataset bundled in the visual references as a guide.

### Requirements

1. Inspect data types, missing categories, and category frequencies.
2. Identify nominal and ordinal variables.
3. Define explicit category ordering where appropriate.
4. Create a count plot for each important categorical feature.
5. Create strip or swarm plots for selected numerical features.
6. Create box and violin plots to compare numerical distributions.
7. Use boxen plots for a sufficiently large sample.
8. Compare target outcome counts and within-category rates.
9. Report group sample sizes and explain normalization choices.
10. Document outliers and limitations without automatically deleting unusual records.

### Deliverables

- A reproducible notebook or Python script.
- At least six labeled categorical visualizations.
- A concise interpretation of each plot.
- A data-quality and missingness summary.
- A short conclusion with limitations.

### Evaluation Rubric

| Criterion | Weight |
|---|---:|
| Data validation and category handling | 15% |
| Correct use of strip and swarm plots | 15% |
| Box, violin, and boxen plot interpretation | 25% |
| Count and proportion analysis | 15% |
| EDA interpretation and limitations | 20% |
| Code quality and reproducibility | 10% |
| **Total** | **100%** |

## 18. Chapter Summary

Categorical data visualization helps analyze category frequencies and compare numerical distributions across groups. Strip and swarm plots show individual observations; box plots summarize medians, quartiles, whiskers, and potential outliers; violin plots show smoothed density shape; boxen plots provide deeper quantile detail; and count plots summarize category frequencies.

The choice of plot depends on the question, sample size, number of groups, and need to show individual observations or statistical summaries. Category ordering, hue grouping, normalization, and group sample sizes must be handled consistently.

For machine-learning EDA, categorical plots are especially useful for class balance, feature-versus-target comparisons, rare categories, and group-level distribution shifts. Always distinguish raw counts from proportions and visual association from causal evidence.

## 19. Further Reading

- Seaborn documentation — Categorical tutorial: https://seaborn.pydata.org/tutorial/categorical.html
- Seaborn documentation — `stripplot`: https://seaborn.pydata.org/generated/seaborn.stripplot.html
- Seaborn documentation — `swarmplot`: https://seaborn.pydata.org/generated/seaborn.swarmplot.html
- Seaborn documentation — `boxplot`: https://seaborn.pydata.org/generated/seaborn.boxplot.html
- Seaborn documentation — `violinplot`: https://seaborn.pydata.org/generated/seaborn.violinplot.html
- Seaborn documentation — `boxenplot`: https://seaborn.pydata.org/generated/seaborn.boxenplot.html
- Seaborn documentation — `countplot`: https://seaborn.pydata.org/generated/seaborn.countplot.html
- Seaborn documentation — `catplot`: https://seaborn.pydata.org/generated/seaborn.catplot.html
