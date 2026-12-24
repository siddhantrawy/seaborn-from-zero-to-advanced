# Chapter 8: Relationship Visualization — Scatter Plots and Line Plots

## Chapter Promise

By the end of this chapter, you will be able to investigate how numerical variables relate to one another using scatter plots, line plots, semantic encodings, grouped comparisons, and carefully interpreted trend lines in Seaborn.

## Learning Objectives

After completing this chapter, you will be able to:

1. Distinguish relationship visualization from univariate and bivariate distribution visualization.
2. Create scatter plots with `sns.scatterplot()` and the figure-level `sns.relplot()`.
3. Encode categories and additional variables using `hue`, `style`, and `size`.
4. Interpret overplotting, nonlinear patterns, clusters, heteroscedasticity, and influential observations.
5. Create line plots with `sns.lineplot()` for ordered or continuous x-axes.
6. Understand how Seaborn aggregates repeated observations and displays uncertainty intervals.
7. Control line estimators, error bars, sorting, markers, and grouping.
8. Add regression trend lines with `sns.regplot()` when a linear summary is appropriate.
9. Choose between scatter plots, line plots, and faceted relational plots.
10. Apply relationship visualization to exploratory data analysis and machine-learning feature analysis without making unsupported causal claims.

## 1. Introduction: What Is Relationship Visualization?

Chapter 6 studied the distribution of one numerical variable. Chapter 7 studied the joint distribution of two numerical variables: where paired observations are concentrated. This chapter asks a different question:

**How does one variable change as another variable changes, and what structure exists in their paired values?**

Examples include:

- Does exam score tend to increase as study time increases?
- How does revenue evolve over time?
- Does temperature relate to energy consumption?
- Does the relationship between two measurements differ across customer segments?
- Is the association linear, nonlinear, weak, strong, or different across subgroups?

Relationship visualization emphasizes the arrangement and behavior of paired observations, not merely the density of points. Scatter plots show individual pairs; line plots emphasize ordered progression or aggregated trends.

Let \(X\) and \(Y\) be two variables observed together:

$$
\{(x_i,y_i)\}_{i=1}^{n}
$$

A relationship plot displays these pairs or summarizes them in a meaningful order. A visible pattern can motivate further statistical analysis, but a plot alone does not establish causality.

### 1.1 Distribution visualization versus relationship visualization

| Goal | Typical plot | Main question |
|---|---|---|
| Univariate distribution | Histogram, KDE, ECDF | How is one variable distributed? |
| Bivariate distribution | 2D histogram, bivariate KDE | Where are paired observations concentrated? |
| Relationship | Scatter plot | How does \(Y\) vary with \(X\)? |
| Ordered trend | Line plot | How does a value evolve over an ordered axis? |

A scatter plot and a 2D histogram can use the same two columns, but they emphasize different properties. A scatter plot preserves individual observations; a 2D histogram bins them and emphasizes local concentration.

## 2. Scatter Plots

### 2.1 Concept

A scatter plot represents each observation as a point:

$$
(x_i,y_i)
$$

The horizontal position represents \(X\), and the vertical position represents \(Y\). The arrangement can reveal:

- Positive or negative association.
- Linear or nonlinear patterns.
- Clusters and subpopulations.
- Outliers and unusual observations.
- Changing variability across the range of \(X\).
- Gaps, saturation, thresholds, or ceiling effects.

A scatter plot is usually the first plot to inspect when both variables are numerical and individual observations matter.

### 2.2 Basic scatter plot with `sns.scatterplot()`

```python
import seaborn as sns
import matplotlib.pyplot as plt

# Reproducible example data
tips = sns.load_dataset("tips")

fig, ax = plt.subplots(figsize=(8, 6))

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    ax=ax
)

ax.set(
    title="Tip amount versus total bill",
    xlabel="Total bill",
    ylabel="Tip"
)

plt.tight_layout()
plt.show()
```

The code uses Seaborn's example dataset. If it is not cached locally, `sns.load_dataset()` may require an internet connection. For a fully offline example, create a DataFrame from a local CSV or use the synthetic-data example later in this chapter.

### 2.3 Main scatterplot parameters

| Parameter | Purpose | Example |
|---|---|---|
| `data` | Input DataFrame or compatible data | `data=df` |
| `x` | Variable mapped to horizontal position | `x="age"` |
| `y` | Variable mapped to vertical position | `y="income"` |
| `hue` | Map a variable to color | `hue="segment"` |
| `style` | Map a variable to marker shape | `style="segment"` |
| `size` | Map a variable to marker size | `size="sales"` |
| `sizes` | Minimum and maximum marker sizes or mapping | `sizes=(20, 180)` |
| `palette` | Color mapping | `palette="viridis"` |
| `markers` | Marker mapping or marker choice | `markers=True` |
| `alpha` | Marker transparency | `alpha=0.6` |
| `s` | Marker area in points squared | `s=50` |
| `legend` | Control legend display | `legend="brief"` |

Use `alpha` to reduce visual saturation when many points overlap. Avoid making markers so transparent that isolated observations become difficult to see.

### 2.4 Interpreting common scatter patterns

**Positive association:** Higher values of \(X\) tend to occur with higher values of \(Y\).

**Negative association:** Higher values of \(X\) tend to occur with lower values of \(Y\).

**No obvious association:** The points do not show a clear systematic pattern. This does not prove statistical independence.

**Nonlinear association:** The relationship follows a curve or another non-straight pattern.

**Clusters:** Distinct groups of observations occupy different regions. Clusters may represent subpopulations, but domain evidence is needed to identify them.

**Heteroscedasticity:** The spread of \(Y\) changes across values of \(X\). For example, variability may increase as \(X\) increases.

**Outliers:** Some observations lie far from the dominant pattern. Verify them in the source data before deciding whether they are errors.

## 3. Semantic Encodings: Hue, Style, and Size

A scatter plot can display more than two variables by mapping additional variables to visual properties. Seaborn calls these mappings semantic variables.

### 3.1 Hue: color represents a variable

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    palette="Set2",
    alpha=0.75
)

plt.title("Bill and tip relationship by meal time")
plt.show()
```

Use `hue` when group membership is important. For a categorical variable, each category receives a color. For a numerical variable, Seaborn can use a continuous color mapping.

### 3.2 Style: marker shape represents a variable

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    style="smoker",
    hue="time",
    s=75,
    alpha=0.8
)

plt.title("Bill and tip relationship by time and smoking status")
plt.show()
```

Marker shape provides a second visual channel. It is especially useful when a plot may be printed in grayscale or viewed by people who have difficulty distinguishing some colors.

### 3.3 Size: marker area represents a variable

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    size="size",
    sizes=(25, 180),
    hue="time",
    alpha=0.7
)

plt.title("Bill and tip relationship with party size")
plt.show()
```

Size encoding should be used carefully. People compare marker areas imperfectly, and a wide size range can dominate the plot. Use a legend and select a restrained size range.

### 3.4 Redundant encoding

Mapping the same category to both `hue` and `style` can improve accessibility and reduce ambiguity:

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    style="time",
    palette="Dark2",
    s=75
)
plt.show()
```

Redundant encoding is useful when the category distinction is central. Do not add every available semantic mapping: too many colors, shapes, and sizes make the plot harder to interpret.

## 4. Overplotting and Dense Data

Overplotting occurs when many points occupy the same or nearby screen locations. It can hide density, make groups appear smaller than they are, and conceal individual observations.

### 4.1 Transparency

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    alpha=0.25,
    s=35
)
plt.title("Scatter plot with transparency")
plt.show()
```

Darker regions can indicate overlapping points, but transparency is not a precise density scale.

### 4.2 Smaller markers

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    s=18,
    alpha=0.5
)
plt.show()
```

Smaller markers can reveal more of the point cloud. They may be difficult to see on high-resolution screens or in printed output.

### 4.3 Sampling

For extremely large datasets, a reproducible random sample may make the relationship easier to inspect:

```python
sample = tips.sample(
    n=min(1000, len(tips)),
    random_state=42
)

sns.scatterplot(
    data=sample,
    x="total_bill",
    y="tip",
    alpha=0.5
)
plt.show()
```

Sampling can omit rare but important cases. Preserve the full dataset for analysis and document the sampling strategy.

### 4.4 When a scatter plot is not enough

For very dense data, consider:

- A 2D histogram or hexagonal binning for local concentration (Chapter 7).
- A KDE overlay for a smooth density summary (Chapter 7).
- A sample plus a density representation.
- Faceting to separate meaningful groups.

Do not switch to a density plot if the individual outliers are the main analytical target.

## 5. Figure-Level Relational Plots: `sns.relplot()`

`sns.relplot()` is a figure-level interface for relational plots. It supports scatter and line plot kinds and can create multiple panels through `row` and `col`.

### 5.1 Basic relplot

```python
g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    kind="scatter",
    height=5,
    aspect=1.3
)

g.set_axis_labels("Total bill", "Tip")
g.fig.suptitle("Bill and tip relationship", y=1.03)
plt.show()
```

### 5.2 Faceting by category

```python
g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="smoker",
    col="time",
    kind="scatter",
    height=4,
    aspect=1
)

g.set_axis_labels("Total bill", "Tip")
g.set_titles("{col_name}")
plt.show()
```

Faceting creates separate axes for categories. It can be easier to compare relationships across panels than to interpret many overlapping colors in one plot.

### 5.3 Shared axes

When comparing panels, shared axis limits help preserve visual comparability. If each panel uses its own limits, identical visual slopes or spreads may represent different numerical changes.

Use `facet_kws` or the relevant grid options to control sharing when needed. Always inspect the actual axis limits before making cross-panel claims.

## 6. Line Plots

### 6.1 What is a line plot?

A line plot connects values in an ordered sequence. It is especially useful when the horizontal axis has a meaningful order, such as:

- Time or date.
- Sequential experiment number.
- Ordered process stage.
- Distance along a route.
- A numerical parameter evaluated in sorted order.

A line implies continuity or an ordered progression between adjacent observations. Do not connect arbitrary categories or unordered observations merely because they appear in a DataFrame.

### 6.2 Basic line plot with `sns.lineplot()`

```python
flights = sns.load_dataset("flights")

sns.lineplot(
    data=flights,
    x="year",
    y="passengers",
    marker="o"
)

plt.title("Air passengers over time")
plt.xlabel("Year")
plt.ylabel("Passengers")
plt.show()
```

This dataset contains multiple monthly records per year. By default, `lineplot()` estimates an aggregate for repeated x-values. The resulting yearly line is therefore not simply a connection of every monthly observation.

### 6.3 Line plot with date values

```python
# Assume df contains one row per date.
sns.lineplot(
    data=df,
    x="date",
    y="revenue",
    marker="o",
    estimator=None
)

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

For raw observations, `estimator=None` disables aggregation. Ensure that the data are sorted by the x variable before plotting, especially when the observations are not already in chronological order.

## 7. Aggregation and Estimation in `lineplot()`

One of the most important behaviors of `sns.lineplot()` is its treatment of repeated x-values.

Suppose a dataset contains several observations for each date. Seaborn can estimate a summary for each date and display an uncertainty interval.

### 7.1 Default estimator

By default, `lineplot()` typically estimates the mean for repeated x-values and displays an uncertainty interval. This is useful when repeated measurements represent samples from a population.

Conceptually, for x-value \(x_j\) with \(m_j\) observations:

$$
\bar y_j = \frac{1}{m_j}\sum_{i=1}^{m_j} y_{ij}
$$

The line connects the estimated values \(\bar y_j\).

### 7.2 Disable aggregation with `estimator=None`

```python
sns.lineplot(
    data=df,
    x="date",
    y="revenue",
    estimator=None,
    errorbar=None
)
plt.show()
```

Use this when each x-value has one observation or when you explicitly want to display individual ordered observations. If multiple observations share the same x-value, connecting all raw points can produce ambiguous or tangled lines.

### 7.3 Choose another estimator

```python
sns.lineplot(
    data=df,
    x="date",
    y="revenue",
    estimator="median",
    errorbar=None
)
plt.show()
```

An estimator such as the median can be useful when repeated observations are skewed or contain outliers. Seaborn also accepts compatible callable estimators.

### 7.4 Uncertainty intervals with `errorbar`

Modern Seaborn versions use the `errorbar` parameter. Common choices include:

| Setting | Meaning |
|---|---|
| `errorbar=("ci", 95)` | Bootstrap confidence interval for the estimator |
| `errorbar=("pi", 95)` | Prediction interval for observations |
| `errorbar=("se", 2)` | Two standard errors |
| `errorbar=("sd", 1)` | One standard deviation |
| `errorbar=None` | No uncertainty band or interval |

The exact interpretation depends on the estimator and interval method. A confidence interval for the mean is not the same as the spread of individual observations.

```python
sns.lineplot(
    data=df,
    x="date",
    y="revenue",
    estimator="mean",
    errorbar=("ci", 95)
)
plt.show()
```

Bootstrap intervals can be computationally expensive for large datasets. Use `n_boot` to control the number of bootstrap resamples when appropriate.

### 7.5 Important lineplot parameters

| Parameter | Purpose |
|---|---|
| `data` | Input data |
| `x`, `y` | Horizontal and vertical variables |
| `hue` | Separate lines by color |
| `style` | Separate lines by line style or marker |
| `size` | Map a variable to line width |
| `estimator` | Aggregate repeated observations at each x |
| `errorbar` | Display uncertainty intervals |
| `n_boot` | Number of bootstrap resamples |
| `sort` | Sort observations by x before connecting |
| `markers` | Display markers at observations or estimates |
| `dashes` | Control dash patterns |
| `units` | Draw separate lines for sampling units without aggregating them |
| `legend` | Control legend display |

## 8. Multiple Lines and Grouped Trends

### 8.1 Grouped line plot using hue

```python
sns.lineplot(
    data=df,
    x="date",
    y="revenue",
    hue="region",
    marker="o",
    errorbar=None
)

plt.title("Revenue trend by region")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

Each region receives a separate line. Use `hue` when the groups need distinct colors.

### 8.2 Style and marker semantics

```python
sns.lineplot(
    data=df,
    x="date",
    y="revenue",
    hue="region",
    style="region",
    markers=True,
    dashes=False,
    errorbar=None
)
plt.show()
```

Using both color and line style can make group distinctions more robust. If there are many groups, the legend and plot may become crowded.

### 8.3 Separate sampling units with `units`

If repeated measurements belong to individual entities, `units` can draw one line per entity without aggregating them into a single mean line.

```python
sns.lineplot(
    data=df,
    x="date",
    y="revenue",
    units="store_id",
    estimator=None,
    hue="region",
    alpha=0.25,
    legend=False
)
plt.show()
```

This example assumes that `store_id` exists and identifies repeated measurements from the same store. Do not use `units` as a substitute for a meaningful group variable; it represents individual sampling units.

## 9. Regression Trend Lines: `regplot()`

A scatter plot shows observed pairs. A regression trend line summarizes a specified model relationship.

### 9.1 Basic linear trend

```python
sns.regplot(
    data=tips,
    x="total_bill",
    y="tip",
    scatter_kws={"alpha": 0.45},
    line_kws={"color": "black"}
)

plt.title("Linear trend between bill and tip")
plt.show()
```

A simple linear model is:

$$
Y_i = \beta_0 + \beta_1 X_i + \varepsilon_i
$$

where:

- \(\beta_0\) is the intercept.
- \(\beta_1\) is the slope.
- \(\varepsilon_i\) is the error term.

The fitted line summarizes the average linear trend under the model assumptions. It does not prove that changing \(X\) causes \(Y\) to change.

### 9.2 Confidence interval and `ci` compatibility

Current Seaborn versions use `ci` in some older examples and `regplot()` still exposes `ci` in its API, while `lineplot()` uses `errorbar`. Check the documentation for the installed version before copying older code between functions.

```python
sns.regplot(
    data=tips,
    x="total_bill",
    y="tip",
    ci=95,
    n_boot=1000
)
plt.show()
```

The shaded band represents uncertainty around the estimated regression fit, not the range containing 95% of individual observations.

### 9.3 Nonlinear trends

A straight line can be misleading when the relationship is nonlinear. `regplot()` supports polynomial terms through `order`.

```python
sns.regplot(
    data=tips,
    x="total_bill",
    y="tip",
    order=2,
    scatter_kws={"alpha": 0.4}
)
plt.show()
```

Higher-order polynomials can overfit and behave poorly outside the observed range. Use them as exploratory summaries, not automatic evidence of a true functional form.

### 9.4 When not to add a regression line

Avoid adding a single regression line when:

- The relationship is strongly nonlinear.
- Distinct groups have different relationships.
- The data are time ordered and serial dependence matters.
- The x-variable is categorical or not meaningfully continuous.
- Outliers dominate the fitted line.
- The purpose is only to show individual observations.

## 10. Synthetic Offline Example: Complete Relationship Workflow

The following example creates a deterministic dataset and does not require downloading a Seaborn dataset.

```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
n = 400

study_hours = rng.uniform(0.5, 10, n)
sleep_hours = rng.normal(7, 1.1, n).clip(3.5, 10)

exam_score = (
    28
    + 6.2 * study_hours
    + 2.1 * (sleep_hours - 7)
    + rng.normal(0, 8, n)
).clip(0, 100)

df = pd.DataFrame({
    "study_hours": study_hours,
    "sleep_hours": sleep_hours,
    "exam_score": exam_score
})

df["study_group"] = pd.cut(
    df["study_hours"],
    bins=[0, 5, 7.5, 11],
    labels=["Low study", "Moderate study", "High study"]
)
```

### 10.1 Scatter plot with trend

```python
fig, ax = plt.subplots(figsize=(8, 6))

sns.scatterplot(
    data=df,
    x="study_hours",
    y="exam_score",
    hue="study_group",
    alpha=0.65,
    ax=ax
)

sns.regplot(
    data=df,
    x="study_hours",
    y="exam_score",
    scatter=False,
    ci=95,
    color="black",
    ax=ax
)

ax.set(
    title="Study time and exam score",
    xlabel="Study hours",
    ylabel="Exam score"
)

plt.tight_layout()
plt.show()
```

### 10.2 Add another variable through size

```python
sns.scatterplot(
    data=df,
    x="study_hours",
    y="exam_score",
    hue="study_group",
    size="sleep_hours",
    sizes=(25, 150),
    alpha=0.7
)
plt.show()
```

### 10.3 Facet by group

```python
g = sns.relplot(
    data=df,
    x="study_hours",
    y="exam_score",
    col="study_group",
    col_order=["Low study", "Moderate study", "High study"],
    kind="scatter",
    height=3.5,
    aspect=1
)

g.set_axis_labels("Study hours", "Exam score")
g.set_titles("{col_name}")
plt.show()
```

Interpretation must remain cautious: the synthetic data were generated with a study-hours contribution, but real observational data may contain confounding variables, selection effects, and measurement error.

## 11. Choosing the Right Relationship Plot

| Analytical situation | Recommended plot | Reason |
|---|---|---|
| Two numerical variables, individual pairs matter | Scatter plot | Preserves each observation |
| Additional categorical groups | Scatter with `hue` or facets | Shows subgroup differences |
| Additional numerical variable | Scatter with `size` or continuous `hue` | Adds a third visual dimension |
| Ordered time or sequence | Line plot | Emphasizes progression |
| Repeated measurements at each x | Aggregated line plot with interval | Summarizes repeated observations |
| One line per entity | Line plot with `units` and `estimator=None` | Preserves entity trajectories |
| Approximate linear trend | Scatter plus `regplot` | Adds a fitted linear summary |
| Very dense paired data | 2D histogram or hexbin | Reduces overplotting; see Chapter 7 |
| Several groups with different patterns | Faceted `relplot` | Reduces overlap and supports comparison |

## 12. Common Mistakes and Best Practices

| Mistake | Why it is problematic | Better practice |
|---|---|---|
| Connecting unordered observations with lines | Implies a sequence that does not exist | Use scatter for unordered pairs |
| Ignoring overplotting | Hides observations and group structure | Use alpha, smaller markers, sampling, or density plots |
| Adding too many semantic variables | Creates an unreadable legend and visual encoding | Use only meaningful mappings |
| Treating correlation as causation | Observational association does not establish causal effect | Use causal design and appropriate analysis |
| Using a line plot without checking aggregation | Repeated x-values may be summarized unexpectedly | Set `estimator` and `errorbar` explicitly |
| Comparing lines with different axis ranges | Visual slopes can be misleading | Use common axes for comparison |
| Treating a confidence band as individual spread | Confuses uncertainty in an estimate with data variability | Label the interval type |
| Fitting a straight line to a nonlinear pattern | Hides curvature and may mislead | Inspect residuals and consider appropriate models |
| Ignoring time order | Can create false or confusing trajectories | Sort by time and validate timestamps |
| Using a regression line on grouped data without checking groups | Aggregate trends can conceal subgroup patterns | Inspect group-specific relationships |

## 13. Code Reference: Essential Functions

| Function | Level | Main purpose |
|---|---|---|
| `sns.scatterplot()` | Axes-level | Plot individual numerical pairs |
| `sns.lineplot()` | Axes-level | Plot ordered or aggregated trends |
| `sns.relplot()` | Figure-level | Build scatter or line plots with facets |
| `sns.regplot()` | Axes-level | Add a regression fit to a scatter plot |
| `sns.lmplot()` | Figure-level | Regression plots with grouping and facets |

### 13.1 Reusable scatter plotting function

```python
def plot_relationship(data, x, y, hue=None, alpha=0.65):
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.scatterplot(
        data=data,
        x=x,
        y=y,
        hue=hue,
        alpha=alpha,
        ax=ax
    )

    ax.set(
        title=f"Relationship: {x} vs {y}",
        xlabel=x,
        ylabel=y
    )

    fig.tight_layout()
    return fig, ax
```

### 13.2 Reusable line plotting function

```python
def plot_trend(data, x, y, hue=None, estimator="mean", errorbar=None):
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.lineplot(
        data=data,
        x=x,
        y=y,
        hue=hue,
        estimator=estimator,
        errorbar=errorbar,
        marker="o",
        ax=ax
    )

    ax.set(
        title=f"Trend: {y} over {x}",
        xlabel=x,
        ylabel=y
    )

    fig.tight_layout()
    return fig, ax
```

The line function assumes that the selected x-variable is ordered or otherwise meaningful for connecting adjacent values. Choose `estimator=None` when the plot should show raw observations rather than grouped estimates.

## 14. Visual Reference Gallery

The following plots were generated with Seaborn from deterministic synthetic datasets. The images are bundled with this Markdown file in the ZIP archive.

### 14.1 Scatter plot with fitted trend

![Scatter plot with trend](Seaborn_Chapter_08_Assets/scatterplot_with_trend.png)

### 14.2 Scatter plot with hue and size semantics

![Scatter plot hue and size](Seaborn_Chapter_08_Assets/scatterplot_hue_size.png)

### 14.3 Redundant hue and style encoding

![Scatter plot hue and style](Seaborn_Chapter_08_Assets/scatterplot_hue_style.png)

### 14.4 Line plot with grouped time trends and intervals

![Line plot time series](Seaborn_Chapter_08_Assets/lineplot_time_series_ci.png)

### 14.5 Line plot with grouped estimator

![Line plot grouped estimator](Seaborn_Chapter_08_Assets/lineplot_grouped_estimator.png)

### 14.6 Faceted scatter plots

![Faceted relational scatter plots](Seaborn_Chapter_08_Assets/relplot_faceted_scatter.png)

## 15. Exercises

### Conceptual Questions

1. What is relationship visualization, and how does it differ from bivariate distribution visualization?
2. What does each point represent in a scatter plot?
3. Explain positive, negative, nonlinear, and weak association.
4. What is overplotting? Name three ways to reduce it.
5. Explain the difference between `hue`, `style`, and `size`.
6. Why can a line plot be misleading for unordered observations?
7. What happens when `lineplot()` receives repeated x-values?
8. What is the difference between a confidence interval and a prediction interval?
9. Why does a regression line not establish causality?
10. When is faceting preferable to using many colors in one plot?

### Coding Exercises

11. Load the `tips` dataset and create a scatter plot of total bill versus tip.
12. Encode `smoker` using `hue` and `time` using `style`.
13. Encode party size using marker size and explain the legend.
14. Create a scatter plot with low alpha and compare it with an opaque plot.
15. Create a faceted scatter plot by meal time.
16. Load the `flights` dataset and create a line plot of passengers over year.
17. Plot monthly passenger counts over time using a proper ordered time axis.
18. Compare `estimator="mean"` and `estimator="median"` on repeated measurements.
19. Plot grouped lines with and without uncertainty intervals.
20. Create one line per entity using `units` and `estimator=None`.
21. Add a linear trend line using `regplot()`.
22. Compare a linear fit with a second-order polynomial fit and discuss overfitting risk.

### Analytical Exercises

23. Select two numerical features from a real dataset and describe the visible relationship.
24. Identify whether the relationship changes across a categorical subgroup.
25. Find a dataset with repeated time observations and distinguish raw trajectories from aggregated trends.
26. Identify possible outliers and validate them against the source records.
27. Write a short report explaining what your plots establish and what they cannot establish.

## 16. Mini-Project: Relationship Analysis Report

### Objective

Investigate how two numerical variables relate to each other and whether the relationship differs across groups or changes over an ordered axis.

### Dataset

Use a real dataset with at least two numerical variables and one categorical variable. For the line-plot component, use a dataset with a meaningful ordered variable such as date, month, or experiment sequence.

### Requirements

1. Inspect column types, missing values, and measurement units.
2. Create a basic scatter plot.
3. Add at least one meaningful semantic encoding.
4. Investigate overplotting and select an appropriate mitigation.
5. Create a faceted comparison across a meaningful group.
6. Create a line plot for an ordered variable.
7. Explain whether repeated x-values are aggregated or plotted as raw observations.
8. Add a regression trend only if a linear summary is justified.
9. Identify outliers, nonlinear patterns, or group differences.
10. Write a report that distinguishes association from causation.

### Deliverables

- A reproducible notebook or Python script.
- At least five labeled visualizations.
- A short interpretation of each plot.
- A record of aggregation, uncertainty, and sampling choices.
- A limitations section.

### Evaluation Rubric

| Criterion | Weight |
|---|---:|
| Data validation and preparation | 15% |
| Scatter plot quality and interpretation | 20% |
| Semantic encoding and group comparison | 15% |
| Correct line plot and aggregation choices | 20% |
| Statistical interpretation and limitations | 20% |
| Code quality and reproducibility | 10% |
| **Total** | **100%** |

## 17. Chapter Summary

Relationship visualization focuses on how paired variables behave across observations or along an ordered axis. Scatter plots preserve individual pairs and reveal association patterns, clusters, outliers, nonlinear structure, and changing variability. Semantic mappings such as `hue`, `style`, and `size` add information, but excessive encoding can make a plot difficult to read.

Line plots connect values in a meaningful order and are particularly useful for time series and sequential measurements. Seaborn's `lineplot()` can aggregate repeated x-values and display uncertainty intervals. The analyst must understand and control `estimator`, `errorbar`, `units`, and sorting behavior.

Regression trend lines can summarize a specified model, but they do not establish causality. Always inspect the raw observations, subgroup patterns, and model assumptions before drawing conclusions.

## 18. Further Reading

- Seaborn documentation — `scatterplot`: https://seaborn.pydata.org/generated/seaborn.scatterplot.html
- Seaborn documentation — `lineplot`: https://seaborn.pydata.org/generated/seaborn.lineplot.html
- Seaborn documentation — `relplot`: https://seaborn.pydata.org/generated/seaborn.relplot.html
- Seaborn documentation — `regplot`: https://seaborn.pydata.org/generated/seaborn.regplot.html
- Seaborn tutorial — Visualizing statistical relationships: https://seaborn.pydata.org/tutorial/relational.html

