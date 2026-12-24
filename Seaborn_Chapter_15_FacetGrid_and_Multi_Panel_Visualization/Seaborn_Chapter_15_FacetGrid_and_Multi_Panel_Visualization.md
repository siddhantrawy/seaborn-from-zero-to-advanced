# Chapter 15: FacetGrid and Multi-Panel Visualization

## Chapter promise

Master Seaborn's `FacetGrid` and figure-level faceting workflow to create consistent, interpretable multi-panel visualizations for comparing distributions, relationships, and statistical patterns across subgroups.

## Learning Objectives

By the end of this chapter, you will be able to:

1. Explain faceting, small multiples, and the analytical value of multi-panel figures.
2. Construct `FacetGrid` objects with `row`, `col`, `hue`, ordering, and axis-sharing controls.
3. Use `map()` and `map_dataframe()` correctly and understand their differences.
4. Add legends, titles, axis labels, reference lines, and annotations across facets.
5. Use `relplot()`, `displot()`, `catplot()`, and `lmplot()` as higher-level faceting interfaces.
6. Choose shared or independent axes based on the comparison objective.
7. Diagnose common problems involving legends, categorical order, missing values, empty panels, and over-faceting.
8. Design publication-quality small multiples with consistent scales and clear visual hierarchy.

## 1. Why Multi-Panel Visualization?

A single plot can become crowded when it contains many categories. Faceting solves this by splitting data into subsets and drawing one panel per subset while keeping the visual grammar consistent.

A collection of related panels is commonly called **small multiples**. Each panel answers the same visual question for a different group.

Examples include comparing revenue-versus-sessions relationships across regions, latency distributions across device types, conversion rates across acquisition channels, and satisfaction across multiple customer dimensions.

Faceting is not merely a layout technique. It is an analytical method for exposing heterogeneity that may be hidden by pooled summaries.

## 2. Dataset for This Chapter

The examples use a reproducible synthetic analytics dataset. Each row represents one observation, with dimensions for month, acquisition channel, region, and device.

```python
import numpy as np
import pandas as pd
import seaborn as sns

rng = np.random.default_rng(1501)
n = 720

df = pd.DataFrame({
    "Month": rng.choice(["Jan", "Feb", "Mar", "Apr", "May", "Jun"], n),
    "Channel": rng.choice(["Organic", "Paid", "Referral"], n),
    "Region": rng.choice(["North", "South", "West"], n),
    "Device": rng.choice(["Desktop", "Mobile", "Tablet"], n)
})

month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
month_idx = pd.Categorical(
    df["Month"], categories=month_order, ordered=True
).codes.astype(float)

channel_effect = df["Channel"].map({
    "Organic": 0.0, "Paid": 1.2, "Referral": 0.6
}).to_numpy()

df["Sessions"] = np.maximum(
    10, rng.normal(180 + month_idx * 9 + channel_effect * 18, 35, n)
)
df["Conversion Rate"] = np.clip(
    rng.normal(0.045 + channel_effect * 0.012 + month_idx * 0.001, 0.012, n),
    0.005, 0.15
)
df["Revenue"] = np.maximum(
    1, df["Sessions"] * df["Conversion Rate"] * rng.normal(42, 8, n)
)

print(df.head())
print(df.groupby(["Region", "Device"], observed=True).size())
```

For reproducibility, the random seed is fixed. In a real analysis, inspect the observational unit, category levels, missingness, and group sizes before building a grid.

## 3. Faceting Fundamentals

A `FacetGrid` maps subsets of a dataset to a matrix of axes.

- `col` creates columns for levels of a categorical variable.
- `row` creates rows for levels of a categorical variable.
- `hue` maps another variable to visual semantics, usually color, within each panel.

A conceptual grid with `row="Region"` and `col="Device"` creates one panel for each region-device combination.

### 3.1 FacetGrid Constructor

```python
g = sns.FacetGrid(
    data=df,
    row="Region",
    col="Device",
    hue="Channel",
    height=3,
    aspect=1.2,
    sharex=True,
    sharey=True
)
```

| Parameter | Purpose |
|---|---|
| `data` | DataFrame containing the variables |
| `row` | Variable that defines grid rows |
| `col` | Variable that defines grid columns |
| `hue` | Variable mapped to color within panels |
| `row_order` | Explicit order of row levels |
| `col_order` | Explicit order of column levels |
| `hue_order` | Explicit order of hue levels |
| `palette` | Palette or mapping for hue levels |
| `height` | Height of each facet in inches |
| `aspect` | Width-to-height ratio of each facet |
| `sharex` | Share x-axis limits and ticks across facets |
| `sharey` | Share y-axis limits and ticks across facets |
| `col_wrap` | Wrap column facets into multiple rows; cannot be combined with `row` |
| `margin_titles` | Display row labels as margin titles |
| `dropna` | Whether to drop missing observations for grid construction |
| `despine` | Remove top and right spines |

`FacetGrid` is a grid object. It creates the axes and manages the relationship between data subsets and panels; plotting functions are mapped onto the grid afterward.

## 4. Mapping Functions onto Facets

There are two commonly used mapping methods: `map()` and `map_dataframe()`.

### 4.1 `map()`

`map()` passes selected variable columns to the plotting function as positional arguments. The function should accept the data arrays in the order supplied.

```python
g = sns.FacetGrid(
    df,
    col="Device",
    hue="Channel",
    palette="Set2",
    height=3.5
)

g.map(
    plt.scatter,
    "Sessions",
    "Revenue",
    alpha=0.55,
    s=22
)

g.add_legend()
g.set_axis_labels("Sessions", "Revenue")
g.set_titles("Device: {col_name}")
plt.show()
```

This is useful with functions that accept positional `x` and `y` arrays, including many Matplotlib functions.

### 4.2 `map_dataframe()`

`map_dataframe()` passes each facet's subset as a DataFrame using the `data=` keyword. This is generally convenient with Seaborn axes-level functions that use named variables.

```python
g = sns.FacetGrid(
    df,
    col="Device",
    hue="Channel",
    palette="Set2",
    height=3.5
)

g.map_dataframe(
    sns.scatterplot,
    x="Sessions",
    y="Revenue",
    alpha=0.55,
    s=22
)

g.add_legend(title="Channel")
g.set_axis_labels("Sessions", "Revenue")
g.set_titles("Device: {col_name}")
plt.show()
```

![FacetGrid scatter by device](Seaborn_Chapter_15_Assets/facetgrid_scatter_by_device.png)

**Rule of thumb:** use `map()` when the plotting function naturally accepts positional arrays; use `map_dataframe()` when the plotting function accepts a DataFrame and variable names.

## 5. Row and Column Facets Together

Use both `row` and `col` when two categorical dimensions are important to the analysis.

```python
g = sns.FacetGrid(
    df,
    row="Region",
    col="Device",
    hue="Channel",
    row_order=["North", "South", "West"],
    col_order=["Desktop", "Mobile", "Tablet"],
    palette="Set2",
    height=2.7,
    aspect=1.1,
    sharex=True,
    sharey=True
)

g.map_dataframe(
    sns.scatterplot,
    x="Sessions",
    y="Conversion Rate",
    alpha=0.55,
    s=18
)

g.add_legend(title="Channel")
g.set_axis_labels("Sessions", "Conversion rate")
g.set_titles(row_template="{row_name}", col_template="{col_name}")
g.fig.subplots_adjust(top=0.90)
g.fig.suptitle("Conversion patterns by region and device")
plt.show()
```

![FacetGrid row and column grid](Seaborn_Chapter_15_Assets/facetgrid_row_col_grid.png)

A 3-by-3 grid contains nine panels. Adding more category levels can quickly make the figure too large. Use only dimensions that contribute to the analytical question.

## 6. Ordering Facets and Categories

Category order should be intentional. Alphabetical ordering is not always analytically meaningful.

```python
channel_order = ["Organic", "Paid", "Referral"]

g = sns.FacetGrid(
    df,
    col="Channel",
    col_order=channel_order,
    hue="Channel",
    hue_order=channel_order,
    palette="Set2"
)
```

Use `row_order` for row levels, `col_order` for column levels, and `hue_order` for color-level order. Pandas ordered categorical dtype is useful when a variable has a natural order.

## 7. Axis Sharing: Comparable Scales vs Local Detail

The `sharex` and `sharey` parameters determine whether facets use common axis scales.

| Configuration | Best use | Main risk |
|---|---|---|
| `sharex=True`, `sharey=True` | Comparing magnitudes across groups | Small within-group variation can look compressed |
| `sharex=False`, `sharey=True` | Different x ranges, comparable y values | Horizontal positions are not directly comparable |
| `sharex=True`, `sharey=False` | Comparable x values, different y ranges | Vertical magnitudes cannot be compared directly |
| `sharex=False`, `sharey=False` | Exploring each group independently | Similar-looking panels may represent very different scales |

For analytical comparison, shared axes are often the safer default. If axes are independent, label the design clearly and do not compare apparent slopes or distances across panels without checking the scales.

## 8. Faceted Distributions with Histograms and KDE

A FacetGrid can map distribution functions to each subset.

### 8.1 Histograms

```python
g = sns.FacetGrid(
    df,
    col="Channel",
    col_order=["Organic", "Paid", "Referral"],
    hue="Channel",
    palette="Set2",
    height=3.5,
    sharex=True,
    sharey=False
)

g.map_dataframe(
    sns.histplot,
    x="Conversion Rate",
    bins=18,
    alpha=0.65,
    edgecolor="white"
)

g.set_axis_labels("Conversion rate", "Count")
g.set_titles("Channel: {col_name}")
plt.show()
```

![Faceted histograms](Seaborn_Chapter_15_Assets/facetgrid_histograms.png)

When `sharey=False`, panels can have different count scales. This may be useful for inspecting distribution shape, but it makes raw count comparisons harder. Consider density normalization when comparing shape across groups with different sample sizes.

### 8.2 KDE Distributions

```python
g = sns.FacetGrid(
    df,
    col="Device",
    hue="Region",
    palette="Dark2",
    height=3.5,
    sharex=True,
    sharey=False
)

g.map_dataframe(
    sns.kdeplot,
    x="Latency",
    fill=True,
    alpha=0.22,
    common_norm=False
)

g.add_legend(title="Region")
g.set_axis_labels("Latency (ms)", "Density")
g.set_titles("Device: {col_name}")
plt.show()
```

![Faceted KDE distributions](Seaborn_Chapter_15_Assets/facetgrid_kde_distributions.png)

KDE curves are smoothed density estimates. For small groups or strongly discrete variables, a histogram or ECDF may be more reliable. Always inspect group sizes and bandwidth sensitivity.

## 9. Regression Facets with `lmplot()`

`sns.lmplot()` is a figure-level interface for regression plots and supports faceting by row and column.

```python
g = sns.lmplot(
    data=df.sample(420, random_state=15),
    x="Sessions",
    y="Revenue",
    hue="Channel",
    col="Region",
    col_order=["North", "South", "West"],
    height=3.6,
    aspect=1.05,
    palette="Set2",
    scatter_kws={"alpha": 0.35, "s": 18},
    line_kws={"linewidth": 2}
)

g.set_axis_labels("Sessions", "Revenue")
g.set_titles("Region: {col_name}")
plt.show()
```

![Faceted regression](Seaborn_Chapter_15_Assets/lmplot_faceted_regression.png)

Compare whether the direction of association changes across groups, whether slopes differ, whether residual spread appears different, and whether outliers influence a panel disproportionately.

Separate fitted lines are descriptive group-level fits. They do not prove that group membership causes the difference. For model assumptions and regression diagnostics, revisit Chapter 11.

## 10. Categorical Small Multiples with `catplot()`

`catplot()` provides figure-level faceting for categorical visualizations.

```python
g = sns.catplot(
    data=df,
    x="Channel",
    y="Satisfaction",
    hue="Channel",
    col="Device",
    row="Region",
    kind="box",
    height=2.4,
    aspect=1.05,
    palette="pastel",
    sharey=True,
    legend=False
)

g.set_axis_labels("Channel", "Satisfaction")
g.set_titles(row_template="{row_name}", col_template="{col_name}")
plt.show()
```

![Categorical multi-panel visualization](Seaborn_Chapter_15_Assets/catplot_multidimensional_panels.png)

`catplot()` supports several categorical plot kinds, including strip, swarm, box, violin, boxen, point, bar, and count plots. Choose the kind based on whether the question concerns raw observations, distribution shape, estimates, or counts.

## 11. Figure-Level Interfaces vs Direct FacetGrid

Seaborn provides high-level functions that create faceted grids without manually constructing `FacetGrid`.

| Function | Faceted plot family | Typical purpose |
|---|---|---|
| `relplot()` | Scatter or line | Relationships across groups |
| `displot()` | Histogram, KDE, ECDF | Distributions across groups |
| `catplot()` | Categorical plots | Category comparisons across groups |
| `lmplot()` | Regression | Regression relationships across groups |
| `FacetGrid` | Custom mapped functions | Flexible multi-panel layouts |

Prefer a figure-level interface when its built-in semantics cover the task. Use `FacetGrid` when you need more direct control over which axes-level function is mapped into each panel.

## 12. Titles, Labels, Legends, and Annotations

A multi-panel figure needs a consistent labeling system.

### 12.1 Titles and Axis Labels

```python
g.set_axis_labels("Sessions", "Revenue")
g.set_titles("Device: {col_name}")
g.fig.suptitle("Revenue comparison by device", y=1.03)
```

For row and column templates:

```python
g.set_titles(
    row_template="Region: {row_name}",
    col_template="Device: {col_name}"
)
```

### 12.2 Legends

Use `add_legend()` when hue semantics are mapped through `FacetGrid`.

```python
g.add_legend(title="Acquisition channel")
```

Avoid duplicate legends. Figure-level functions may create legends automatically; inspect the result before adding another.

### 12.3 Reference Lines and Annotations

Use `refline()` for consistent reference lines across facets:

```python
g = sns.FacetGrid(df, col="Device", height=3.2)
g.map_dataframe(
    sns.scatterplot,
    x="Sessions",
    y="Revenue",
    alpha=0.5
)

g.refline(y=df["Revenue"].median(), color="red", linestyle="--")
g.set_axis_labels("Sessions", "Revenue")
plt.show()
```

The reference value should have a clear interpretation. A global median line and a panel-specific median line answer different questions.

For panel-specific annotations or custom Matplotlib artists, iterate over `g.axes.flat` and use each axis object directly. Ensure that annotations do not overlap data or imply unsupported conclusions.

## 13. Empty Panels, Missing Values, and Unequal Group Sizes

Common edge cases include:

- A row-column combination may contain no observations.
- One hue category may be absent from a particular panel.
- Missing values may reduce sample sizes differently across panels.
- A small group may produce unstable KDE or regression estimates.
- A rare category may create a mostly empty row or column.

Recommended checks:

```python
print(df.isna().sum())

counts = (
    df.groupby(["Region", "Device", "Channel"], observed=True)
      .size()
      .rename("n")
      .reset_index()
)
print(counts.sort_values("n"))
```

Always report or inspect group sample sizes before interpreting differences. A panel with fewer observations may look smoother, noisier, or more extreme for reasons unrelated to the underlying population.

## 14. Performance and Layout Design

The number of panels is the product of the number of row levels and column levels:

$$
N_{\text{panels}} = N_{\text{row levels}} \times N_{\text{column levels}}
$$

For example, 5 regions by 4 device types creates 20 panels. Adding hue increases the number of visual groups inside each panel, even though it does not create additional axes.

Practical strategies:

1. Limit row and column variables to meaningful dimensions.
2. Filter to relevant time periods or segments before plotting.
3. Use a consistent figure size and panel aspect ratio.
4. Use shared axes for direct comparisons.
5. Avoid rendering thousands of points in every panel when a representative sample or aggregated view is more appropriate.
6. Prefer one or two clear faceting dimensions over a grid with many tiny panels.
7. Export with adequate resolution and inspect text legibility at the intended display size.

## 15. Common Mistakes

| Mistake | Why it matters | Better approach |
|---|---|---|
| Using too many facet dimensions | Creates tiny, unreadable panels | Reduce levels or split into separate figures |
| Forgetting category order | Panel order may be arbitrary | Set `row_order` and `col_order` |
| Comparing independent axes as if shared | Visual differences become misleading | Use shared scales or disclose scale differences |
| Using `map()` with an incompatible function signature | Arguments may be passed incorrectly | Use `map_dataframe()` for DataFrame-aware Seaborn functions |
| Adding duplicate legends | Wastes space and creates confusion | Inspect automatic legend behavior |
| Ignoring group sample sizes | Small groups may be unstable | Compute and report counts |
| Overusing KDE on small groups | Density estimates can be unstable | Use histograms or ECDFs and disclose sample size |
| Adding annotations without context | May imply a false threshold or target | Explain the reference value |

## 16. Practical Exercises

1. Build a `FacetGrid` with one column facet and a hue variable.
2. Recreate the same plot using `map()` and `map_dataframe()`.
3. Create a grid with both row and column facets.
4. Set explicit row, column, and hue orders.
5. Compare `sharex=True` with `sharex=False`.
6. Compare `sharey=True` with `sharey=False`.
7. Create faceted histograms for a numeric variable.
8. Create faceted KDE plots and compare them with histograms.
9. Create a faceted scatter plot using `relplot()`.
10. Create a faceted regression plot using `lmplot()`.
11. Create a multi-panel box plot using `catplot()`.
12. Add a global reference line and explain its meaning.
13. Add panel-specific annotations using the axes array.
14. Detect an empty row-column combination.
15. Calculate and display sample counts for every facet.
16. Create a grid with too many panels, then redesign it for readability.
17. Compare a pooled relationship with its facet-specific relationships.
18. Export a multi-panel plot at presentation and report resolutions.
19. Write a caption that explains the shared axes and grouping variables.
20. Produce a short report identifying three group differences and two limitations.

## 17. Mini-Project: Multi-Panel Product Analytics Report

**Goal:** Build a multi-panel report comparing sessions, conversion, revenue, latency, and satisfaction across acquisition channels, regions, and devices.

**Tasks:**

1. Load or generate an analytics dataset with at least three categorical dimensions and three numeric metrics.
2. Validate category levels, missing values, and group sample sizes.
3. Create a `FacetGrid` scatter plot with device panels and channel hue.
4. Create a row-column grid comparing conversion patterns by region and device.
5. Create faceted distribution plots for latency or conversion rate.
6. Create one faceted regression plot and explain its limitations.
7. Use shared axes when direct magnitude comparisons are intended.
8. Export figures with consistent typography, labels, legends, and captions.
9. Write a report distinguishing observed patterns from causal hypotheses.

**Deliverables:** Reproducible notebook or Python script, at least four exported figures, group-size summary, interpretation report, and limitations section.

## 18. Summary

- Faceting splits a dataset into consistent panels for subgroup comparison.
- `FacetGrid` supports custom multi-panel layouts using `row`, `col`, and `hue`.
- `map()` passes selected arrays positionally; `map_dataframe()` passes each subset as a DataFrame.
- `relplot()`, `displot()`, `catplot()`, and `lmplot()` provide convenient figure-level faceting.
- Shared axes support fair comparisons; independent axes emphasize local detail but can mislead cross-panel comparisons.
- Group sizes, empty panels, category ordering, and legend design require deliberate checks.
- Small multiples reveal heterogeneity without forcing every subgroup into one crowded plot.

## Further Reading

- [Seaborn: `FacetGrid()` API](https://seaborn.pydata.org/generated/seaborn.FacetGrid.html)
- [Seaborn: `relplot()` API](https://seaborn.pydata.org/generated/seaborn.relplot.html)
- [Seaborn: `displot()` API](https://seaborn.pydata.org/generated/seaborn.displot.html)
- [Seaborn: `catplot()` API](https://seaborn.pydata.org/generated/seaborn.catplot.html)
- [Seaborn: `lmplot()` API](https://seaborn.pydata.org/generated/seaborn.lmplot.html)
- [Seaborn tutorial: Multi-plot grids](https://seaborn.pydata.org/tutorial/axis_grids.html)

