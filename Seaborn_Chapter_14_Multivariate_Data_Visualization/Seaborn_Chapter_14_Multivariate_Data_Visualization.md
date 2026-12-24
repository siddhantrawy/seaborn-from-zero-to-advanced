# Chapter 14: Multivariate Data Visualization

## Chapter promise

Learn to encode and interpret three or more variables in a single analytical view, choose suitable multivariate chart designs, and avoid visual complexity that obscures the data.

## Learning Objectives

By the end of this chapter, you will be able to:

1. Explain what makes a visualization multivariate and distinguish it from univariate and bivariate analysis.
2. Map variables to position, color, size, shape, panels, and other visual channels.
3. Build multivariate scatter plots with Seaborn's `scatterplot()` and `relplot()`.
4. Use faceting and small multiples to compare groups without overloading one plot.
5. Understand parallel coordinates, 3D scatter plots, and their limitations.
6. Normalize or standardize features when scales differ substantially.
7. Detect interactions, clusters, confounding, and misleading visual encodings.
8. Select a chart design based on analytical purpose, data type, and audience.

## 1. What Is Multivariate Visualization?

A dataset is multivariate when each observation is described by three or more variables. For example, a customer record may contain engagement, monthly spend, visit frequency, satisfaction, retention probability, segment, and region.

A univariate chart examines one variable. A bivariate chart examines a relationship between two variables. A multivariate chart attempts to represent additional dimensions while preserving interpretability.

The challenge is not simply fitting more variables into a figure. The challenge is assigning each variable to a visual channel that people can decode accurately.

### 1.1 Visual Channels

| Visual channel | Typical variable role | Strengths and cautions |
|---|---|---|
| Horizontal position | Quantitative or ordered variable | Highly precise for comparisons |
| Vertical position | Quantitative or ordered variable | Highly precise for comparisons |
| Color hue | Categorical variable | Good for a small number of groups |
| Color intensity | Ordered or quantitative variable | Requires a perceptually appropriate sequential scale |
| Marker size | Quantitative variable | Approximate area comparisons are less precise than position |
| Marker shape | Categorical variable | Useful for a few categories; too many shapes become hard to distinguish |
| Facet/panel | Categorical variable | Excellent for side-by-side group comparison |
| Line connection | Time, sequence, or ordered path | Implies ordering; do not connect unordered observations |

A common design uses position for two numeric variables, hue for a category, and size for a fourth variable. This is effective only when the resulting legend and point cloud remain readable.

## 2. A Reproducible Multivariate Dataset

This chapter uses a synthetic customer dataset. The data are generated for demonstration, so the relationships are illustrative rather than empirical claims about real customers.

```python
import numpy as np
import pandas as pd
import seaborn as sns

rng = np.random.default_rng(1401)
n = 540

segment = rng.choice(
    ["Core", "Growth", "Premium"],
    size=n,
    p=[0.42, 0.36, 0.22]
)

segment_effect = pd.Series(segment).map({
    "Core": 0.0,
    "Growth": 0.8,
    "Premium": 1.6
}).to_numpy()

engagement = rng.normal(50 + 10 * segment_effect, 13, n)
spend = 18 + 0.72 * engagement + 9 * segment_effect + rng.normal(0, 13, n)
visits = 2 + 0.11 * engagement + 1.4 * segment_effect + rng.normal(0, 2.5, n)
satisfaction = 3 + 0.018 * engagement + 0.12 * segment_effect + rng.normal(0, 0.55, n)

df = pd.DataFrame({
    "Engagement": engagement,
    "Monthly Spend": np.maximum(spend, 5),
    "Monthly Visits": np.maximum(visits, 1),
    "Satisfaction": np.clip(satisfaction, 1, 5),
    "Segment": segment
})

print(df.head())
print(df.describe(include="all"))
```

Before plotting, verify:

- One row represents one observational unit.
- Numeric columns are genuinely quantitative, not identifiers.
- Categories are stored as categorical or string values.
- Units and ranges are understood.
- Missing values and extreme observations are investigated.

## 3. Multivariate Scatter Plots with `sns.scatterplot()`

A scatter plot can encode more than two variables through hue, size, and style.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.scatterplot(
    data=df,
    x="Engagement",
    y="Monthly Spend",
    hue="Segment",
    size="Monthly Visits",
    sizes=(25, 220),
    alpha=0.7,
    palette="Set2"
)

plt.title("Engagement, spend, segment, and visit frequency")
plt.xlabel("Engagement score")
plt.ylabel("Monthly spend")
plt.tight_layout()
plt.show()
```

![Multivariate bubble plot](Seaborn_Chapter_14_Assets/multivariate_bubble_plot.png)

### 3.1 Interpreting the Encodings

In this chart:

- X position represents engagement.
- Y position represents monthly spend.
- Hue represents customer segment.
- Bubble area represents monthly visit frequency.

Do not interpret marker radius as the encoded value. Seaborn's `sizes` maps values to marker sizes, and the visual impression is driven largely by marker area. Explain the size mapping in a legend or caption.

### 3.2 Important Parameters

| Parameter | Role |
|---|---|
| `x`, `y` | Variables mapped to horizontal and vertical position |
| `hue` | Variable mapped to color |
| `size` | Variable mapped to marker size |
| `style` | Variable mapped to marker shape |
| `palette` | Color mapping for hue levels |
| `sizes` | Minimum and maximum marker sizes or a mapping |
| `hue_order` | Explicit category order |
| `size_order` | Explicit order for size levels |
| `style_order` | Explicit order for marker styles |
| `alpha` | Transparency |
| `legend` | Controls legend display |
| `markers` | Marker mapping for style levels |

Use a sequential palette for ordered numeric values and a qualitative palette for nominal categories. Avoid using a rainbow palette for quantitative magnitudes.

## 4. Multiple Semantics with `sns.relplot()`

`relplot()` is a figure-level interface for relational plots. It supports scatter and line plots and can combine semantic mappings with faceting.

```python
g = sns.relplot(
    data=df,
    x="Monthly Visits",
    y="Satisfaction",
    hue="Segment",
    style="Segment",
    size="Monthly Spend",
    sizes=(25, 180),
    kind="scatter",
    height=5,
    aspect=1.3
)

g.set_axis_labels("Monthly visits", "Satisfaction score")
plt.show()
```

![Relational plot with multiple semantics](Seaborn_Chapter_14_Assets/relplot_multiple_semantics.png)

The figure is more expressive, but each additional semantic adds decoding effort. Keep the mapping consistent and avoid assigning too many variables to visual channels simultaneously.

## 5. Faceting and Small Multiples

Faceting divides a dataset into panels according to one or more categorical variables. Each panel shows a subset of the data using a shared visual design.

```python
g = sns.relplot(
    data=df,
    x="Engagement",
    y="Monthly Spend",
    hue="Segment",
    col="Region",
    col_wrap=3,
    kind="scatter",
    height=3.5,
    alpha=0.65,
    palette="Set2",
    facet_kws={"sharex": True, "sharey": True}
)

g.set_axis_labels("Engagement", "Monthly spend")
g.set_titles("Region: {col_name}")
plt.show()
```

![Faceted comparison across regions](Seaborn_Chapter_14_Assets/faceted_region_comparison.png)

### 5.1 Shared and Independent Axes

| Setting | Interpretation | Trade-off |
|---|---|---|
| `sharex=True`, `sharey=True` | Same scales across panels | Makes magnitude comparisons fair |
| `sharex=False` or `sharey=False` | Each panel can use its own scale | Reveals within-panel detail but weakens direct comparison |

For comparison tasks, shared axes are usually preferable. Independent axes can make a small difference look large or make a large difference look small.

### 5.2 `FacetGrid` and Figure-Level Interfaces

`relplot()`, `catplot()`, and `displot()` can create faceted figures through their figure-level interfaces. Their returned grid objects support titles, axis labels, and layout adjustments. The dedicated `FacetGrid` and lower-level grid APIs are covered in Chapter 15.

## 6. Parallel Coordinates

Parallel coordinates represent each feature as a vertical axis. Every observation becomes a line that crosses each axis at the value corresponding to that feature.

They are useful when comparing multivariate profiles, but many overlapping lines can produce severe clutter.

```python
from pandas.plotting import parallel_coordinates
import matplotlib.pyplot as plt
import seaborn as sns

features = [
    "Engagement",
    "Monthly Spend",
    "Monthly Visits",
    "Satisfaction"
]

scaled = df[features + ["Segment"]].copy()

# Min-max scale each numeric feature to [0, 1].
for col in features:
    minimum = scaled[col].min()
    maximum = scaled[col].max()
    scaled[col] = (scaled[col] - minimum) / (maximum - minimum)

plt.figure(figsize=(11, 6))
parallel_coordinates(
    scaled,
    class_column="Segment",
    color=sns.color_palette("Set2", 3),
    alpha=0.25
)
plt.title("Parallel coordinates: normalized customer profiles")
plt.ylabel("Min-max scaled value")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
```

![Parallel coordinates](Seaborn_Chapter_14_Assets/parallel_coordinates_profiles.png)

### 6.1 Why Scaling Matters

Suppose monthly spend ranges from 5 to 150 while satisfaction ranges from 1 to 5. If both are plotted on a common unscaled vertical range, the large numeric range can dominate the display.

Min-max scaling transforms a feature \(x\) into:

$$
x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}
$$

Standardization instead uses:

$$
z = \frac{x - \mu}{\sigma}
$$

Min-max scaling maps observed values to a fixed interval, usually [0, 1]. Standardization expresses values in standard-deviation units. Neither transformation makes different concepts semantically equivalent; it only changes their numerical scale.

Parallel-coordinate axes can be reordered, and the order can change the visual pattern. Document axis order and use domain logic rather than selecting an order only because it looks attractive.

## 7. Three-Dimensional Scatter Plots

A 3D scatter plot maps three numeric variables to the X, Y, and Z axes. Color can add a categorical fourth variable.

```python
import matplotlib.pyplot as plt
import seaborn as sns

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")

for name, subset in df.groupby("Segment"):
    ax.scatter(
        subset["Engagement"],
        subset["Monthly Spend"],
        subset["Satisfaction"],
        label=name,
        alpha=0.6,
        s=22
    )

ax.set_xlabel("Engagement")
ax.set_ylabel("Monthly spend")
ax.set_zlabel("Satisfaction")
ax.set_title("Three-dimensional feature relationships")
ax.legend()
plt.tight_layout()
plt.show()
```

![Three-dimensional scatter plot](Seaborn_Chapter_14_Assets/three_dimensional_scatter.png)

### 7.1 Limitations of 3D Plots

- Perspective can make distances and slopes difficult to judge.
- Points can hide one another.
- Rotation changes the apparent shape.
- Static reports may not let readers inspect the plot interactively.
- A 3D view is not automatically more informative than several 2D views.

Use 3D only when the third dimension adds meaningful information. For precise comparisons, a faceted set of 2D plots is often clearer.

## 8. Multivariate Categorical Comparisons

Categorical plots can represent several variables through position, hue, and facets. Small multiples are often easier to interpret than one plot containing many overlapping categories.

```python
g = sns.catplot(
    data=df,
    x="Region",
    y="Retention Probability",
    hue="Region",
    col="Segment",
    kind="box",
    palette="pastel",
    height=4,
    aspect=0.9,
    sharey=True,
    legend=False
)

g.set_axis_labels("Region", "Retention probability")
g.set_titles("Segment: {col_name}")
plt.show()
```

![Multivariate small multiples](Seaborn_Chapter_14_Assets/multivariate_small_multiples.png)

This design compares a numeric distribution across two categorical dimensions. Always check group sample sizes; a box plot based on very few observations may be unstable.

## 9. Interactions, Clusters, and Confounding

Multivariate visualization can reveal patterns that are hidden in pairwise views:

- **Interaction:** The relationship between two variables changes across levels of another variable.
- **Cluster structure:** Observations form groups in a multivariable feature space.
- **Confounding:** A third variable is associated with both variables being compared and may explain or distort their observed association.
- **Heterogeneity:** Different groups have different distributions, slopes, or variances.

A hue mapping or facet can reveal group differences, but it does not statistically adjust for confounders. For formal analysis, use an appropriate regression, stratification, or causal inference method.

## 10. Choosing a Multivariate Chart

| Analytical goal | Recommended chart | Important limitation |
|---|---|---|
| Two numeric variables plus categories | Scatter plot with `hue` | Overplotting can hide observations |
| Two numeric variables plus numeric magnitude | Bubble plot with `size` | Area is harder to compare precisely |
| Compare relationships across groups | Faceted scatter plot | Too many panels become unwieldy |
| Compare multivariate profiles | Parallel coordinates | Lines overlap and axis order matters |
| Inspect three numeric dimensions | 3D scatter plot | Perspective distorts perception |
| Compare distributions across two categories | Faceted box/violin plots | Small groups can be misleading |
| Show many dimensions at once | Pair plots or dimensionality-reduction views | Interpretation and scale can be difficult |

## 11. Best Practices and Common Mistakes

1. Start with a specific question. Do not add visual dimensions merely because the plotting function supports them.
2. Use position for the most important quantitative variables.
3. Use hue for a small number of nominal groups.
4. Use size sparingly and provide a clear legend.
5. Use facets when group comparisons are central to the analysis.
6. Use perceptually appropriate palettes and maintain consistent mappings across figures.
7. Normalize or standardize only when the analysis requires comparable feature scales.
8. Check group sample sizes and missingness.
9. Avoid 3D plots when a faceted 2D design communicates the result more clearly.
10. Separate exploratory figures from publication figures; simplify titles, legends, labels, and annotations before reporting.

## 12. Practical Exercises

1. Create a scatter plot mapping X and Y to two numeric variables and hue to a category.
2. Add a size mapping for a third numeric feature.
3. Compare marker size ranges and explain how they affect readability.
4. Add a style mapping and evaluate whether it improves group identification.
5. Build a `relplot()` using hue, size, and style.
6. Create faceted scatter plots by region.
7. Compare shared and independent axes in a faceted plot.
8. Build a parallel-coordinates plot from four numeric features.
9. Repeat the parallel-coordinates plot after min-max scaling.
10. Compare min-max scaling with standardization.
11. Reorder parallel-coordinate axes and describe how the visual pattern changes.
12. Create a 3D scatter plot and rotate the viewing angle.
13. Replace the 3D plot with three 2D panels and compare interpretability.
14. Build a faceted box plot across two categorical variables.
15. Investigate whether an overall trend differs across categories.
16. Find a pair of variables whose relationship appears different across groups.
17. Identify a possible confounder and explain why visualization alone cannot establish causality.
18. Create a figure with too many visual encodings, then simplify it.
19. Compare qualitative, sequential, and diverging palettes for appropriate variable types.
20. Write a short report describing three multivariate findings and two limitations.

## 13. Mini-Project: Customer Behavior Multivariate Analysis

**Goal:** Explore customer engagement, spending, visit frequency, satisfaction, retention, and segment membership.

**Tasks:**

1. Load or generate a dataset with at least four numeric variables and two categorical variables.
2. Validate data types, units, ranges, missing values, and sample sizes.
3. Create a bubble plot with two numeric axes, one categorical hue, and one numeric size mapping.
4. Create faceted plots to compare relationships across a second category.
5. Create a parallel-coordinates view after scaling numeric variables.
6. Create a 3D scatter plot only if the third numeric dimension adds useful information.
7. Identify at least two interactions or group differences worth investigating.
8. Distinguish visual observations from causal explanations.
9. Prepare a concise report with figure captions and limitations.

**Deliverables:** Reproducible notebook or Python script, at least four saved figures, a written interpretation, and a limitations section.

## 14. Summary

- Multivariate visualization encodes three or more variables through position, hue, size, style, and facets.
- `scatterplot()` and `relplot()` support multiple semantic mappings.
- Faceting and small multiples improve group comparison.
- Parallel coordinates help compare profiles but require careful scaling and axis ordering.
- 3D scatter plots can add a third numeric dimension but often reduce precision.
- Multivariate plots can reveal interactions and heterogeneity, but they do not establish causality.
- The best chart is the simplest design that answers the analytical question.

## Further Reading

- [Seaborn: `scatterplot()` API](https://seaborn.pydata.org/generated/seaborn.scatterplot.html)
- [Seaborn: `relplot()` API](https://seaborn.pydata.org/generated/seaborn.relplot.html)
- [Seaborn: `catplot()` API](https://seaborn.pydata.org/generated/seaborn.catplot.html)
- [Seaborn: Visualizing statistical relationships](https://seaborn.pydata.org/tutorial/relational.html)
- [Pandas: `parallel_coordinates()`](https://pandas.pydata.org/docs/reference/api/pandas.plotting.parallel_coordinates.html)
