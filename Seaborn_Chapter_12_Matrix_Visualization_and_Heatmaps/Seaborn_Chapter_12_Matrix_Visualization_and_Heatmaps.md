# Chapter 12: Matrix Visualization and Heatmaps

## Chapter Promise

By the end of this chapter, you will be able to transform structured numerical data into meaningful matrices, visualize those matrices with Seaborn heatmaps, interpret correlation patterns responsibly, and use hierarchical clustering to reveal similarity among observations and variables.

## Learning Objectives

After completing this chapter, you will be able to:

1. Explain matrix-shaped data and identify when a heatmap is appropriate.
2. Construct pivot tables and aggregation matrices with Pandas.
3. Create and customize heatmaps using `sns.heatmap()`.
4. Visualize correlation matrices and understand their limitations.
5. Use masks to display only selected regions of a matrix.
6. Control color mapping with `cmap`, `center`, `vmin`, and `vmax`.
7. Add annotations, labels, color bars, and grid lines effectively.
8. Standardize features before comparing differently scaled variables.
9. Use `sns.clustermap()` for hierarchical clustering and reordered heatmaps.
10. Handle missing values, large matrices, and misleading visual encodings.
11. Build reproducible matrix-visualization workflows for EDA and reporting.

## 1. Introduction to Matrix Visualization

A matrix is a two-dimensional arrangement of values organized by rows and columns. In data analysis, a matrix may represent:

- Correlations between numerical features.
- Aggregated values across categories.
- Measurements across samples and variables.
- Similarities or distances between observations.
- Model evaluation results.
- Time-based or geographic summaries.

A heatmap encodes matrix values using colors. It helps reveal patterns that may be difficult to detect in a table, such as strong correlations, clusters, gradients, unusual cells, and missing blocks.

A heatmap is most effective when both matrix dimensions have meaningful labels and the color scale has a clear interpretation.

## 2. Understanding Matrix-Shaped Data

### 2.1 Rows, columns, and cells

Consider a matrix \(A\) with \(m\) rows and \(n\) columns:

$$
A =
\begin{bmatrix}
a_{11} & a_{12} & \cdots & a_{1n}\\
a_{21} & a_{22} & \cdots & a_{2n}\\
\vdots & \vdots & \ddots & \vdots\\
a_{m1} & a_{m2} & \cdots & a_{mn}
\end{bmatrix}
$$

Each cell \(a_{ij}\) represents a value for row \(i\) and column \(j\).

Examples:

| Matrix rows | Matrix columns | Cell value |
|---|---|---|
| Numerical features | Numerical features | Correlation |
| Regions | Months | Monthly revenue |
| Customers | Products | Purchase quantity |
| Samples | Genes | Expression level |
| Actual classes | Predicted classes | Confusion-matrix count |

### 2.2 When should you use a heatmap?

Use a heatmap when:

- Values form a meaningful rectangular structure.
- Color can encode the magnitude or direction of values.
- Row and column labels can be interpreted.
- A table is too dense to scan efficiently.

Do not use a heatmap merely because a dataset is numerical. For a small number of values, a table or bar plot may communicate the information more clearly.

## 3. Creating Matrices with Pandas

Seaborn heatmaps accept matrix-like input, commonly a Pandas DataFrame or NumPy array. In practice, the matrix often needs to be created from long-form data.

### 3.1 `pivot()`

`pivot()` reshapes data without aggregating duplicate row-column combinations.

```python
import pandas as pd

sales = pd.DataFrame({
    "region": ["North", "North", "South", "South"],
    "month": ["Jan", "Feb", "Jan", "Feb"],
    "revenue": [120, 150, 100, 135]
})

matrix = sales.pivot(
    index="region",
    columns="month",
    values="revenue"
)

print(matrix)
```

Expected structure:

| region | Jan | Feb |
|---|---:|---:|
| North | 120 | 150 |
| South | 100 | 135 |

`pivot()` raises an error when multiple rows map to the same index-column pair.

### 3.2 `pivot_table()`

Use `pivot_table()` when duplicate combinations must be aggregated.

```python
matrix = sales.pivot_table(
    index="region",
    columns="month",
    values="revenue",
    aggfunc="mean"
)
```

Common aggregation functions include:

- `"mean"`
- `"sum"`
- `"median"`
- `"count"`
- `"max"`
- `"min"`

The aggregation function changes the meaning of each cell. Document it clearly.

### 3.3 Reordering matrix axes

```python
month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]

matrix = matrix.reindex(columns=month_order)
```

Explicit ordering is important for months, weekdays, education levels, severity categories, and other ordered dimensions.

### 3.4 Correlation matrix

A correlation matrix summarizes pairwise relationships among numerical variables.

```python
numeric_data = df.select_dtypes(include="number")
correlation = numeric_data.corr(method="pearson")

print(correlation)
```

Pandas supports Pearson, Spearman, and Kendall correlation methods. The selected method should match the relationship being investigated.

## 4. Creating a Basic Heatmap with `sns.heatmap()`

### 4.1 Basic syntax

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature correlation matrix")
plt.show()
```

Each matrix cell is mapped to a color. With `annot=True`, the numerical value is also printed inside the cell.

### 4.2 Important `heatmap()` parameters

| Parameter | Purpose |
|---|---|
| `data` | Two-dimensional matrix-like input |
| `vmin`, `vmax` | Lower and upper limits of the color scale |
| `cmap` | Matplotlib colormap |
| `center` | Value placed at the center of the colormap |
| `robust` | Uses robust quantiles for color limits when explicit limits are absent |
| `annot` | Display values in cells |
| `fmt` | Format string for annotations |
| `annot_kws` | Styling for annotation text |
| `linewidths` | Width of lines between cells |
| `linecolor` | Color of cell boundaries |
| `cbar` | Show or hide color bar |
| `cbar_kws` | Color-bar configuration |
| `square` | Make cells square |
| `xticklabels` | Control x-axis tick labels |
| `yticklabels` | Control y-axis tick labels |
| `mask` | Hide selected cells |
| `ax` | Matplotlib axes to draw on |

## 5. Understanding Color Scales

A heatmap's color scale determines how numerical values become colors. Poor color-scale choices can exaggerate differences or hide important patterns.

### 5.1 Sequential colormaps

Sequential colormaps are appropriate when values progress from low to high and have no meaningful central reference point.

Examples include:

- `"Blues"`
- `"Greens"`
- `"YlGnBu"`
- `"viridis"`
- `"magma"`

```python
sns.heatmap(matrix, cmap="YlGnBu")
plt.show()
```

### 5.2 Diverging colormaps

Diverging colormaps are useful when values have a meaningful center, such as zero or a neutral baseline.

Examples include:

- `"vlag"`
- `"coolwarm"`
- `"RdBu_r"`
- `"seismic"`

```python
sns.heatmap(
    correlation,
    cmap="vlag",
    center=0,
    vmin=-1,
    vmax=1
)
plt.show()
```

For correlation matrices, a diverging palette centered at zero is usually appropriate because negative and positive correlations have different directions.

### 5.3 `vmin`, `vmax`, and `center`

- `vmin` sets the minimum value represented by the color scale.
- `vmax` sets the maximum value.
- `center` identifies a meaningful midpoint in the colormap.

For a correlation matrix, correlation values lie between -1 and 1:

$$
-1 \le r \le 1
$$

Using `vmin=-1` and `vmax=1` makes color interpretation consistent across comparable plots.

### 5.4 Avoid misleading automatic scales

If each heatmap chooses its own color limits, the same color can represent different numerical values in different plots. For comparisons across panels or time periods, use shared color limits.

## 6. Correlation Heatmaps

### 6.1 Pearson correlation

Pearson correlation measures linear association between two variables:

$$
r_{XY} =
\frac{\operatorname{Cov}(X,Y)}
{\sigma_X\sigma_Y}
$$

Its value lies between -1 and 1.

| Correlation | Interpretation |
|---:|---|
| +1 | Perfect positive linear association |
| 0 | No linear association |
| -1 | Perfect negative linear association |

A correlation near zero does not rule out a nonlinear relationship.

### 6.2 Calculate and visualize correlations

```python
corr = df.corr(numeric_only=True, method="pearson")

plt.figure(figsize=(9, 7))

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="vlag",
    center=0,
    vmin=-1,
    vmax=1,
    square=True
)

plt.title("Pearson correlation matrix")
plt.tight_layout()
plt.show()
```

### 6.3 Pearson, Spearman, and Kendall

| Method | Measures | Useful when |
|---|---|---|
| Pearson | Linear association | Numeric variables with a meaningful linear relationship |
| Spearman | Monotonic rank association | Relationships may be monotonic but not linear; outliers or non-normality are concerns |
| Kendall | Rank-based association | Rank comparisons and smaller or ordinal datasets |

```python
pearson_corr = df.corr(method="pearson", numeric_only=True)
spearman_corr = df.corr(method="spearman", numeric_only=True)
kendall_corr = df.corr(method="kendall", numeric_only=True)
```

Do not interpret correlation as causation. A third variable may influence both variables, and a strong association may arise from shared trends or selection effects.

### 6.4 Correlation is not a complete relationship analysis

A correlation coefficient can conceal:

- Nonlinear relationships.
- Outliers.
- Subgroups with different trends.
- Restricted ranges.
- Confounding variables.
- Time-series autocorrelation.

Use scatter plots and domain reasoning alongside correlation heatmaps.

## 7. Masking a Correlation Matrix

A correlation matrix is symmetric:

$$
r_{ij}=r_{ji}
$$

Therefore, the upper and lower triangles contain duplicated information. A mask can hide one triangle.

### 7.1 Create a triangular mask

```python
import numpy as np

mask = np.triu(
    np.ones_like(corr, dtype=bool)
)

sns.heatmap(
    corr,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="vlag",
    center=0,
    vmin=-1,
    vmax=1,
    square=True
)

plt.show()
```

### 7.2 Why use masks?

Masks are useful for:

- Removing duplicate correlation values.
- Hiding the diagonal when self-correlation is uninformative.
- Showing only a scientifically relevant subset.
- Hiding cells that should not be interpreted.

The mask must have a shape compatible with the matrix.

## 8. Annotations and Readability

### 8.1 Numeric annotations

```python
sns.heatmap(
    corr,
    annot=True,
    fmt=".3f",
    annot_kws={"size": 9}
)
plt.show()
```

Common format strings:

| Format | Example output |
|---|---|
| `.0f` | `42` |
| `.1f` | `42.3` |
| `.2f` | `42.35` |
| `.3f` | `42.351` |
| `.1%` | `42.3%` |

### 8.2 Separate annotation data

The values used for cell colors can be different from the values displayed as text, provided their shapes align.

```python
sns.heatmap(
    data=correlation,
    annot=correlation.round(2),
    fmt=".2f",
    cmap="vlag",
    center=0
)
plt.show()
```

This is useful when you want to transform the displayed labels without changing the underlying color encoding.

### 8.3 Avoid annotation overload

For a small matrix, annotations improve precision. For a large matrix, text can overlap and reduce readability. Consider hiding annotations, increasing figure size, or displaying only a selected subset.

## 9. Aggregation Heatmaps from Real-World Data

Heatmaps are not limited to correlations. They can show aggregated measurements across two categorical dimensions.

### 9.1 Example: monthly revenue by region

```python
matrix = sales.pivot_table(
    index="region",
    columns="month",
    values="revenue",
    aggfunc="sum"
)

sns.heatmap(
    matrix,
    annot=True,
    fmt=".0f",
    cmap="YlGnBu",
    linewidths=0.5,
    cbar_kws={"label": "Revenue"}
)

plt.title("Revenue by region and month")
plt.xlabel("Month")
plt.ylabel("Region")
plt.tight_layout()
plt.show()
```

### 9.2 Choosing an aggregation function

| Business question | Aggregation |
|---|---|
| Total revenue per region-month | `sum` |
| Average order value per region-month | `mean` |
| Median delivery time | `median` |
| Number of transactions | `count` |
| Highest recorded daily temperature | `max` |

Always label the color bar with the measure and units.

## 10. Normalization and Standardized Heatmaps

### 10.1 Why standardize?

Features may have different units and scales. For example, height may be measured in centimeters, revenue in thousands, and a rating on a five-point scale. Directly comparing their raw values by color can be misleading.

Standardization transforms a feature into z-scores:

$$
z = \frac{x-\mu}{\sigma}
$$

where \(\mu\) is the feature mean and \(\sigma\) is its standard deviation.

After standardization, values describe how many standard deviations an observation is above or below its feature mean.

```python
from sklearn.preprocessing import StandardScaler

numeric = df.select_dtypes(include="number")
scaled = StandardScaler().fit_transform(numeric)

scaled_df = pd.DataFrame(
    scaled,
    columns=numeric.columns,
    index=numeric.index
)

sns.heatmap(
    scaled_df.head(40),
    cmap="vlag",
    center=0,
    vmin=-2.5,
    vmax=2.5
)

plt.title("Standardized feature values")
plt.show()
```

### 10.2 Standardization versus min-max scaling

| Method | Transformation | Typical range |
|---|---|---|
| Z-score standardization | \((x-\mu)/\sigma\) | Unbounded |
| Min-max scaling | \((x-x_{\min})/(x_{\max}-x_{\min})\) | Usually 0 to 1 |

Choose the transformation based on the analytical question. Standardization is often useful for comparing relative deviations across features.

### 10.3 Important leakage warning

If the heatmap is part of a machine-learning workflow, fit scaling parameters on the training data only, then apply the fitted transformation to validation and test data. Fitting preprocessing on the full dataset can leak information from held-out data.

## 11. Hierarchical Clustering with `sns.clustermap()`

### 11.1 What is a clustermap?

`sns.clustermap()` combines a heatmap with hierarchical clustering. It reorders rows and columns based on similarity, making groups of similar observations or variables easier to identify.

```python
sns.clustermap(
    scaled_df,
    cmap="vlag",
    center=0,
    method="average",
    metric="euclidean",
    figsize=(10, 8)
)

plt.show()
```

A clustermap returns a `ClusterGrid`, not a standard Matplotlib `Axes`.

### 11.2 Hierarchical clustering idea

Hierarchical clustering builds a nested structure of clusters. In agglomerative clustering:

1. Start with each observation as its own cluster.
2. Calculate distances between clusters.
3. Merge the closest clusters according to a linkage rule.
4. Repeat until the hierarchy is built.

The resulting dendrogram represents nested similarity relationships.

### 11.3 Distance metrics

| Metric | Intuition |
|---|---|
| Euclidean | Straight-line distance |
| Manhattan | Sum of absolute coordinate differences |
| Cosine | Difference in vector orientation |
| Correlation distance | Difference in correlation-based similarity |

The metric should reflect what similarity means for the data. Euclidean distance is sensitive to scale, so standardization may be important.

### 11.4 Linkage methods

| Method | Cluster distance definition |
|---|---|
| `single` | Minimum pairwise distance |
| `complete` | Maximum pairwise distance |
| `average` | Average pairwise distance |
| `weighted` | Weighted average of cluster distances |
| `ward` | Merge minimizing increase in within-cluster variance |

Ward linkage is associated with Euclidean geometry and should be used with a compatible Euclidean distance.

### 11.5 Important `clustermap()` parameters

| Parameter | Purpose |
|---|---|
| `data` | Matrix-like input |
| `method` | Linkage method |
| `metric` | Distance metric |
| `z_score` | Standardize rows or columns using z-scores |
| `standard_scale` | Scale rows or columns to a 0–1 range |
| `row_cluster` | Cluster rows |
| `col_cluster` | Cluster columns |
| `row_linkage` | Precomputed row linkage matrix |
| `col_linkage` | Precomputed column linkage matrix |
| `cmap` | Color map |
| `center` | Center of the color scale |
| `vmin`, `vmax` | Color scale limits |
| `figsize` | Figure dimensions |
| `annot` | Cell annotations |
| `mask` | Hide selected cells |
| `cbar_kws` | Color-bar configuration |

### 11.6 Cluster rows but preserve column order

```python
sns.clustermap(
    scaled_df,
    row_cluster=True,
    col_cluster=False,
    cmap="vlag",
    center=0
)
plt.show()
```

This is useful when columns have a meaningful predefined order, such as months or stages, but rows should be grouped by similarity.

### 11.7 Clustering is exploratory, not proof of natural groups

A dendrogram always produces a hierarchy for compatible data. It does not prove that the dataset contains objectively distinct clusters. Results depend on scaling, distance metric, linkage method, noise, and feature selection.

## 12. Missing Values and Heatmap Preparation

### 12.1 Inspect missing values

```python
missing = df.isna().sum()
print(missing)
```

### 12.2 Correlation with missing data

Pandas correlation methods commonly use pairwise available observations. Different cells in a correlation matrix may therefore be calculated from different sample sizes.

If missingness is substantial, inspect the number of observations supporting each correlation and consider whether missing-data mechanisms affect interpretation.

### 12.3 Fill or preserve missing cells?

```python
sns.heatmap(
    matrix,
    cmap="YlGnBu",
    annot=True
)
plt.show()
```

Seaborn generally masks missing values in heatmaps. Do not automatically replace missing values with zero: zero may be a real measurement and can change the meaning of the visualization.

For a separate missingness visualization:

```python
missing_matrix = df.isna()

sns.heatmap(
    missing_matrix,
    cbar=False,
    yticklabels=False,
    cmap=["white", "crimson"]
)
plt.title("Missing-value pattern")
plt.show()
```

This shows where values are missing, not the magnitude of the original measurements.

## 13. Heatmap Design and Performance

### 13.1 Figure dimensions

A matrix with many rows and columns needs more space. Small figures can make labels unreadable.

```python
fig, ax = plt.subplots(figsize=(12, 9))

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    square=True,
    ax=ax
)

fig.tight_layout()
plt.show()
```

### 13.2 Tick labels

For large matrices, display fewer labels:

```python
sns.heatmap(
    matrix,
    xticklabels=2,
    yticklabels=5
)
plt.show()
```

Integer values control the interval between displayed labels. Explicit label lists can also be supplied.

### 13.3 Color-bar labeling

```python
sns.heatmap(
    matrix,
    cbar_kws={
        "label": "Mean response",
        "shrink": 0.8
    }
)
plt.show()
```

A color bar should identify the variable, units, and any transformation applied.

### 13.4 Avoid visual distortion

- Use a diverging palette for values with a meaningful center.
- Use a sequential palette for nonnegative magnitude.
- Keep color limits consistent when comparing matrices.
- Avoid excessive annotations.
- Use clear row and column labels.
- Do not imply that adjacent cells are continuous if the categories are unordered.
- Document standardization and aggregation.

## 14. Visual Reference Gallery

The following six visual outputs were generated with Seaborn using reproducible synthetic data. All files are included in the ZIP archive under `Seaborn_Chapter_12_Assets/`.

### 14.1 Correlation matrix heatmap

![Correlation heatmap](Seaborn_Chapter_12_Assets/correlation_heatmap.png)

### 14.2 Masked correlation heatmap

![Masked correlation heatmap](Seaborn_Chapter_12_Assets/masked_correlation_heatmap.png)

### 14.3 Annotated versus color-only heatmaps

![Annotation comparison](Seaborn_Chapter_12_Assets/heatmap_annotation_comparison.png)

### 14.4 Pivot-table heatmap

![Pivot table heatmap](Seaborn_Chapter_12_Assets/pivot_table_heatmap.png)

### 14.5 Standardized observation heatmap

![Standardized heatmap](Seaborn_Chapter_12_Assets/standardized_data_heatmap.png)

### 14.6 Hierarchical clustermap

![Hierarchical clustermap](Seaborn_Chapter_12_Assets/clustermap_hierarchical.png)

## 15. Common Mistakes and Best Practices

| Mistake | Why it is problematic | Better practice |
|---|---|---|
| Using a sequential palette for signed correlations | Positive and negative directions are not clearly distinguished | Use a diverging palette centered at zero |
| Allowing inconsistent color limits across comparable plots | Same colors can represent different values | Fix shared `vmin` and `vmax` |
| Treating correlation as causation | Association does not identify causal direction | Investigate confounding and study design |
| Using `pivot()` with duplicate keys | Duplicate combinations cannot be reshaped directly | Use `pivot_table()` with an explicit aggregation |
| Filling all missing values with zero | Zero may be a valid measurement | Preserve missingness or justify imputation |
| Annotating a very large matrix | Labels become unreadable | Disable annotations or reduce the matrix |
| Clustering unscaled features with different units | Large-scale variables can dominate distances | Standardize when scientifically appropriate |
| Treating clusters as objectively real | Clustering depends on metric and linkage choices | Validate stability and domain meaning |
| Omitting color-bar units | Colors become difficult to interpret | Label the color bar |
| Comparing heatmaps with different scales | Visual comparison becomes misleading | Use shared color limits and transformations |

## 16. Practical Matrix Visualization Workflow

1. Identify the analytical question and the meaning of each matrix dimension.
2. Validate row and column identifiers.
3. Decide whether cells represent raw values, aggregates, correlations, similarities, or standardized values.
4. Build the matrix with `pivot()`, `pivot_table()`, or a numerical transformation.
5. Check matrix shape, data types, duplicates, and missing values.
6. Choose a sequential or diverging colormap based on the data's meaning.
7. Set meaningful color limits and center values.
8. Add annotations only when the matrix is small enough.
9. Label axes and color bars with units.
10. Use masks to remove redundant or irrelevant cells.
11. Standardize before distance-based clustering when scales require it.
12. Interpret patterns cautiously and validate findings with additional analysis.

## 17. Reusable Heatmap Function

```python
def plot_matrix_heatmap(
    matrix,
    title="Matrix heatmap",
    cmap="vlag",
    center=0,
    vmin=None,
    vmax=None,
    annot=False,
    fmt=".2f",
    figsize=(10, 8)
):
    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        matrix,
        cmap=cmap,
        center=center,
        vmin=vmin,
        vmax=vmax,
        annot=annot,
        fmt=fmt,
        linewidths=0.3,
        cbar=True,
        ax=ax
    )

    ax.set_title(title)
    fig.tight_layout()
    return fig, ax
```

Usage:

```python
corr = df.corr(numeric_only=True)

fig, ax = plot_matrix_heatmap(
    corr,
    title="Feature correlation matrix",
    cmap="vlag",
    center=0,
    vmin=-1,
    vmax=1,
    annot=True
)

plt.show()
```

For nonnegative aggregated values, choose a sequential palette and omit the zero-centered diverging interpretation.

## 18. Exercises

### Conceptual Questions

1. What is a matrix, and what does each cell represent in a heatmap?
2. Explain when a heatmap is more useful than a table.
3. What is the difference between `pivot()` and `pivot_table()`?
4. Why is a correlation matrix symmetric?
5. Explain Pearson, Spearman, and Kendall correlation.
6. Why is a diverging colormap suitable for correlation matrices?
7. What is the role of `center`, `vmin`, and `vmax`?
8. Why might you mask the upper triangle of a correlation matrix?
9. What does a z-score represent?
10. Why can feature scaling affect hierarchical clustering?
11. Explain the difference between `heatmap()` and `clustermap()`.
12. What does a dendrogram communicate?
13. Why does clustering not prove that natural groups exist?
14. How can missing values affect correlation matrices?
15. Why is a confidence or significance claim not justified by color intensity alone?

### Coding Exercises

16. Create a correlation matrix from a numerical DataFrame.
17. Plot it using `sns.heatmap()` with two decimal annotations.
18. Change the palette from sequential to diverging and explain the difference.
19. Fix correlation color limits from -1 to 1.
20. Create an upper-triangle mask using NumPy.
21. Build a region-by-month matrix using `pivot_table()`.
22. Compare mean and sum aggregation heatmaps.
23. Create a standardized feature heatmap using z-scores.
24. Create a missing-value pattern heatmap.
25. Generate a clustermap with row clustering only.
26. Compare Euclidean distance with correlation distance.
27. Change linkage from average to complete and inspect the dendrogram.
28. Build a reusable heatmap function with configurable labels and color limits.

### Analytical Exercises

29. Find a dataset with correlated numerical features and identify redundant variables.
30. Explain why a near-zero Pearson correlation may coexist with a nonlinear relationship.
31. Create two comparable heatmaps with shared color limits.
32. Investigate whether an apparent cluster remains after changing feature scaling.
33. Write a report explaining matrix construction, transformations, color encoding, and limitations.

## 19. Mini-Project: Business Performance Matrix Dashboard

### Objective

Create a matrix-based visualization report that compares business performance across regions and time periods.

### Dataset Requirements

Use a dataset containing:
- A region, branch, product, or customer segment.
- A time period such as day, week, or month.
- A numerical metric such as revenue, orders, profit, or delivery time.

### Tasks

1. Validate categories, dates, numerical values, and missingness.
2. Construct a region-by-month pivot table.
3. Create a heatmap of total revenue.
4. Create a second heatmap of mean order value or another meaningful metric.
5. Use consistent color limits when comparing equivalent metrics.
6. Create a numerical-feature correlation heatmap if appropriate.
7. Create a standardized observation heatmap for selected numerical features.
8. Use a clustermap to explore similarity among regions or products.
9. Explain any visible patterns and possible operational meaning.
10. Document aggregation, transformations, missing-data handling, and limitations.

### Deliverables

- Reproducible Python script or notebook.
- At least five labeled heatmaps or matrix visualizations.
- Pivot-table output.
- A short interpretation report.
- A methods note describing color scales, transformations, and clustering choices.

### Evaluation Rubric

| Criterion | Weight |
|---|---:|
| Data validation and matrix construction | 20% |
| Correct aggregation and transformations | 15% |
| Color-scale and annotation choices | 20% |
| Interpretation and analytical reasoning | 20% |
| Clustering and limitations | 15% |
| Code quality and reproducibility | 10% |
| **Total** | **100%** |

## 20. Chapter Summary

Matrix visualization converts structured numerical data into color-encoded representations that make patterns easier to inspect. Seaborn's `heatmap()` supports annotations, masks, color limits, color bars, and label customization. Pandas pivot operations are useful for constructing matrices from long-form data.

Correlation heatmaps summarize pairwise associations, but correlation does not establish causation and can conceal nonlinear patterns or confounding. Standardization makes differently scaled features more comparable, while hierarchical clustering reorders rows and columns according to a selected distance and linkage method.

A reliable heatmap requires a meaningful matrix, a defensible transformation, a correctly chosen color scale, readable labels, and careful interpretation.

## 21. Further Reading

- Seaborn documentation — `heatmap`: https://seaborn.pydata.org/generated/seaborn.heatmap.html
- Seaborn documentation — `clustermap`: https://seaborn.pydata.org/generated/seaborn.clustermap.html
- Seaborn tutorial — Plotting with categorical data: https://seaborn.pydata.org/tutorial.html
- Pandas documentation — `DataFrame.pivot`: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pivot.html
- Pandas documentation — `DataFrame.pivot_table`: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pivot_table.html
- SciPy documentation — Hierarchical clustering: https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html

