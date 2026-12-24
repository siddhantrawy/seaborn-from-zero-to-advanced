# Chapter 7: Bivariate Distribution Visualization — 2D Histograms KDE and ECDF Plots

## Chapter Promise

By the end of this chapter, you will be able to visualize, estimate, compare, and interpret the joint distribution of two numerical variables using two-dimensional histograms, bivariate kernel density estimation (KDE), density contours, and marginal distribution views in Seaborn.

## Learning Objectives

After completing this chapter, you will be able to:

1. Distinguish a univariate distribution from a bivariate joint distribution.
2. Explain joint, marginal, and conditional distributions.
3. Build 2D histograms with `sns.histplot()` and control binning, normalization, thresholds, and color bars.
4. Interpret the difference between bin counts, probability, and probability density.
5. Estimate bivariate density with `sns.kdeplot()` and explain bandwidth, contour levels, thresholds, and boundary behavior.
6. Compare bivariate distributions across groups using `hue`.
7. Use `sns.jointplot()` for a compact joint-plus-marginal view.
8. Choose an appropriate visualization for dense, sparse, multimodal, or differently scaled data.
9. Avoid common statistical and visual interpretation errors.
10. Apply bivariate distribution plots to exploratory data analysis (EDA) and machine-learning workflows.

## 1. Introduction: From One Variable to Two

Chapter 6 focused on the distribution of one numerical variable at a time. A histogram, KDE curve, or ECDF answers questions such as:

- Where are the observations concentrated?
- Is the distribution skewed?
- Are there multiple modes?
- How heavy are the tails?

Many analytical questions involve two numerical variables simultaneously:

- How are height and weight distributed together?
- Where do customer age and annual spending concentrate?
- Do engine displacement and fuel consumption form clusters?
- Are two sensor measurements jointly concentrated in particular regions?

A bivariate distribution describes how two variables occur together. It contains more information than two separate univariate plots because it preserves the pairing between observations.

Let the two random variables be \(X\) and \(Y\). Their joint probability density function (PDF), when a continuous density exists, is written as:

$$
f_{X,Y}(x,y)
$$

The joint density describes concentration over the two-dimensional plane. It is not simply the product of two separate densities unless \(X\) and \(Y\) are independent:

$$
f_{X,Y}(x,y) = f_X(x)f_Y(y)
\quad \text{only when } X \text{ and } Y \text{ are independent}
$$

**Important:** A bivariate distribution plot is not automatically a correlation plot, regression plot, or causal analysis. It visualizes where paired observations or estimated density occur. Relationship interpretation is developed further in Chapter 8.

## 2. Joint, Marginal, and Conditional Distributions

### 2.1 Joint distribution

The joint distribution represents the behavior of \(X\) and \(Y\) together. A 2D histogram divides the plane into rectangular cells and counts observations in each cell. A bivariate KDE estimates a smooth density surface.

For a region \(A\) in the plane:

$$
P((X,Y) \in A) = \iint_A f_{X,Y}(x,y)\,dx\,dy
$$

### 2.2 Marginal distributions

A marginal distribution describes one variable while integrating or summing over the other. For continuous variables:

$$
f_X(x) = \int_{-\infty}^{\infty} f_{X,Y}(x,y)\,dy
$$

$$
f_Y(y) = \int_{-\infty}^{\infty} f_{X,Y}(x,y)\,dx
$$

A joint plot often places the distribution of \(X\) above or beside the central bivariate plot and the distribution of \(Y\) on the other margin.

### 2.3 Conditional distributions

A conditional distribution describes one variable given a value or range of the other. For continuous variables:

$$
f_{Y\mid X}(y\mid x) =
\frac{f_{X,Y}(x,y)}{f_X(x)}
\quad \text{when } f_X(x)>0
$$

A bivariate density plot can suggest that conditional behavior changes across \(X\), but it does not directly estimate every conditional distribution. Use dedicated conditional or regression methods when that is the analytical target.

### 2.4 Why separate histograms are insufficient

Two datasets can have identical marginal distributions for \(X\) and \(Y\), yet very different pairings. The joint distribution preserves the pairing and reveals structure that separate histograms cannot show.

## 3. Two-Dimensional Histograms

### 3.1 Concept

A 2D histogram partitions the \(X\)-\(Y\) plane into rectangular bins. Each bin represents an interval along \(X\) and an interval along \(Y\). The color encodes a statistic calculated from the observations inside that cell.

If the bin edges are:

$$
x_0 < x_1 < \cdots < x_m
\qquad
y_0 < y_1 < \cdots < y_n
$$

then the cell \((i,j)\) contains observations satisfying:

$$
x_i \leq X < x_{i+1},
\qquad
y_j \leq Y < y_{j+1}
$$

The default statistic is generally the number of observations in each cell.

### 3.2 Basic 2D histogram with `histplot`

```python
import seaborn as sns
import matplotlib.pyplot as plt

penguins = sns.load_dataset("penguins").dropna(
    subset=["bill_length_mm", "bill_depth_mm"]
)

fig, ax = plt.subplots(figsize=(8, 6))

sns.histplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    bins=30,
    cbar=True,
    ax=ax
)

ax.set(
    title="Joint distribution of penguin bill measurements",
    xlabel="Bill length (mm)",
    ylabel="Bill depth (mm)"
)

plt.tight_layout()
plt.show()
```

**Interpretation:** Each colored rectangle summarizes the number of penguins whose bill-length and bill-depth measurements fall inside that cell. Dense regions indicate combinations that occur frequently.

### 3.3 Controlling bin resolution

The bin configuration strongly affects the appearance and interpretation of a 2D histogram.

| Parameter | Purpose | Typical use |
|---|---|---|
| `bins` | Number of bins or bin specification for each axis | Control overall resolution |
| `binwidth` | Width of bins in data units | Use interpretable measurement intervals |
| `binrange` | Range covered by the bins | Compare plots on a common domain |
| `pthresh` | Hide cells below a proportion threshold | Reduce visual noise in sparse regions |
| `pmax` | Set the proportion represented by the maximum color intensity | Improve contrast when a few cells dominate |
| `thresh` | Threshold below which cells are not drawn | Hide low-valued cells |
| `cbar` | Display a color bar | Explain the color encoding |

Use a fixed bin specification when comparing multiple datasets. If each plot chooses its own bins, apparent differences may be caused by different bin boundaries rather than genuine distribution changes.

**Example: compare coarse and fine binning**

```python
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.histplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    bins=12,
    cbar=True,
    ax=axes[0]
)
axes[0].set_title("Coarser bins")

sns.histplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    bins=40,
    cbar=True,
    ax=axes[1]
)
axes[1].set_title("Finer bins")

plt.tight_layout()
plt.show()
```

- Too few bins can merge distinct clusters and hide local structure.
- Too many bins can create many empty or low-count cells and make the plot noisy.
- Bin selection is a resolution decision, not a cosmetic detail.

### 3.4 `bins`, `binwidth`, and `binrange`

Use `bins` when you want to specify the number of intervals. Use `binwidth` when a fixed measurement interval is meaningful. Use `binrange` to restrict the displayed domain or to ensure comparable bin boundaries.

```python
sns.histplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    binwidth=(2, 1),
    binrange=((30, 65), (10, 25)),
    cbar=True
)
plt.show()
```

The pair values correspond to the \(X\) and \(Y\) axes. Ensure that the chosen range is appropriate for the data; observations outside the specified range will not contribute to the displayed bins.

### 3.5 Histogram statistics and normalization

The `stat` parameter controls what each bin represents.

| `stat` | Meaning | Interpretation |
|---|---|---|
| `"count"` | Number of observations in a bin | Raw frequency |
| `"frequency"` | Count divided by bin area/width convention used by the histogram | Frequency per unit bin measure |
| `"probability"` | Bin count divided by total count | Probability mass assigned to each bin |
| `"percent"` | Probability multiplied by 100 | Percentage of observations |
| `"density"` | Normalized density | Integrated density over the plane is approximately 1 |

For a 2D histogram, the bin area matters for density. If a cell has width \(\Delta x\) and height \(\Delta y\), its area is:

$$
A_{ij} = \Delta x_i \Delta y_j
$$

A density estimate for a cell is conceptually proportional to:

$$
\widehat f_{ij} =
\frac{n_{ij}}{N\,\Delta x_i\,\Delta y_j}
$$

for equal or appropriately handled cell areas, where \(n_{ij}\) is the cell count and \(N\) is the total number of observations included.

The distinction is important:

- **Count** answers: How many observations are in this cell?
- **Probability** answers: What fraction of all observations fall in this cell?
- **Density** answers: How concentrated is probability per unit area?

With unequal bin areas, density is especially important for comparing concentration fairly.

```python
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.histplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    bins=25,
    stat="count",
    cbar=True,
    ax=axes[0]
)
axes[0].set_title("Bin counts")

sns.histplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    bins=25,
    stat="density",
    cbar=True,
    ax=axes[1]
)
axes[1].set_title("Probability density")

plt.tight_layout()
plt.show()
```

### 3.6 Thresholds and sparse cells

Large datasets can produce a dense central region surrounded by many cells containing only one or two observations. Threshold parameters can suppress weak cells.

```python
sns.histplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    bins=35,
    pthresh=0.05,
    cbar=True
)
plt.title("2D histogram with low-proportion cells hidden")
plt.show()
```

Thresholding improves legibility but can conceal rare observations. Do not use it when the tails or rare combinations are the primary subject of analysis.

### 3.7 Reading a 2D histogram

Inspect a 2D histogram systematically:

1. Identify the axes, units, and plotted range.
2. Read the color bar to identify the encoded statistic.
3. Locate high-density or high-count regions.
4. Check whether there are multiple separated regions.
5. Inspect sparse areas and possible outliers.
6. Check bin width and boundaries before comparing plots.

A 2D histogram is a discretized view. Its apparent rectangular patterns are partly determined by the bin grid.

## 4. Bivariate Kernel Density Estimation (KDE)

### 4.1 What is bivariate KDE?

A bivariate KDE estimates a smooth density surface from paired observations. Instead of counting observations in rectangular bins, it places a smooth kernel around each observation and combines their contributions.

For observations \((x_i,y_i)\), a simplified isotropic bivariate KDE is:

$$
\widehat f(x,y) =
\frac{1}{N h^2}
\sum_{i=1}^{N}
K\left(
\frac{x-x_i}{h},
\frac{y-y_i}{h}
\right)
$$

where:

- \(N\) is the number of observations.
- \(K\) is a two-dimensional kernel function.
- \(h\) is the bandwidth.
- \((x_i,y_i)\) is an observed pair.

In practical KDE implementations, bandwidth can be represented through a covariance matrix or separate scale factors. The equation above is a simplified conceptual form.

### 4.2 Gaussian kernel intuition

A common kernel is Gaussian. In two dimensions, an isotropic Gaussian kernel has the form:

$$
K(u,v) =
\frac{1}{2\pi}
\exp\left(-\frac{u^2+v^2}{2}\right)
$$

Each observation contributes a smooth mound. Summing these mounds produces the estimated density surface.

KDE is a smoothing estimator, not a direct count. A smooth region does not mean that the observations themselves form a continuous surface.

### 4.3 Basic bivariate KDE

```python
fig, ax = plt.subplots(figsize=(8, 6))

sns.kdeplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    fill=True,
    levels=12,
    thresh=0.05,
    cmap="mako",
    ax=ax
)

ax.set(
    title="Bivariate KDE of penguin bill measurements",
    xlabel="Bill length (mm)",
    ylabel="Bill depth (mm)"
)

plt.tight_layout()
plt.show()
```

- `fill=True` fills the regions between density contours.
- `levels` controls the number of contour levels.
- `thresh` suppresses the lowest-density region below a threshold.
- `cmap` selects the colormap.

### 4.4 Contour lines

A contour line joins points that have the same estimated density value. Nested contours often show the shape and concentration of the estimated distribution.

```python
sns.kdeplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    levels=8,
    color="black",
    linewidths=1.2
)

plt.title("Bivariate KDE contour lines")
plt.xlabel("Bill length (mm)")
plt.ylabel("Bill depth (mm)")
plt.show()
```

A contour is a level set of the estimated density. It is not a confidence interval unless a specific statistical construction makes it one. Do not label a KDE contour as a 95% confidence region by default.

### 4.5 Bandwidth and `bw_adjust`

Bandwidth determines how much the density estimate is smoothed.

- Small bandwidth: narrow kernels, detailed local variation, potentially noisy density.
- Large bandwidth: broad kernels, smoother surface, potentially merged modes.
- Appropriate bandwidth: reveals meaningful structure without overfitting sampling noise.

In Seaborn, `bw_adjust` scales the automatically selected bandwidth.

```python
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, factor in zip(axes, [0.5, 1.0, 2.0]):
    sns.kdeplot(
        data=penguins,
        x="bill_length_mm",
        y="bill_depth_mm",
        fill=True,
        levels=10,
        bw_adjust=factor,
        thresh=0.05,
        ax=ax
    )
    ax.set_title(f"bw_adjust = {factor}")

plt.tight_layout()
plt.show()
```

Bandwidth is one of the most influential KDE settings. Always examine whether the broad structure remains stable under reasonable bandwidth changes.

### 4.6 `cut`, `clip`, and `gridsize`

| Parameter | Purpose | Practical interpretation |
|---|---|---|
| `cut` | Extends the evaluation grid beyond the data by a multiple of bandwidth | Controls how far the estimated surface extends beyond observed values |
| `clip` | Restricts the evaluation grid to specified bounds | Useful when values have known physical limits |
| `gridsize` | Number of evaluation points along each dimension | Higher values create a finer evaluation grid at greater computational cost |
| `bw_adjust` | Multiplies the selected bandwidth | Controls smoothing |
| `levels` | Number or positions of contour levels | Controls contour detail |
| `thresh` | Lowest density proportion displayed | Controls low-density display |
| `fill` | Fills the contour regions | Produces filled density regions |

Example:

```python
sns.kdeplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    fill=True,
    levels=12,
    bw_adjust=1.1,
    cut=0,
    clip=((30, 65), (10, 25)),
    gridsize=150,
    thresh=0.03
)
plt.show()
```

Use `clip` only when the bounds are justified. Clipping a KDE does not correct the estimator's boundary bias; it only restricts where the estimate is evaluated or displayed.

### 4.7 Boundary bias and scaling

KDE can place density beyond a variable's natural boundary. For example, a measurement that cannot be negative may still show a KDE tail below zero. This is a boundary-bias issue.

Possible responses include:

- Restrict the display using scientifically justified bounds.
- Transform a strictly positive variable before density estimation.
- Use boundary-corrected density methods when rigorous boundary behavior is required.
- Prefer a histogram or another estimator if KDE's assumptions are unsuitable.

KDE is also sensitive to scale. If \(X\) is measured in thousands and \(Y\) in fractions, the smoothing geometry can be affected by the different scales. Understand the variable units and standardization before interpreting the surface.

## 5. Comparing 2D Histograms and Bivariate KDE

| Dimension | 2D histogram | Bivariate KDE |
|---|---|---|
| Representation | Rectangular bins | Smooth density surface |
| Main control | Bin edges and bin size | Bandwidth and kernel |
| Visual character | Discrete, grid-like | Continuous, smooth |
| Sparse data | Empty cells are visible | Smoothing can make sparse regions appear populated |
| Sensitivity | Bin origin and bin width | Bandwidth and boundary behavior |
| Interpretation | Counts, proportions, or density per cell | Estimated probability density |
| Best use | Transparent local counts and large datasets | Smooth structure and density contours |

Use a 2D histogram when exact bin-level counts are important. Use KDE when a smooth estimate of the overall density structure is useful. For robust EDA, inspect both rather than treating one as universally superior.

## 6. Grouped Bivariate Distributions

A categorical variable can divide observations into groups. The `hue` parameter allows separate bivariate distributions to be displayed.

### 6.1 Grouped 2D histograms

```python
sns.histplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    hue="species",
    bins=25,
    cbar=False,
    alpha=0.35
)
plt.title("Bivariate histogram by penguin species")
plt.show()
```

Overlapping filled histograms can become difficult to read. For many groups, use separate facets or compare groups in separate panels with common axis limits and bin boundaries.

### 6.2 Grouped bivariate KDE

```python
sns.kdeplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    hue="species",
    fill=True,
    levels=7,
    common_norm=False,
    alpha=0.3
)
plt.title("Bivariate KDE by species")
plt.show()
```

`common_norm` controls normalization across hue levels. With `common_norm=True`, the normalization is shared across groups; with `False`, each group is normalized independently. This changes what the displayed density magnitudes mean.

**Interpretation caution:** If each group is normalized independently, a small group can have a peak density comparable to a large group. The plot compares within-group shape and concentration, not group size. Always report group sample sizes separately when they matter.

### 6.3 Faceted comparison

```python
g = sns.FacetGrid(
    penguins,
    col="species",
    col_wrap=3,
    height=3.5,
    sharex=True,
    sharey=True
)

g.map_dataframe(
    sns.kdeplot,
    x="bill_length_mm",
    y="bill_depth_mm",
    fill=True,
    levels=8,
    thresh=0.05
)

g.set_axis_labels("Bill length (mm)", "Bill depth (mm)")
g.set_titles("{col_name}")
plt.show()
```

Shared axes make cross-panel comparisons easier. If axes are independent, each panel may look equally spread even when the groups have very different ranges.

## 7. Joint Plots: Joint Distribution Plus Marginals

`sns.jointplot()` creates a central bivariate plot and marginal plots for each variable. It is a figure-level function and returns a `JointGrid` object.

```python
g = sns.jointplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    kind="kde",
    fill=True,
    height=7,
    space=0.15
)

g.fig.suptitle("Joint and marginal distributions", y=1.02)
plt.show()
```

Common `kind` choices include:

| `kind` | Central view |
|---|---|
| `"scatter"` | Scatter plot |
| `"hist"` | Bivariate histogram |
| `"kde"` | Bivariate KDE |
| `"hex"` | Hexagonal binning |
| `"reg"` | Regression-oriented view |
| `"resid"` | Residual-oriented view |

This chapter focuses on distribution visualization. Regression and residual interpretation belong with relationship analysis and regression visualization. Advanced `JointGrid` composition is reserved for the dedicated advanced joint-visualization chapter.

### 7.1 Joint plots with `hue`

```python
g = sns.jointplot(
    data=penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    hue="species",
    kind="kde",
    height=7
)
plt.show()
```

When groups overlap, marginal plots and central contours may become crowded. Reduce the number of groups, use faceting, or create separate plots with consistent scales.

## 8. Reading Bivariate Density Patterns

### 8.1 Concentration and modes

A high-density region indicates that many observations occur near that part of the plane. Multiple separated peaks can indicate multimodality or subpopulations.

### 8.2 Orientation and shape

An elongated density region indicates that the variables vary together in a structured way. Its orientation may suggest positive or negative association, but it is not a substitute for a formal correlation or regression analysis.

### 8.3 Outliers and sparse regions

Observations far from the main concentration may be unusual. Check the raw records and measurement process before calling them errors. Rare combinations can be operationally important.

### 8.4 Clusters and subpopulations

Distinct density regions may correspond to different populations, segments, or data-generating processes. Add domain context and group labels before assigning meaning to clusters.

### 8.5 Density is not sample size

A normalized density plot describes concentration, not necessarily the number of observations in each group. If groups have different sample sizes, show sample counts alongside normalized density plots.

## 9. Practical EDA Workflow

Use the following sequence when exploring two numerical variables:

1. Validate the two columns, units, missing values, and impossible values.
2. Inspect separate univariate distributions (Chapter 6).
3. Plot a 2D histogram to understand local counts.
4. Plot a bivariate KDE to inspect smooth concentration and modes.
5. Compare KDE bandwidths to check whether the structure is stable.
6. Split by a meaningful category when group differences are relevant.
7. Keep axis limits and binning consistent for comparisons.
8. Investigate unusual regions in the original records.
9. Use correlation, regression, or conditional analysis for questions that require those methods.
10. Document the sample size, normalization, bin settings, and KDE settings.

### 9.1 Example: customer analytics

Suppose a customer dataset contains `age` and `annual_spend`. A 2D histogram can reveal which age-spending combinations are common. A KDE can show smooth concentration and possible segments. However, neither plot proves that age causes spending to increase or decrease.

### 9.2 Example: machine-learning feature analysis

For two numerical features, bivariate plots can help identify:

- Dense regions and rare feature combinations.
- Potential clusters or subpopulations.
- Nonlinear or multimodal structure.
- Distribution shifts between training and test data.
- Possible data-quality problems.

For train/test comparison, use common bin boundaries, common axis limits, and a clearly stated normalization. If the two samples differ in size, distinguish count plots from normalized density plots.

## 10. Common Mistakes and How to Avoid Them

| Mistake | Why it is problematic | Better practice |
|---|---|---|
| Calling a 2D histogram a correlation plot | It shows joint counts, not a correlation coefficient | Use correlation statistics for correlation |
| Comparing plots with different bin edges | Visual differences may be caused by binning | Fix bin edges and axis ranges |
| Treating KDE contours as confidence intervals | Density contours are not automatically inferential intervals | State exactly what contour levels represent |
| Using an excessively small bandwidth | Produces noisy local peaks | Compare several reasonable `bw_adjust` values |
| Using an excessively large bandwidth | Merges distinct modes | Inspect bandwidth sensitivity |
| Ignoring variable units | Unequal scales affect interpretation and smoothing | Check units and transformations |
| Comparing independently normalized groups as if counts were equal | Each group may have its own density scale | Show group sample sizes |
| Hiding sparse cells without checking them | Rare but important combinations may disappear | Inspect an unthresholded plot too |
| Overplotting many hue groups | Colors and contours become unreadable | Use facets or separate panels |
| Assuming a cluster has a known meaning | Visual clusters require domain validation | Investigate source records and context |

## 11. Code Reference: Essential Seaborn Functions

| Function | Role | Returns |
|---|---|---|
| `sns.histplot(x=..., y=...)` | 2D histogram | Matplotlib Axes |
| `sns.kdeplot(x=..., y=...)` | Bivariate KDE or contours | Matplotlib Axes |
| `sns.jointplot()` | Joint plot with marginal views | JointGrid |
| `sns.FacetGrid()` | Multi-panel grouped comparison | FacetGrid |
| `sns.set_theme()` | Set plotting theme | Theme configuration |

### 11.1 Reusable plotting functions

```python
import matplotlib.pyplot as plt
import seaborn as sns

def plot_2d_histogram(data, x, y, bins=30, stat="count"):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.histplot(
        data=data,
        x=x,
        y=y,
        bins=bins,
        stat=stat,
        cbar=True,
        ax=ax
    )
    ax.set(xlabel=x, ylabel=y, title=f"2D histogram: {x} vs {y}")
    fig.tight_layout()
    return fig, ax


def plot_bivariate_kde(data, x, y, bw_adjust=1, levels=10):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.kdeplot(
        data=data,
        x=x,
        y=y,
        fill=True,
        bw_adjust=bw_adjust,
        levels=levels,
        thresh=0.05,
        ax=ax
    )
    ax.set(xlabel=x, ylabel=y, title=f"Bivariate KDE: {x} vs {y}")
    fig.tight_layout()
    return fig, ax
```

Usage:

```python
fig, ax = plot_2d_histogram(
    penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    bins=30,
    stat="count"
)
plt.show()

fig, ax = plot_bivariate_kde(
    penguins,
    x="bill_length_mm",
    y="bill_depth_mm",
    bw_adjust=1.2
)
plt.show()
```

These functions return the figure and axes so the caller can further customize, save, or compose the plots.

## 12. Visual Reference Gallery

The following plots were generated with Seaborn using a deterministic synthetic dataset. They are included as visual references and do not depend on downloading Seaborn's example datasets.

### 12.1 Two-dimensional histogram: counts

![2D histogram counts](Seaborn_Chapter_07_Assets/two_dimensional_histogram_counts.png)

### 12.2 Two-dimensional histogram: density

![2D histogram density](Seaborn_Chapter_07_Assets/two_dimensional_histogram_density.png)

### 12.3 Filled bivariate KDE

![Filled bivariate KDE](Seaborn_Chapter_07_Assets/bivariate_kde_filled.png)

### 12.4 KDE contours with observations

![KDE contours with points](Seaborn_Chapter_07_Assets/bivariate_kde_contours_points.png)

### 12.5 Bivariate KDE by segment

![Grouped bivariate KDE](Seaborn_Chapter_07_Assets/bivariate_kde_by_segment.png)

### 12.6 Joint distribution with marginal KDEs

![Joint distribution with marginals](Seaborn_Chapter_07_Assets/joint_distribution_with_marginals.png)

## 13. Exercises

### Conceptual Questions

1. Define a bivariate distribution and explain how it differs from two univariate distributions.
2. What is the difference between a joint distribution and a marginal distribution?
3. Under what condition can the joint density be written as the product of marginal densities?
4. Why does a 2D histogram depend on bin boundaries?
5. Explain the difference between `stat="count"` and `stat="density"`.
6. What does KDE bandwidth control?
7. Why can a KDE show density outside the observed data range?
8. Why should a KDE contour not automatically be interpreted as a confidence interval?
9. What does `common_norm=False` mean when plotting groups?
10. Why should group sample sizes be reported when comparing normalized density plots?

### Coding Exercises

11. Load the `penguins` dataset and plot a 2D histogram of bill length and bill depth.
12. Repeat the plot with 10, 25, and 50 bins. Describe the changes.
13. Compare `count`, `probability`, and `density` statistics.
14. Create a bivariate KDE with filled contours.
15. Plot KDE contours without fill and overlay a sample of raw observations.
16. Compare `bw_adjust=0.5`, `1`, and `2`.
17. Use `clip` to restrict the KDE to a scientifically valid measurement range.
18. Compare the bivariate distributions of penguin species using `hue`.
19. Create separate KDE facets for each species with shared axes.
20. Create a `jointplot` and explain what the two marginal plots add.

### Analytical Exercises

21. Find a dataset with two numerical features and identify the densest joint region.
22. Identify whether the joint distribution appears unimodal or multimodal. Validate your interpretation.
23. Compare two groups with different sample sizes. Explain how normalization changes the visual conclusion.
24. Compare train and test distributions for two selected features using fixed bin edges.
25. Write a short EDA report explaining what a 2D histogram and KDE reveal—and what they do not establish.

## 14. Mini-Project: Bivariate Feature Distribution Audit

### Objective

Build a compact analysis that compares the joint distribution of two numerical features across meaningful groups.

### Dataset

Use the Seaborn `penguins` dataset, or a tabular dataset containing at least two numerical columns and one categorical column.

### Requirements

1. Inspect missing values and remove or handle invalid pairs explicitly.
2. Record the number of complete observations and group sizes.
3. Create a 2D histogram using counts.
4. Create a 2D histogram using density.
5. Create a filled bivariate KDE.
6. Compare at least three bandwidth settings.
7. Create a grouped KDE or faceted comparison.
8. Use consistent axis limits for group comparisons.
9. Identify dense regions, possible modes, and unusual observations.
10. Write a concise report with limitations and follow-up analyses.

### Deliverables

- A reproducible Python script or notebook.
- At least four labeled plots.
- A short written interpretation.
- A note describing bin settings, KDE bandwidth, normalization, and sample sizes.

### Evaluation Rubric

| Criterion | Weight |
|---|---:|
| Data validation and documentation | 15% |
| Correct 2D histogram implementation | 20% |
| Correct bivariate KDE implementation | 20% |
| Fair group comparison and normalization | 15% |
| Statistical interpretation | 20% |
| Code quality and reproducibility | 10% |
| **Total** | **100%** |

## 15. Best Practices Checklist

- [ ] Confirm that both variables are numerical and have meaningful units.
- [ ] Validate missing values, impossible values, and outliers.
- [ ] Inspect univariate distributions before interpreting the joint plot.
- [ ] Label axes and include units.
- [ ] State whether color represents count, probability, or density.
- [ ] Choose bins deliberately and keep them fixed for comparisons.
- [ ] Test KDE bandwidth sensitivity.
- [ ] Be cautious with boundaries and differently scaled variables.
- [ ] Report sample sizes when comparing groups.
- [ ] Use facets when overlapping groups become unreadable.
- [ ] Do not confuse density contours with confidence intervals.
- [ ] Do not infer causation from a bivariate distribution.
- [ ] Save plots with reproducible code and documented settings.

## 16. Chapter Summary

Bivariate distribution visualization describes how two numerical variables occur together. A 2D histogram partitions the plane into rectangular cells and summarizes observations using counts, proportions, or density. Its appearance depends on bin boundaries and resolution.

Bivariate KDE estimates a smooth density surface by combining kernel contributions from observed pairs. Its appearance depends strongly on bandwidth, grid resolution, and boundary behavior. Contours represent equal estimated density levels; they are not automatically confidence regions.

Marginal distributions summarize each variable separately, while a joint plot combines marginal views with a central bivariate visualization. Grouped comparisons require careful attention to normalization and sample size.

The central rule is to select the visualization based on the statistical question: use 2D histograms for transparent bin-level summaries, KDE for smooth density structure, and additional statistical methods when the question concerns correlation, prediction, causality, or conditional effects.

## 17. Further Reading

- Seaborn documentation — `histplot`: https://seaborn.pydata.org/generated/seaborn.histplot.html
- Seaborn documentation — `kdeplot`: https://seaborn.pydata.org/generated/seaborn.kdeplot.html
- Seaborn documentation — `jointplot`: https://seaborn.pydata.org/generated/seaborn.jointplot.html
- Seaborn tutorial — Distribution visualization: https://seaborn.pydata.org/tutorial/distributions.html
- Matplotlib documentation — Contour plots: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.contour.html

