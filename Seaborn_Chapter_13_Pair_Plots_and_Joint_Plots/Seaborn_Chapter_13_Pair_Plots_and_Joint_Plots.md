# Chapter 13: Pair Plots and Joint Plots

## Chapter promise

Learn to use Seaborn's `pairplot()` and `jointplot()` to inspect many pairwise relationships or investigate one bivariate relationship together with its marginal distributions.

## Learning Objectives

By the end of this chapter, you will be able to:

1. Explain joint, marginal, and conditional distributions and distinguish their visual roles.
2. Build and interpret pairwise scatterplot matrices with `sns.pairplot()`.
3. Control variables, diagonal plots, hue groups, plot kinds, and corner layouts.
4. Build focused bivariate visualizations with `sns.jointplot()`.
5. Select scatter, histogram, KDE, hexbin, regression, and residual views appropriately.
6. Recognize overplotting, nonlinear patterns, outliers, confounding, and misleading aggregation.
7. Prepare data and select features so pairwise visualizations remain computationally and statistically useful.

## 1. Why Pairwise Visualization Matters

A univariate plot answers questions about one variable. A pairwise plot asks how two variables behave together. This matters because relationships can be invisible in separate histograms: two features may be strongly associated, nonlinear, clustered, or affected by an outlier even when their individual distributions look ordinary.

A pair plot places many two-variable views into a matrix. A joint plot concentrates on one selected pair and adds the distributions of each variable along the margins.

Use these tools for **exploratory analysis**, not as automatic proof of causation or statistical significance.

## 2. Joint, Marginal, and Conditional Distributions

For two random variables \(X\) and \(Y\):

- **Joint distribution** describes the probability behavior of \(X\) and \(Y\) together.
- **Marginal distribution** describes one variable while integrating or summing over the other.
- **Conditional distribution** describes one variable given a value or group of the other variable.

For continuous variables, the marginal density of \(X\) is obtained from the joint density by integration:

$$
f_X(x) = \int_{-\infty}^{\infty} f_{X,Y}(x,y)\,dy
$$

The conditional density is:

$$
f_{Y\mid X}(y\mid x) = \frac{f_{X,Y}(x,y)}{f_X(x)}
$$

A joint scatter plot displays observations in the \(X\)-\(Y\) plane. Marginal histograms or KDE curves summarize each axis separately. These marginal views do not, by themselves, reveal the full joint structure.

## 3. Prepare Data Before Plotting

Pair plots can generate many panels. Select meaningful numeric variables and handle missing values deliberately.

```python
import seaborn as sns
import pandas as pd

df = sns.load_dataset("penguins")

numeric_cols = ["bill_length_mm", "bill_depth_mm",
                "flipper_length_mm", "body_mass_g"]

analysis_df = df[numeric_cols + ["species"]].copy()

# Option A: complete-case analysis for this selected set.
analysis_df = analysis_df.dropna(subset=numeric_cols + ["species"])

# Check the resulting shape and data types.
print(analysis_df.shape)
print(analysis_df.dtypes)
```

`dropna()` is a choice, not a universal solution. If missingness is substantial or systematic, investigate its mechanism and consider an appropriate imputation or missing-data strategy before visualization.

## 4. Pair Plots with `sns.pairplot()`

`sns.pairplot()` is a figure-level interface. It creates a grid in which each off-diagonal panel shows a relationship between two selected variables and each diagonal panel shows a univariate distribution.

```python
import seaborn as sns
import matplotlib.pyplot as plt

penguins = sns.load_dataset("penguins").dropna()

g = sns.pairplot(
    data=penguins,
    vars=["bill_length_mm", "bill_depth_mm",
          "flipper_length_mm", "body_mass_g"],
    diag_kind="hist",
    plot_kws={"alpha": 0.55, "s": 24},
    diag_kws={"bins": 18},
    height=2.2
)

g.fig.suptitle("Penguin measurements: pairwise relationships", y=1.02)
plt.show()
```

![Basic pair plot](Seaborn_Chapter_13_Assets/pairplot_basic.png)

### 4.1 Reading the Matrix

For variables \(X_1, X_2, \ldots, X_p\), each off-diagonal cell compares one pair. The matrix is symmetric: the panel for \(X_i\) against \(X_j\) contains the same pair of variables as the panel for \(X_j\) against \(X_i\), with axes exchanged.

The diagonal contains one-variable distributions. It is not a relationship plot.

With \(p\) variables, the full matrix contains \(p^2\) panels, of which \(p(p-1)\) are off-diagonal. Because mirrored panels duplicate pair information, there are only \(p(p-1)/2\) unique variable pairs.

### 4.2 Important `pairplot()` Parameters

| Parameter | Purpose |
|---|---|
| `data` | DataFrame or compatible long-form data source |
| `hue` | Categorical variable used to color observations |
| `vars` | Explicit list of variables used on both axes |
| `x_vars`, `y_vars` | Separate variable selections for a rectangular grid |
| `kind` | Off-diagonal plot type: `"scatter"` or `"kde"` |
| `diag_kind` | Diagonal plot type: `"auto"`, `"hist"`, or `"kde"` |
| `corner` | If `True`, omit the upper triangle |
| `palette` | Colors for hue levels |
| `markers` | Marker style or styles for hue levels |
| `height` | Height of each subplot in inches |
| `aspect` | Aspect ratio of each subplot |
| `plot_kws` | Keyword arguments forwarded to off-diagonal plotting functions |
| `diag_kws` | Keyword arguments forwarded to diagonal plotting functions |
| `grid_kws` | Keyword arguments used when constructing the underlying grid |

**API note:** `pairplot()` supports `kind="scatter"` and `kind="kde"` for off-diagonal panels. Use `diag_kind="hist"` or `"kde"` for diagonal panels. If you need a histogram in every off-diagonal panel, use `PairGrid.map()` or another custom-grid workflow; that is covered in Chapter 16.

### 4.3 Hue: Compare Groups

A `hue` variable adds a categorical grouping dimension. It can reveal whether an apparent overall relationship is consistent across groups or whether groups occupy different regions.

```python
g = sns.pairplot(
    data=penguins,
    vars=["bill_length_mm", "bill_depth_mm", "body_mass_g"],
    hue="species",
    palette="Set2",
    diag_kind="hist",
    plot_kws={"alpha": 0.6, "s": 25},
    diag_kws={"element": "step", "fill": False},
    height=2.4
)
plt.show()
```

![Pair plot with hue groups](Seaborn_Chapter_13_Assets/pairplot_hue_groups.png)

Interpretation checklist:

- Are groups separated in one feature, several features, or only in combinations?
- Do groups have different slopes or different degrees of dispersion?
- Is one group much smaller, making its pattern harder to see?
- Are colors distinguishable and consistently mapped?

With many hue levels, the plot can become unreadable. Reduce the number of groups, use a carefully selected palette, or create separate focused plots.

### 4.4 Rectangular Grids with `x_vars` and `y_vars`

Use `x_vars` and `y_vars` when you want selected comparisons rather than every variable against every other variable.

```python
g = sns.pairplot(
    data=penguins,
    x_vars=["bill_length_mm", "bill_depth_mm"],
    y_vars=["flipper_length_mm", "body_mass_g"],
    hue="species",
    height=2.8,
    aspect=1.1,
    plot_kws={"alpha": 0.65, "s": 28}
)
plt.show()
```

This produces a rectangular grid of selected comparisons. It is often a better design when the analysis has a small set of target variables and a larger set of candidate predictors.

### 4.5 Corner Plots

Because the upper and lower triangles contain mirrored pairs, `corner=True` can reduce visual duplication.

```python
g = sns.pairplot(
    data=penguins,
    vars=["bill_length_mm", "bill_depth_mm",
          "flipper_length_mm", "body_mass_g"],
    corner=True,
    diag_kind="kde",
    plot_kws={"alpha": 0.55, "s": 22},
    diag_kws={"fill": True}
)
plt.show()
```

![Corner pair plot](Seaborn_Chapter_13_Assets/pairplot_corner.png)

A corner plot saves space, but it does not add new statistical information. Choose one triangle based on readability.

### 4.6 KDE Pair Plots

KDE contours can reveal smooth concentration patterns when point clouds overlap heavily.

```python
g = sns.pairplot(
    data=penguins,
    vars=["bill_length_mm", "bill_depth_mm", "body_mass_g"],
    kind="kde",
    diag_kind="kde",
    plot_kws={"levels": 6, "thresh": 0.08},
    diag_kws={"fill": True}
)
plt.show()
```

![KDE pair plot](Seaborn_Chapter_13_Assets/pairplot_kde.png)

KDE is a smoothed estimate, not a direct count of observations. Its appearance depends on bandwidth, sample size, dimensionality, and boundary behavior. For small samples, highly correlated variables, or nearly singular data, KDE may be unstable or fail to produce a meaningful estimate.

## 5. Joint Plots with `sns.jointplot()`

`sns.jointplot()` focuses on one \(X,Y\) pair. It places a bivariate plot in the center and univariate marginal plots along the top and right sides.

```python
g = sns.jointplot(
    data=penguins,
    x="bill_length_mm",
    y="flipper_length_mm",
    kind="scatter",
    height=6,
    ratio=4,
    space=0.12,
    joint_kws={"alpha": 0.6, "s": 28},
    marginal_kws={"bins": 20}
)
plt.show()
```

![Joint scatter plot with marginal histograms](Seaborn_Chapter_13_Assets/jointplot_scatter_marginals.png)

### 5.1 Main `jointplot()` Parameters

| Parameter | Purpose |
|---|---|
| `data` | Data source |
| `x`, `y` | Variables for the two axes |
| `hue` | Optional categorical grouping variable |
| `kind` | Central plot type |
| `height` | Overall figure height in inches |
| `ratio` | Approximate ratio of joint-axis size to marginal-axis size |
| `space` | Separation between joint and marginal axes |
| `palette` | Colors used for hue groups |
| `joint_kws` | Arguments passed to the central plotting function |
| `marginal_kws` | Arguments passed to marginal plotting functions |
| `hue_order` | Explicit order for hue levels |
| `dropna` | Whether rows with missing values in plotted variables are dropped |

The function returns a `JointGrid` object. It is useful to know this return type, but custom grid mapping and low-level layout control are treated in Chapter 16.

### 5.2 Choosing the Central Plot Kind

| `kind` | Central panel | Useful when |
|---|---|---|
| `"scatter"` | Individual observations | Sample size is manageable and point-level structure matters |
| `"hist"` | 2D histogram | You want binned joint counts or density |
| `"kde"` | Bivariate KDE | You want smooth density contours or filled regions |
| `"hex"` | Hexagonal bins | Dense point clouds suffer from overplotting |
| `"reg"` | Scatter with regression fit | You want a quick fitted trend and uncertainty band |
| `"resid"` | Residual plot | You want to inspect residual structure from a fitted relationship |

### 5.3 Hexbin for Dense Data

When many observations occupy the same region, a scatter plot can hide density because points overlap. Hexagonal binning aggregates observations into cells.

```python
g = sns.jointplot(
    data=penguins,
    x="bill_length_mm",
    y="body_mass_g",
    kind="hex",
    height=6,
    joint_kws={"gridsize": 25, "mincnt": 1, "cmap": "mako"},
    marginal_kws={"fill": True}
)
plt.show()
```

![Joint hexbin with marginal KDEs](Seaborn_Chapter_13_Assets/jointplot_hex_marginals.png)

Hexbin plots preserve local concentration better than opaque overlapping points, but bin size and color scaling affect interpretation. Always label the color meaning when producing a report-quality figure.

### 5.4 Regression and Residual Joint Plots

```python
# Regression view
g = sns.jointplot(
    data=penguins,
    x="bill_length_mm",
    y="body_mass_g",
    kind="reg",
    height=6,
    joint_kws={"scatter_kws": {"alpha": 0.45, "s": 20}}
)
plt.show()

# Residual view
g = sns.jointplot(
    data=penguins,
    x="bill_length_mm",
    y="body_mass_g",
    kind="resid",
    height=6
)
plt.show()
```

The regression line summarizes a fitted model under its assumptions. It does not establish causality. A residual plot is useful for checking whether residuals show curvature, changing variance, or other systematic structure. For a deeper treatment of regression visualization, revisit Chapter 11.

## 6. Interpreting Pairwise Patterns Correctly

### 6.1 Linear and Nonlinear Relationships

A narrow diagonal cloud may indicate a strong linear association. A curved band may indicate a nonlinear relationship that Pearson correlation can understate. Always inspect the shape rather than relying only on a single correlation coefficient.

### 6.2 Outliers and Leverage

A small number of extreme observations can dominate a scatter panel and strongly affect a fitted trend. Check whether unusual points are data errors, valid rare cases, or observations from a different population. Do not remove them merely because they make the plot look untidy.

### 6.3 Group Structure and Confounding

A pooled relationship may differ from within-group relationships. A categorical `hue` variable can expose group separation, but it cannot control for every confounder. A classic warning is Simpson's paradox: an aggregate association can differ from, or even reverse, associations within subgroups.

### 6.4 Correlation Is Not Causation

Pair plots are exploratory. A visible association can arise from direct effects, reverse direction, shared causes, selection bias, or coincidence. Causal claims require a defensible study design and appropriate causal analysis.

## 7. Managing Overplotting and Complexity

Pairwise visualization scales quickly. With \(p\) variables there are \(p(p-1)/2\) unique pairs. For 12 variables, that is 66 unique pairs; for 30 variables, that is 435. Rendering and reviewing every panel may be inefficient.

Practical controls:

1. Select variables using domain knowledge and prior EDA.
2. Use `corner=True` to remove mirrored panels.
3. Use `alpha` and smaller marker sizes for dense scatter plots.
4. Use `kind="kde"` or a focused `jointplot(kind="hex")` when point overlap is severe.
5. Sample observations for initial exploration, then verify important findings on the full dataset.
6. Split unrelated feature families into separate figures.
7. Keep hue categories limited and use stable color mappings.

Do not treat a downsampled plot as a substitute for full-data validation. Rare subgroups and outliers can disappear under random sampling.

## 8. A Reusable Pairwise EDA Workflow

```python
import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset("penguins")

features = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g"
]

plot_df = df[features + ["species"]].dropna()

# 1. Check the selected data.
print(plot_df.shape)
print(plot_df[features].describe().T)

# 2. Scan all selected pairwise relationships.
g = sns.pairplot(
    plot_df,
    vars=features,
    hue="species",
    corner=True,
    diag_kind="hist",
    palette="Set2",
    plot_kws={"alpha": 0.55, "s": 22},
    diag_kws={"bins": 18},
    height=2.1
)
g.fig.suptitle("Pairwise EDA: penguin measurements", y=1.02)
plt.show()

# 3. Investigate one important relationship in more detail.
g = sns.jointplot(
    data=plot_df,
    x="flipper_length_mm",
    y="body_mass_g",
    hue="species",
    kind="scatter",
    height=6,
    joint_kws={"alpha": 0.6, "s": 25}
)
plt.show()
```

Record observations separately from hypotheses. For example: “body mass and flipper length show a positive association in this sample” is an observation. “Longer flippers cause greater body mass” is a causal hypothesis and is not established by this plot.

## 9. Common Mistakes and Edge Cases

| Mistake | Why it is a problem | Better approach |
|---|---|---|
| Plotting every numeric column | IDs and encoded categories can create meaningless panels | Select analytically meaningful continuous variables |
| Ignoring missing values | Different panels may use different effective samples or fail | Define a consistent missing-data policy |
| Using too many hue levels | Color and overlap make groups unreadable | Focus on fewer groups or facet separate analyses |
| Treating KDE as raw data | Smoothing can hide modes or create artifacts | Compare KDE with histogram or scatter |
| Interpreting correlation as causation | Association does not establish direction or mechanism | Use study design and causal methods |
| Ignoring group structure | Pooled trends can conceal subgroup patterns | Add hue and inspect within-group behavior |
| Using a huge pair plot in a report | Readers cannot interpret dozens of tiny panels | Present a selected corner plot and focused joint plots |
| Assuming `pairplot(kind="hist")` works | `pairplot()` off-diagonal `kind` is scatter or KDE | Use a custom `PairGrid` workflow when needed |

## 10. Practical Exercises

1. Load the `penguins` dataset and create a pair plot for all four measurement variables.
2. Compare `diag_kind="hist"` with `diag_kind="kde"`.
3. Add `hue="species"` and describe which pairs separate species most clearly.
4. Create a corner plot and count the unique off-diagonal pairs.
5. Use `x_vars` and `y_vars` to create a rectangular grid for two predictors and two outcomes.
6. Change marker size and transparency to improve readability.
7. Create a KDE pair plot and explain how smoothing changes the visual interpretation.
8. Compare scatter and KDE pair plots on the same variables.
9. Build a joint scatter plot with marginal histograms.
10. Build a joint hex plot for a dense pair and compare it with scatter.
11. Create a regression joint plot and explain what the confidence band represents.
12. Create a residual joint plot and identify any visible structure.
13. Add a hue variable to a joint plot and compare group-specific patterns.
14. Use a dataset with missing values and compare complete-case sample size before and after cleaning.
15. Identify an outlier and evaluate how it changes the apparent relationship.
16. Create a pair plot with an identifier column accidentally included; explain why the result is misleading.
17. Compare a pooled relationship with the relationships within each category.
18. Estimate the number of unique pairs for 8, 15, and 25 variables.
19. Randomly sample 20% of a dataset, compare the pair plot, and identify any patterns lost by sampling.
20. Write a short EDA report containing three observations, two hypotheses, and one limitation.

## 11. Mini-Project: Pairwise Analysis of a Multivariate Dataset

**Goal:** Produce a concise exploratory report that identifies promising relationships among numeric measurements and evaluates whether those relationships differ by category.

**Tasks:**

1. Load `penguins` or another multivariate dataset.
2. Select 3–5 meaningful numeric variables and one categorical grouping variable.
3. Document missing-value handling and final sample size.
4. Create a corner pair plot with a categorical `hue`.
5. Select the two most informative variable pairs and create focused joint plots.
6. Use at least one density-oriented view if overplotting is present.
7. Describe linearity, nonlinearity, clusters, outliers, and group differences.
8. State why the visual evidence does not establish causation.

**Deliverables:** Reproducible Python script or notebook, saved figures, a short interpretation report, and a limitations section.

## 12. Summary

- `pairplot()` provides a matrix of pairwise relationships and univariate diagonal distributions.
- `jointplot()` focuses on one pair and displays its joint structure with marginal distributions.
- `hue` helps inspect group structure, but does not automatically adjust for confounding.
- Scatter, KDE, and hexbin views answer different visual questions.
- Feature selection is essential because pairwise panel counts grow quadratically.
- Visual patterns generate hypotheses; they do not prove causality.

## Further Reading

- [Seaborn: `pairplot()` API](https://seaborn.pydata.org/generated/seaborn.pairplot.html)
- [Seaborn: `jointplot()` API](https://seaborn.pydata.org/generated/seaborn.jointplot.html)
- [Seaborn: PairGrid](https://seaborn.pydata.org/generated/seaborn.PairGrid.html)
- [Seaborn: JointGrid](https://seaborn.pydata.org/generated/seaborn.JointGrid.html)
- [Seaborn tutorial](https://seaborn.pydata.org/tutorial.html)

