# Chapter 16: PairGrid and JointGrid

## Chapter promise

Learn to build fully customized pairwise and joint visualizations using Seaborn's lower-level `PairGrid` and `JointGrid` classes, mapping different plotting functions to specific axes and controlling the resulting figure-level structure.

## Learning Objectives

By the end of this chapter, you will be able to:

1. Explain when to use `PairGrid` and `JointGrid` instead of `pairplot()` and `jointplot()`.
2. Construct a `PairGrid` and map different functions to diagonal, lower-triangle, and upper-triangle panels.
3. Use `map()`, `map_diag()`, `map_offdiag()`, `map_lower()`, and `map_upper()` correctly.
4. Build a `JointGrid` and independently customize its joint and marginal axes.
5. Combine Seaborn and Matplotlib functions within a single grid.
6. Control hue semantics, category order, legends, axis labels, and layout.
7. Diagnose common issues involving function signatures, missing values, singular KDEs, and inconsistent scales.
8. Design reusable custom grid workflows for exploratory analysis and reporting.

## 1. Why PairGrid and JointGrid?

In Chapter 13, you learned `pairplot()` and `jointplot()`. They provide convenient high-level interfaces with sensible defaults. Their flexibility is sufficient for many common visualizations, but some analytical tasks require more control.

Use `PairGrid` when you need to:

- Map scatter plots to the lower triangle and density contours to the upper triangle.
- Use histograms on the diagonal but regression fits in selected off-diagonal panels.
- Build a corner layout with custom plot functions.
- Apply custom annotations or Matplotlib functions to individual panels.

Use `JointGrid` when you need to:

- Choose a custom central plot independently from marginal plots.
- Combine a hexbin or KDE center with ECDF marginals.
- Add custom reference lines, annotations, or axis formatting.
- Control the joint and marginal axes separately.

**Core distinction:** `pairplot()` and `jointplot()` are high-level convenience functions. `PairGrid` and `JointGrid` expose the grid structure and mapping workflow.

## 2. Dataset for This Chapter

We will use a reproducible synthetic dataset with four numeric features and one categorical grouping variable.

```python
import numpy as np
import pandas as pd
import seaborn as sns

rng = np.random.default_rng(1601)
n = 420

group = rng.choice(["Alpha", "Beta", "Gamma"], n)
effect = pd.Series(group).map({
    "Alpha": 0.0,
    "Beta": 0.8,
    "Gamma": 1.5
}).to_numpy()

x = rng.normal(45 + 5 * effect, 10, n)
y = 0.65 * x + rng.normal(12 + 3 * effect, 7, n)
z = 0.35 * x + rng.normal(20 - 1.5 * effect, 8, n)
w = 0.4 * y + 0.25 * z + rng.normal(10, 5, n)

df = pd.DataFrame({
    "Feature X": x,
    "Feature Y": y,
    "Feature Z": z,
    "Feature W": w,
    "Group": group
})

plot_df = df.dropna().copy()
```

A grid can use several variables, but the number of panels grows quickly. Select meaningful numeric features before constructing it.

## 3. PairGrid Architecture

`PairGrid` creates a matrix of Matplotlib axes. Each row and column corresponds to a selected variable. The plotting functions are mapped to different regions of that matrix.

```python
g = sns.PairGrid(
    data=plot_df,
    vars=["Feature X", "Feature Y", "Feature Z"],
    hue="Group",
    palette="Set2",
    height=2.3,
    diag_sharey=False
)
```

### 3.1 Important Constructor Parameters

| Parameter | Purpose |
|---|---|
| `data` | DataFrame or compatible data source |
| `hue` | Categorical variable for color semantics |
| `vars` | Variables used on both axes |
| `x_vars` | Variables used for columns |
| `y_vars` | Variables used for rows |
| `hue_order` | Explicit order of hue levels |
| `palette` | Color mapping for hue levels |
| `hue_kws` | Additional keyword mappings for hue levels |
| `corner` | If `True`, construct only the lower triangle and diagonal |
| `diag_sharey` | Whether diagonal axes share y scales with off-diagonal axes |
| `height` | Height of each facet in inches |
| `aspect` | Width-to-height ratio of each facet |
| `layout_pad` | Padding between panels during layout |

`PairGrid` itself does not decide which plot type belongs in each cell. You decide that by mapping functions.

## 4. Mapping Functions to PairGrid Regions

The main mapping methods are:

| Method | Panels affected | Typical use |
|---|---|---|
| `map()` | All grid axes | Apply one function throughout the grid |
| `map_diag()` | Diagonal | Univariate histograms or KDE |
| `map_offdiag()` | Off-diagonal | Same function for all variable pairs |
| `map_lower()` | Lower triangle | Scatter or regression plots |
| `map_upper()` | Upper triangle | KDE contours or other relationship plots |

### 4.1 A Different Function in Each Region

```python
g = sns.PairGrid(
    plot_df,
    vars=["Feature X", "Feature Y", "Feature Z"],
    hue="Group",
    palette="Set2",
    diag_sharey=False
)

g.map_lower(sns.scatterplot, alpha=0.55, s=20)
g.map_diag(sns.histplot, element="step", fill=False, bins=16)
g.map_upper(sns.kdeplot, levels=5, warn_singular=False)

g.add_legend(title="Group")
g.fig.suptitle("Different functions in each PairGrid region", y=1.03)
plt.show()
```

![PairGrid with different mapped functions](Seaborn_Chapter_16_Assets/pairgrid_mapped_regions.png)

This design places raw observations in the lower triangle, univariate distributions on the diagonal, and smooth density contours in the upper triangle.

### 4.2 Mapping One Function Everywhere

```python
g = sns.PairGrid(
    plot_df,
    vars=["Feature X", "Feature Y", "Feature Z"]
)

g.map(sns.scatterplot, alpha=0.5, s=18)
plt.show()
```

Use `map()` when one function is appropriate for both diagonal and off-diagonal axes. In most analytical grids, diagonal panels represent univariate distributions, so mapping one bivariate function everywhere may not be ideal.

### 4.3 Mapping Only Off-Diagonal Panels

```python
g = sns.PairGrid(
    plot_df,
    vars=["Feature X", "Feature Y", "Feature Z"]
)

g.map_offdiag(sns.scatterplot, alpha=0.5, s=18)
g.map_diag(sns.histplot, bins=18)
plt.show()
```

This is a useful pattern when all pairwise relationships should use the same function while diagonal distributions use a separate function.

## 5. Corner PairGrid

A full pair matrix contains mirrored comparisons. `corner=True` creates only the lower triangle and diagonal.

```python
g = sns.PairGrid(
    plot_df,
    vars=["Feature X", "Feature Y", "Feature W"],
    hue="Group",
    palette="Set2",
    corner=True
)

g.map_lower(
    sns.regplot,
    scatter_kws={"alpha": 0.35, "s": 16},
    line_kws={"linewidth": 1.5}
)
g.map_diag(sns.histplot, bins=18, element="step", fill=False)
g.add_legend(title="Group")
plt.show()
```

![Corner PairGrid with regression](Seaborn_Chapter_16_Assets/pairgrid_corner_regression.png)

When `corner=True`, upper-triangle axes do not exist. Map functions to the lower triangle and diagonal rather than expecting upper panels.

## 6. Customizing Diagonal and Off-Diagonal Plots

A PairGrid can mix plotting libraries and plotting styles.

```python
g = sns.PairGrid(
    plot_df,
    vars=["Feature X", "Feature Y", "Feature Z", "Feature W"],
    corner=True,
    height=2.0
)

g.map_lower(
    sns.scatterplot,
    color="#4C72B0",
    alpha=0.45,
    s=14
)

g.map_diag(
    sns.histplot,
    color="#55A868",
    bins=15
)

plt.show()
```

![Four-feature PairGrid](Seaborn_Chapter_16_Assets/pairgrid_four_features.png)

Possible combinations include:

- Scatter + histogram.
- Regression + KDE.
- Hexbin + histogram.
- Scatter + ECDF on the diagonal, when the mapping and axis semantics are handled carefully.

Do not select plot types merely for variety. Each region should answer a clear statistical question.

## 7. Hue Semantics and Legends

`hue` assigns colors to categories across the grid. Keep the mapping consistent across all panels.

```python
g = sns.PairGrid(
    plot_df,
    vars=["Feature X", "Feature Y", "Feature Z"],
    hue="Group",
    hue_order=["Alpha", "Beta", "Gamma"],
    palette="Set2"
)

g.map_lower(sns.scatterplot, alpha=0.55, s=20)
g.map_diag(sns.histplot, element="step", fill=False)
g.add_legend(title="Experimental group")
```

If you use different functions in different regions, verify that each function supports the hue-related arguments supplied by PairGrid. Some Matplotlib functions do not understand Seaborn's hue semantics.

## 8. JointGrid Architecture

`JointGrid` creates a central joint axis and two marginal axes. It does not automatically choose the plotting functions.

```python
g = sns.JointGrid(
    data=plot_df,
    x="Feature X",
    y="Feature Y",
    height=6,
    ratio=4,
    space=0.12
)
```

### 8.1 Important Constructor Parameters

| Parameter | Purpose |
|---|---|
| `data` | Source DataFrame |
| `x` | Variable for the horizontal axis |
| `y` | Variable for the vertical axis |
| `hue` | Optional grouping variable |
| `hue_order` | Explicit hue-level order |
| `palette` | Color mapping |
| `height` | Overall figure height in inches |
| `ratio` | Approximate joint-to-marginal axis size ratio |
| `space` | Space between joint and marginal axes |
| `xlim`, `ylim` | Axis limits |
| `marginal_ticks` | Whether marginal axes show tick labels |

The central plot is drawn on `ax_joint`. The marginal plots are drawn on `ax_marg_x` and `ax_marg_y`.

## 9. Plotting on JointGrid

The main methods are:

- `plot_joint(func, **kwargs)` — draw on the central joint axis.
- `plot_marginals(func, **kwargs)` — draw on both marginal axes.
- `plot(func, **kwargs)` — draw a compatible function on all three axes.

### 9.1 Custom Scatter and Marginal Histograms

```python
g = sns.JointGrid(
    data=plot_df,
    x="Feature X",
    y="Feature Y",
    height=6
)

g.plot_joint(
    sns.scatterplot,
    alpha=0.55,
    s=22,
    color="#4C72B0"
)

g.plot_marginals(
    sns.histplot,
    bins=20,
    color="#55A868",
    alpha=0.65
)

g.set_axis_labels("Feature X", "Feature Y")
plt.show()
```

![JointGrid scatter and histograms](Seaborn_Chapter_16_Assets/jointgrid_custom_scatter_hist.png)

This approach gives direct control over the central relationship and both marginal distributions.

### 9.2 KDE Contours with Marginal KDE

```python
g = sns.JointGrid(
    data=plot_df,
    x="Feature Y",
    y="Feature W",
    height=6
)

g.plot_joint(
    sns.kdeplot,
    levels=7,
    fill=False,
    color="#4C72B0",
    warn_singular=False
)

g.plot_marginals(
    sns.kdeplot,
    fill=True,
    alpha=0.25,
    color="#55A868",
    warn_singular=False
)

g.set_axis_labels("Feature Y", "Feature W")
plt.show()
```

![JointGrid KDE contours](Seaborn_Chapter_16_Assets/jointgrid_kde_contours.png)

KDE bandwidth and sample size affect the shape of the estimate. For small or highly correlated samples, the density estimate may be unstable. Compare it with raw observations or a histogram.

### 9.3 Hexbin with ECDF Marginals

You can combine a Matplotlib function in the center with Seaborn functions on the margins.

```python
g = sns.JointGrid(
    data=plot_df,
    x="Feature X",
    y="Feature W",
    height=6
)

g.plot_joint(
    plt.hexbin,
    gridsize=24,
    mincnt=1,
    cmap="mako"
)

g.plot_marginals(
    sns.ecdfplot,
    color="#DD8452",
    linewidth=2
)

g.set_axis_labels("Feature X", "Feature W")
plt.show()
```

![JointGrid hexbin and ECDF](Seaborn_Chapter_16_Assets/jointgrid_hex_ecdf.png)

This is useful when the central point cloud is dense but the marginal cumulative distributions are also important.

## 10. Direct Axis Access and Matplotlib Integration

Grid objects expose their underlying Matplotlib figure and axes.

For `PairGrid`:

```python
g = sns.PairGrid(
    plot_df,
    vars=["Feature X", "Feature Y", "Feature Z"],
    corner=True
)

g.map_lower(sns.scatterplot, alpha=0.5)
g.map_diag(sns.histplot)

# Access the figure and axes after creating the grid.
print(g.fig)
print(g.axes.shape)

# Example: set a title on a specific existing panel.
g.axes[1, 0].set_title("Feature Y vs Feature X")
plt.show()
```

For `JointGrid`:

```python
g = sns.JointGrid(data=plot_df, x="Feature X", y="Feature Y")
g.plot_joint(sns.scatterplot, alpha=0.5)

g.ax_joint.set_title("Custom joint title")
g.ax_joint.axhline(plot_df["Feature Y"].median(), linestyle="--")
g.ax_marg_x.set_ylabel("Frequency")
plt.show()
```

Axis arrays may contain `None` entries in a corner PairGrid because the upper triangle is not constructed. Check that an axis exists before applying custom formatting.

## 11. Function Signatures and Common Mapping Errors

Grid mapping methods call plotting functions with data and axes according to the method being used. A function that expects `x` and `y` as positional arrays may not behave like a Seaborn function that expects variable names and a `data` parameter.

| Problem | Likely reason | Solution |
|---|---|---|
| Unexpected keyword `data` | Function does not accept DataFrame-style input | Use a compatible function or wrapper |
| Hue not applied | Matplotlib function does not support Seaborn hue semantics | Map groups manually or use a Seaborn function |
| KDE singular warning | Data have zero variance or near-perfect collinearity | Inspect data; choose another plot or adjust KDE settings |
| Blank panels | Missing data or mapping only some regions | Inspect subsets and map the intended regions |
| Wrong axis labels | Function uses positional arrays or custom labels | Set labels explicitly on the grid axes |
| Duplicate legends | Multiple mapping calls create legend entries | Add or configure the legend once |
| Crowded figure | Too many variables or insufficient facet size | Reduce variables or increase `height` |

## 12. PairGrid vs Pairplot and JointGrid vs Jointplot

| High-level function | Grid class | Use high-level function when | Use grid class when |
|---|---|---|---|
| `pairplot()` | `PairGrid` | Default pairwise matrix is sufficient | Each matrix region needs different functions |
| `jointplot()` | `JointGrid` | Standard joint and marginal design is sufficient | Joint and marginal plots need independent customization |

A useful workflow is to prototype with the high-level function, then move to the grid class when the design requires more control.

## 13. Performance and Design Considerations

For \(p\) variables, a full PairGrid has \(p^2\) axes. The number of unique off-diagonal pairs is:

$$
N_{\text{unique pairs}} = \frac{p(p-1)}{2}
$$

For 10 variables, there are 45 unique pairs. For 20 variables, there are 190. A custom function mapped into every panel can become expensive.

Best practices:

1. Select a small set of meaningful features.
2. Use `corner=True` when mirrored comparisons are redundant.
3. Use `height` and `aspect` to maintain readable panels.
4. Avoid expensive KDE computations on very large datasets without a reason.
5. Use a sample for exploratory layout design, then verify findings on the full data.
6. Keep axis scales and category color mappings consistent.
7. Export at adequate resolution and inspect the final image.

## 14. Practical Exercises

1. Construct a `PairGrid` for three numeric variables.
2. Map scatter plots to the lower triangle and histograms to the diagonal.
3. Add KDE contours to the upper triangle.
4. Repeat the same grid using `corner=True`.
5. Add a categorical hue variable and create a legend.
6. Set a custom hue order and palette.
7. Map a regression function to the lower triangle.
8. Compare `map()` with `map_offdiag()`.
9. Use `diag_sharey=False` and explain its effect.
10. Build a `JointGrid` with scatter and marginal histograms.
11. Replace the center with a KDE contour plot.
12. Use a hexbin center with ECDF marginals.
13. Access and customize `ax_joint`, `ax_marg_x`, and `ax_marg_y`.
14. Add a horizontal reference line to a JointGrid.
15. Add a custom title and axis labels to selected PairGrid panels.
16. Create a mapping error using an incompatible plotting function and correct it.
17. Investigate a KDE singular warning using a nearly constant feature.
18. Compare PairGrid and pairplot output for the same data.
19. Compare JointGrid and jointplot output for the same variables.
20. Build a reusable function that accepts a DataFrame and feature list and returns a customized PairGrid.

## 15. Mini-Project: Custom Statistical Grid Report

**Goal:** Create a custom pairwise and joint visualization report for a multivariate dataset.

**Tasks:**

1. Select at least four numeric features and one categorical grouping variable.
2. Inspect missingness, outliers, feature ranges, and group sizes.
3. Build a PairGrid with scatter plots below the diagonal, histograms on the diagonal, and KDE contours above the diagonal.
4. Build a corner PairGrid with groupwise regression plots.
5. Build a JointGrid with a central density or hexbin plot and marginal ECDFs.
6. Add clear labels, titles, legends, and reference lines.
7. Explain why each plotting function was assigned to its grid region.
8. Compare the custom grids with the corresponding high-level functions.
9. Document computational limitations and statistical caveats.

**Deliverables:** Reproducible notebook or Python script, at least three exported figures, interpretation report, and design rationale.

## 16. Summary

- `PairGrid` gives direct control over pairwise matrix structure and function mapping.
- `map_diag()`, `map_lower()`, `map_upper()`, and `map_offdiag()` target specific grid regions.
- `JointGrid` exposes a central joint axis and two marginal axes.
- `plot_joint()` and `plot_marginals()` let you independently choose plotting functions.
- Grid objects integrate with Matplotlib through their figure and axes attributes.
- Function signatures, hue support, missingness, KDE stability, and panel count must be considered.
- Use high-level functions for common designs and grid classes for custom designs.

## Further Reading

- [Seaborn: `PairGrid` API](https://seaborn.pydata.org/generated/seaborn.PairGrid.html)
- [Seaborn: `JointGrid` API](https://seaborn.pydata.org/generated/seaborn.JointGrid.html)
- [Seaborn: `pairplot()` API](https://seaborn.pydata.org/generated/seaborn.pairplot.html)
- [Seaborn: `jointplot()` API](https://seaborn.pydata.org/generated/seaborn.jointplot.html)
- [Seaborn tutorial: Multi-plot grids](https://seaborn.pydata.org/tutorial/axis_grids.html)

