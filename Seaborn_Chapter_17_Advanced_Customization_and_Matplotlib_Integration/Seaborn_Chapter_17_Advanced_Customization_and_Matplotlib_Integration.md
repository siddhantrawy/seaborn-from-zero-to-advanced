# Chapter 17: Advanced Customization and Matplotlib Integration

## Chapter promise

Develop publication-quality Seaborn visualizations by controlling Matplotlib figures, axes, scales, palettes, annotations, legends, layouts, and export settings without losing Seaborn's statistical plotting capabilities.

## Learning Objectives

By the end of this chapter, you will be able to:

1. Distinguish Seaborn figure-level and axes-level interfaces and customize their underlying Matplotlib objects.
2. Control themes, contexts, palettes, color normalization, typography, ticks, spines, grids, and axis scales.
3. Customize legends, colorbars, annotations, reference lines, and facet titles.
4. Manage multi-panel layouts using Matplotlib figures, axes arrays, and Seaborn grid objects.
5. Save reproducible, publication-ready visualizations in raster and vector formats.
6. Apply consistent styling through reusable plotting functions and `rcParams`.
7. Diagnose common layout, rendering, font, and export problems.

## 1. Seaborn and Matplotlib: Two Complementary Layers

Seaborn provides statistical plotting functions, semantic mappings, and attractive defaults. Matplotlib provides the lower-level figure and axes infrastructure used to position, format, annotate, and export those plots.

A useful mental model is:

- **Seaborn:** what statistical representation should be drawn?
- **Matplotlib:** where and how should the resulting visual elements be displayed?

Most Seaborn plotting functions accept an `ax` argument. Pass a Matplotlib `Axes` object when you want to place a Seaborn plot into a figure you control.

```python
import matplotlib.pyplot as plt
import seaborn as sns

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df, x="x", y="y", hue="group", ax=ax)

ax.set_title("Custom title")
ax.set_xlabel("Input feature")
ax.set_ylabel("Measured response")
fig.tight_layout()
plt.show()
```

## 2. Figure-Level vs Axes-Level Interfaces

An axes-level function draws onto one Matplotlib `Axes`. A figure-level function manages a complete figure or grid and generally returns a Seaborn grid object.

| Interface | Examples | Return object | Main customization route |
|---|---|---|---|
| Axes-level | `scatterplot`, `histplot`, `boxplot`, `heatmap`, `regplot` | Matplotlib `Axes` | Customize the supplied or returned `ax` |
| Figure-level | `relplot`, `displot`, `catplot`, `lmplot`, `pairplot`, `jointplot` | Seaborn grid object | Customize its `fig`, `axes`, or grid methods |

### 2.1 Axes-Level Example

```python
fig, ax = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="x",
    y="y",
    hue="group",
    style="group",
    ax=ax
)

ax.set_title("Relationship by group")
ax.set(xlabel="Feature X", ylabel="Feature Y")
ax.set_xlim(10, 90)
ax.set_ylim(-10, 120)

fig.tight_layout()
plt.show()
```

### 2.2 Figure-Level Example

```python
g = sns.relplot(
    data=df,
    x="x",
    y="y",
    col="group",
    hue="group",
    kind="scatter",
    height=3.5,
    aspect=1.1
)

g.set_axis_labels("Feature X", "Feature Y")
g.set_titles("{col_name}")
g.set(xlim=(10, 90), ylim=(-10, 120))

for ax in g.axes.flat:
    ax.axhline(50, color="gray", linestyle="--", linewidth=1)

g.fig.suptitle("Faceted relationship analysis", y=1.04)
g.tight_layout()
plt.show()
```

![FacetGrid shared formatting](Seaborn_Chapter_17_Assets/facetgrid_shared_formatting.png)

Do not pass an `ax` argument to a figure-level function that creates and manages its own grid. Instead, customize the returned grid object.

## 3. Themes, Styles, and Contexts

Seaborn separates style from context:

- **Style** controls visual elements such as background, grid, and axes appearance.
- **Context** scales visual elements such as fonts, lines, and markers for different output environments.

### 3.1 Available Styles

Common styles include:

- `darkgrid`
- `whitegrid`
- `dark`
- `white`
- `ticks`

```python
sns.set_style("whitegrid")

fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(data=df, x="x", hue="group", kde=True, ax=ax)
plt.show()
```

### 3.2 Context Scaling

```python
sns.set_context("paper")
sns.set_context("notebook")
sns.set_context("talk")
sns.set_context("poster")
```

Use `paper` for compact publication figures, `notebook` for ordinary analysis, `talk` for presentations, and `poster` for large-format displays.

### 3.3 Temporary Style Changes

Use context managers to prevent a local style choice from unintentionally affecting later plots.

```python
with sns.axes_style("whitegrid"):
    with sns.plotting_context("talk"):
        fig, ax = plt.subplots()
        sns.scatterplot(data=df, x="x", y="y", hue="group", ax=ax)
        plt.show()
```

![Style and context comparison](Seaborn_Chapter_17_Assets/style_context_comparison.png)

## 4. Figure Size, DPI, and Aspect Ratio

Matplotlib figure dimensions are specified in inches. Pixel dimensions depend on figure size and DPI:

$$
\text{Pixel width} = \text{Figure width in inches} \times \text{DPI}
$$

$$
\text{Pixel height} = \text{Figure height in inches} \times \text{DPI}
$$

For example, a figure that is 8 inches wide at 300 DPI has a nominal width of 2400 pixels.

```python
fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
sns.scatterplot(data=df, x="x", y="y", ax=ax)
fig.savefig("figure.png", dpi=300, bbox_inches="tight")
```

The display DPI and export DPI can differ. Use adequate export resolution for the intended destination rather than increasing DPI without considering file size.

## 5. Typography, Ticks, Spines, and Grids

Matplotlib exposes fine-grained control over axis appearance.

```python
from matplotlib.ticker import MultipleLocator, FuncFormatter

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df, x="x", y="y", hue="group", ax=ax, alpha=0.7)

ax.set_title("Relationship between X and Y", loc="left", pad=14, weight="bold")
ax.set_xlabel("Input feature (units)")
ax.set_ylabel("Measured response (units)")

ax.xaxis.set_major_locator(MultipleLocator(10))
ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:.0f}"))

ax.grid(True, linestyle="--", alpha=0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
plt.show()
```

![Axes typography, ticks, and spines](Seaborn_Chapter_17_Assets/axes_typography_ticks_spines.png)

Useful axis methods include:

| Method | Purpose |
|---|---|
| `set_title()` | Set an axes title |
| `set_xlabel()` / `set_ylabel()` | Set axis labels |
| `set_xlim()` / `set_ylim()` | Set visible axis limits |
| `set_xscale()` / `set_yscale()` | Choose linear, log, or other supported scales |
| `tick_params()` | Customize tick marks and labels |
| `grid()` | Configure grid lines |
| `spines[...]` | Customize axis borders |

### 5.1 Logarithmic Scales

A logarithmic scale is useful when values span several orders of magnitude and the data are strictly positive for the chosen axis.

```python
fig, ax = plt.subplots()
sns.scatterplot(data=df, x="x", y="score", ax=ax)
ax.set_yscale("log")
plt.show()
```

Do not use a log scale merely to make a plot look more compact. Explain the transformation and verify that zero or negative values are not silently excluded or rendered invalidly.

## 6. Color Palettes and Semantic Consistency

A palette should support interpretation, not decoration.

- Use qualitative palettes for nominal categories.
- Use sequential palettes for ordered magnitude.
- Use diverging palettes when values have a meaningful central reference such as zero.
- Use perceptually uniform palettes when color encodes a continuous variable.

```python
sns.color_palette("deep")
sns.color_palette("Set2")
sns.color_palette("viridis")
sns.color_palette("vlag")
```

### 6.1 Explicit Categorical Palette

```python
palette = {
    "Control": "#4C72B0",
    "Treatment A": "#DD8452",
    "Treatment B": "#55A868"
}

sns.scatterplot(
    data=df,
    x="x",
    y="y",
    hue="group",
    style="group",
    palette=palette
)
```

### 6.2 Continuous Hue and Normalization

For numeric hue, normalization controls how data values map to the color scale.

```python
sns.scatterplot(
    data=df,
    x="x",
    y="y",
    hue="score",
    palette="viridis",
    hue_norm=(20, 100)
)
```

Use fixed normalization when comparing multiple plots. Otherwise, identical colors may represent different numeric values in different panels.

![Palette semantics and normalization](Seaborn_Chapter_17_Assets/palette_semantics_normalization.png)

## 7. Legends and Colorbars

Legends explain categorical encodings. Colorbars explain continuous color scales.

```python
fig, ax = plt.subplots()
sns.scatterplot(
    data=df,
    x="x",
    y="y",
    hue="group",
    ax=ax,
    legend="full"
)

ax.legend(
    title="Study group",
    loc="upper left",
    frameon=True,
    ncol=1
)
plt.show()
```

When a plot uses continuous hue, inspect the generated colorbar or legend and make its scale explicit. Avoid duplicate legends when combining several plotting calls.

## 8. Annotations and Reference Lines

Annotations can identify thresholds, medians, peaks, outliers, or domain-specific events.

```python
fig, ax = plt.subplots(figsize=(8, 5))
sns.regplot(data=df, x="x", y="y", ax=ax)

median_x = df["x"].median()
median_y = df["y"].median()

ax.axvline(median_x, linestyle="--", color="purple", label="Median X")
ax.axhline(median_y, linestyle=":", color="green", label="Median Y")

ax.annotate(
    "Median intersection",
    xy=(median_x, median_y),
    xytext=(median_x + 12, median_y - 15),
    arrowprops={"arrowstyle": "->"}
)

ax.text(
    0.02, 0.97,
    f"n = {len(df)}",
    transform=ax.transAxes,
    va="top",
    weight="bold"
)

ax.legend()
plt.show()
```

![Annotations and reference lines](Seaborn_Chapter_17_Assets/annotations_reference_lines.png)

`ax.text()` with `transform=ax.transAxes` uses axes-relative coordinates. The lower-left corner is approximately `(0, 0)` and the upper-right is `(1, 1)`, independent of the data range.

## 9. Facet and Grid Customization

For figure-level grids, customize the grid object and then access individual Matplotlib axes when necessary.

```python
g = sns.relplot(
    data=df,
    x="x",
    y="y",
    col="group",
    hue="group",
    height=3.5
)

g.set_axis_labels("Feature X", "Response")
g.set_titles("Group: {col_name}")

for ax in g.axes.flat:
    ax.grid(alpha=0.25)
    ax.set_xlim(10, 90)
    ax.axhline(50, color="gray", linestyle="--", linewidth=1)

g.fig.subplots_adjust(top=0.82)
g.fig.suptitle("Consistent multi-panel formatting")
plt.show()
```

For grid objects, common attributes include `fig` and `axes`. Some grid classes expose specialized axes such as `ax_joint`, `ax_marg_x`, and `ax_marg_y`. Use the attributes appropriate to the specific class.

## 10. Heatmap and Colorbar Customization

```python
corr = df[["x", "y", "score", "month", "revenue"]].corr()

fig, ax = plt.subplots(figsize=(7, 5.5))
hm = sns.heatmap(
    corr,
    cmap="vlag",
    center=0,
    annot=True,
    fmt=".2f",
    linewidths=0.5,
    cbar_kws={"label": "Pearson correlation"},
    ax=ax
)

ax.set_title("Correlation matrix")
hm.collections[0].colorbar.ax.tick_params(labelsize=9)
plt.show()
```

![Heatmap colorbar customization](Seaborn_Chapter_17_Assets/heatmap_colorbar_customization.png)

A diverging palette centered at zero is appropriate for correlation coefficients because negative and positive values have different meanings around a meaningful midpoint.

## 11. Layout Management

Use Matplotlib layout tools to prevent overlapping titles, labels, legends, and panels.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

sns.histplot(data=df, x="x", ax=axes[0])
sns.scatterplot(data=df, x="x", y="y", hue="group", ax=axes[1])

fig.tight_layout()
plt.show()
```

Useful tools:

- `fig.tight_layout()` — automatically adjusts subplot parameters.
- `fig.subplots_adjust()` — manually controls margins and spacing.
- `constrained_layout=True` — asks Matplotlib to manage layout while creating the figure.
- `bbox_inches="tight"` — trims excess whitespace during export.

Do not blindly combine several layout systems. If a figure uses a complex grid or manually positioned axes, inspect the result after each layout adjustment.

## 12. Exporting Publication-Ready Figures

```python
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df, x="x", y="y", hue="group", ax=ax)
ax.set_title("Publication-ready figure")
fig.tight_layout()

fig.savefig("analysis_figure.png", dpi=300, bbox_inches="tight")
fig.savefig("analysis_figure.pdf", bbox_inches="tight")
fig.savefig("analysis_figure.svg", bbox_inches="tight")
```

| Format | Typical use | Characteristics |
|---|---|---|
| PNG | Web, slides, reports | Raster; broadly compatible |
| JPEG | Photographic imagery | Lossy; usually not ideal for plots |
| PDF | Papers and reports | Vector elements can remain scalable |
| SVG | Web and vector editing | Scalable vector graphics |
| TIFF | Some publishing workflows | Raster format with publication-oriented workflows |

A vector file may still contain rasterized elements if the figure includes raster images or rasterized artists. Check the final export rather than assuming every PDF or SVG is entirely vector.

## 13. Reusable Styling and Reproducibility

Centralize style decisions so that figures across a project remain consistent.

```python
PLOT_CONFIG = {
    "style": "whitegrid",
    "context": "notebook",
    "palette": "deep",
    "font_scale": 1.0
}

def configure_plots():
    sns.set_theme(
        style=PLOT_CONFIG["style"],
        context=PLOT_CONFIG["context"],
        palette=PLOT_CONFIG["palette"],
        font_scale=PLOT_CONFIG["font_scale"]
    )

configure_plots()
```

For project-wide Matplotlib defaults, use `matplotlib.rcParams` or an `mpl.rc_context()` block. Record important package versions and plotting parameters when figures must be regenerated reliably.

## 14. Common Problems and Solutions

| Problem | Cause | Recommended solution |
|---|---|---|
| Labels overlap | Figure too small or long labels | Increase figure size, rotate labels, or adjust layout |
| Legend covers data | Default legend placement is unsuitable | Move legend or place it outside the axes |
| Colors differ between panels | Automatic normalization differs | Set explicit palette and normalization |
| Export cuts off title | Tight bounding box or layout not applied | Apply layout and inspect saved output |
| Text too small in report | Context or export dimensions unsuitable | Choose context and font scale for destination |
| Too much whitespace | Figure size or subplot spacing excessive | Adjust figure size and margins |
| Log plot omits values | Zero or negative values | Inspect domain and document the transformation |
| Facet titles collide | Too many panels or long labels | Increase facet size or simplify titles |
| Plot looks different on another machine | Fonts, backend, or package versions differ | Pin environment and use available fonts |

## 15. Practical Exercises

1. Create an axes-level scatter plot and customize its title, labels, and limits.
2. Create a figure-level `relplot()` and customize its returned grid object.
3. Compare `whitegrid`, `darkgrid`, and `ticks`.
4. Compare `paper`, `notebook`, `talk`, and `poster` contexts.
5. Build a custom categorical palette using a dictionary.
6. Use continuous hue with fixed normalization across two plots.
7. Customize major tick locations with `MultipleLocator`.
8. Format tick labels using `FuncFormatter`.
9. Hide selected spines and change grid-line appearance.
10. Create a logarithmic y-axis and document its domain requirements.
11. Add median reference lines to a regression plot.
12. Add a data-coordinate annotation and an axes-coordinate annotation.
13. Customize a heatmap colorbar label and tick labels.
14. Format every axis in a FacetGrid using a loop.
15. Place a legend outside a plotting area.
16. Export one figure to PNG, PDF, and SVG.
17. Compare output dimensions at two DPI settings.
18. Create a reusable project plotting-theme function.
19. Reproduce a figure after restarting the Python session.
20. Create a two-panel figure with consistent scales, labels, and color semantics.

## 16. Mini-Project: Publication-Quality Visualization Report

**Goal:** Produce a coherent set of figures for a technical report or data science portfolio.

**Tasks:**

1. Select a dataset with numeric and categorical variables.
2. Define a consistent style, context, palette, and typography.
3. Create at least one axes-level plot and one figure-level grid.
4. Add analytical annotations and reference lines where justified.
5. Use fixed color normalization when comparing numeric color scales.
6. Create a heatmap with an interpretable colorbar.
7. Export every final figure as PNG and at least one vector format.
8. Verify dimensions, readability, labels, legends, and clipping.
9. Document the visual design decisions and any statistical limitations.

**Deliverables:** Reproducible script or notebook, source dataset or loading instructions, exported figures, and a short design rationale.

## 17. Summary

- Seaborn supplies statistical plotting interfaces; Matplotlib supplies detailed figure and axes control.
- Axes-level functions draw onto one `Axes`; figure-level functions manage complete figures or grids.
- Styles and contexts control different aspects of appearance.
- Palettes and normalization must preserve the meaning of categorical and continuous encodings.
- Matplotlib enables precise control over labels, ticks, spines, scales, legends, annotations, and reference lines.
- Grid objects expose figures and axes for multi-panel customization.
- Export settings, layout, fonts, and reproducibility are part of a professional visualization workflow.

## Further Reading

- [Seaborn: Controlling figure aesthetics](https://seaborn.pydata.org/tutorial/aesthetics.html)
- [Seaborn: Color palettes](https://seaborn.pydata.org/tutorial/color_palettes.html)
- [Seaborn: Function overview](https://seaborn.pydata.org/tutorial/function_overview.html)
- [Matplotlib: Axes API](https://matplotlib.org/stable/api/axes_api.html)
- [Matplotlib: Figure API](https://matplotlib.org/stable/api/figure_api.html)
- [Matplotlib: `savefig`](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html)

