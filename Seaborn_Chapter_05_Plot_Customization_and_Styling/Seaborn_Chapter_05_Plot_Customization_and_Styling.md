# Chapter 5: Fundamentals of Plot Customization and Styling


## Chapter promise
Learn to control the appearance and readability of Seaborn charts using themes, styles, palettes, figure dimensions, labels, legends, markers, line properties, and Matplotlib customization.

---

## Learning Objectives

By the end of this chapter, you will be able to:

1. Apply Seaborn themes and axes styles.
2. Distinguish between context, style, and color palette.
3. Select and configure qualitative, sequential, and diverging palettes.
4. Control figure dimensions, DPI, and layout.
5. Customize titles, axis labels, tick labels, limits, and tick locations.
6. Format legends and annotations.
7. Customize marker, line, transparency, and edge properties.
8. Use Matplotlib methods alongside Seaborn without losing control of the plot.
9. Build reusable styling conventions for EDA and ML reports.

---

## 1. Why Plot Customization Matters

A visualization is not useful merely because it displays data. It must communicate the relevant pattern accurately and efficiently. Poor contrast, crowded labels, misleading scales, inconsistent colors, or oversized legends can make a correct chart difficult to interpret.

Plot customization has three objectives:

- **Readability:** Make labels, data points, and relationships easy to understand.
- **Consistency:** Apply a coherent visual language across a notebook or report.
- **Accuracy:** Avoid styling choices that exaggerate or hide patterns.

Seaborn provides convenient high-level styling functions, while Matplotlib supplies detailed control over figure and axes objects.

### 1.1 Three layers of appearance

| Layer | Controls | Typical API |
|---|---|---|
| Theme and style | Background, grid, axes appearance | `sns.set_theme()`, `sns.set_style()` |
| Context | Relative sizes of text and plot elements | `sns.set_context()` |
| Plot-specific appearance | Colors, markers, lines, labels, legends | Plot parameters and Matplotlib methods |

Do not confuse these layers. A theme does not determine the meaning of a variable, and a palette does not determine the figure dimensions.

---

## 2. Seaborn Themes and Axes Styles

A theme provides a convenient starting point for the appearance of plots. The main function is `sns.set_theme()`.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme()

tips = sns.load_dataset("tips")
sns.scatterplot(data=tips, x="total_bill", y="tip", hue="time")

plt.show()
```

**Expected result:** A scatter plot is displayed using Seaborn's default theme, including its default palette and axes styling.

### 2.1 Available built-in styles

Seaborn provides five commonly used axes styles:

| Style | General appearance | Typical use |
|---|---|---|
| `darkgrid` | Grey background with grid | General statistical visualization |
| `whitegrid` | White background with grid | Comparing values and reading scales |
| `dark` | Grey background without grid | Emphasizing plotted data |
| `white` | White background without grid | Clean reports |
| `ticks` | White background with visible ticks | Minimal, publication-oriented plots |

Apply a style globally:

```python
sns.set_style("whitegrid")

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time"
)

plt.show()
```

### 2.2 Compare styles

![Comparison of Seaborn axes styles](Seaborn_Chapter_05_Assets/theme_style_comparison.png)

The data and mappings remain the same; the axes appearance changes. Choose a style that improves readability rather than selecting one only for decoration.

### 2.3 Temporarily apply an axes style

Use `sns.axes_style()` as a context manager when a style should apply only to a particular block.

```python
sns.set_theme()

with sns.axes_style("whitegrid"):
    fig, ax = plt.subplots()
    sns.scatterplot(data=tips, x="total_bill", y="tip", ax=ax)
    ax.set_title("Temporary whitegrid style")
    plt.show()
```

The style settings inside the context are temporary. After the block, the previous axes style is restored.

### 2.4 Inspect and modify style parameters

```python
style = sns.axes_style()

print(style["axes.facecolor"])
print(style["axes.grid"])
```

**Expected output:** The exact values depend on the active theme and Seaborn version. The first line prints the axes background color; the second prints whether the grid is enabled.

You can override selected style parameters:

```python
custom_style = {
    "axes.facecolor": "#FAFAFA",
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "grid.color": "#D9D9D9",
    "grid.linestyle": ":",
    "grid.linewidth": 0.8
}

sns.set_style("white", rc=custom_style)
```

`rc` is a dictionary of Matplotlib runtime configuration settings. It lets you override selected defaults.

---

## 3. Context: Scaling Plot Elements

Context controls the relative scale of visual elements such as labels, titles, and lines. It is particularly useful when a figure is prepared for a notebook, presentation, or printed document.

The four built-in contexts are:

| Context | Intended environment |
|---|---|
| `paper` | Small figures and printed material |
| `notebook` | Standard notebook visualizations |
| `talk` | Presentation slides |
| `poster` | Large-format display |

```python
sns.set_theme(context="talk", style="whitegrid")

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time"
)

plt.show()
```

**Expected result:** Text and plot elements appear larger than in the default notebook context.

### 3.1 Change context independently

```python
sns.set_context("paper")
```

You can also tune the scaling:

```python
sns.set_context(
    "notebook",
    font_scale=1.1,
    rc={"lines.linewidth": 1.8}
)
```

- `font_scale` scales text relative to the selected context.
- `rc` overrides selected Matplotlib settings.
- `lines.linewidth` sets the default line width for Matplotlib lines.

### 3.2 Context is not figure size

`set_context()` changes the relative scale of plot elements. It does not set the physical width and height of the figure. Use `figsize`, or figure-level parameters such as `height` and `aspect`, for dimensions.

---

## 4. Color Palettes

Color is an encoding channel. In a statistical chart, colors can represent categories, numerical magnitudes, or deviations around a meaningful center.

Use a palette that matches the type of variable.

### 4.1 Qualitative palettes

Qualitative palettes distinguish categories without implying an ordered magnitude.

Examples:

```python
sns.color_palette("deep")
sns.color_palette("muted")
sns.color_palette("bright")
sns.color_palette("pastel")
sns.color_palette("dark")
sns.color_palette("colorblind")
```

Use qualitative palettes for variables such as department, region, product category, or customer segment.

### 4.2 Sequential palettes

Sequential palettes represent values that progress from low to high.

Examples:

```python
sns.color_palette("Blues", as_cmap=True)
sns.color_palette("viridis", as_cmap=True)
sns.color_palette("magma", as_cmap=True)
```

Use sequential palettes for numerical quantities such as count, revenue, density, or probability.

### 4.3 Diverging palettes

Diverging palettes emphasize values on both sides of a meaningful midpoint.

Examples:

```python
sns.color_palette("coolwarm", as_cmap=True)
sns.color_palette("vlag", as_cmap=True)
sns.color_palette("RdBu_r", as_cmap=True)
```

Use diverging palettes for quantities such as positive/negative residuals, deviations from a baseline, or correlations around zero.

### 4.4 Palette comparison

![Seaborn qualitative palette comparison](Seaborn_Chapter_05_Assets/palette_comparison.png)

The comparison illustrates how the same three categories can be represented with different qualitative palettes.

### 4.5 Set a palette globally

```python
sns.set_palette("colorblind")

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="day"
)

plt.show()
```

The palette becomes the default color cycle for subsequent Seaborn plots.

### 4.6 Set a palette for one plot

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="day",
    palette="Set2"
)
```

A plot-specific palette is preferable when only one chart needs a different color mapping.

### 4.7 Define exact category colors

```python
department_colors = {
    "Engineering": "#1B9E77",
    "Analytics": "#D95F02",
    "Design": "#7570B3"
}

sns.scatterplot(
    data=employee_df,
    x="experience",
    y="performance",
    hue="department",
    palette=department_colors
)
```

A dictionary makes category-to-color assignments explicit. The keys must match the category values in the data.

### 4.8 Create a custom palette

```python
custom_palette = sns.color_palette(
    ["#264653", "#2A9D8F", "#E9C46A"]
)

sns.set_palette(custom_palette)
```

A custom palette is useful when a report or organization requires consistent brand colors. Ensure the colors remain distinguishable and sufficiently contrasted.

---

## 5. Figure Size and Resolution

Figure size determines the physical dimensions of a Matplotlib figure in inches.

```python
fig, ax = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    ax=ax
)

ax.set_title("Total Bill vs Tip")
plt.show()
```

`figsize=(8, 5)` means the figure is 8 inches wide and 5 inches tall.

### 5.1 Figure size for figure-level functions

```python
g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    col="time",
    kind="scatter",
    height=4,
    aspect=1.2
)

plt.show()
```

- `height=4`: each facet is approximately 4 inches high.
- `aspect=1.2`: each facet's width-to-height ratio is 1.2.

### 5.2 DPI and saving figures

DPI means dots per inch. It controls raster output resolution.

```python
fig, ax = plt.subplots(figsize=(8, 5), dpi=120)

sns.scatterplot(data=tips, x="total_bill", y="tip", ax=ax)

fig.savefig(
    "scatterplot.png",
    dpi=300,
    bbox_inches="tight"
)
```

| Parameter | Meaning |
|---|---|
| `figsize` | Figure dimensions in inches |
| `dpi` | Raster resolution in dots per inch |
| `bbox_inches="tight"` | Trims excess whitespace around the figure |
| `format` | Optional output format such as `png`, `pdf`, or `svg` |

For reports, PNG is convenient for raster images. PDF and SVG are useful when vector output is required.

---

## 6. Titles, Axis Labels, and Tick Labels

A chart should identify what is being measured and the units in which it is measured.

### 6.1 Set a title and axis labels

```python
fig, ax = plt.subplots(figsize=(7, 5))

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    ax=ax
)

ax.set_title("Relationship Between Bill and Tip", fontsize=14, pad=12)
ax.set_xlabel("Total bill (USD)", fontsize=11)
ax.set_ylabel("Tip (USD)", fontsize=11)

plt.tight_layout()
plt.show()
```

### 6.2 Set title alignment and weight

```python
ax.set_title(
    "Relationship Between Bill and Tip",
    loc="left",
    fontsize=15,
    fontweight="bold",
    pad=12
)
```

- `loc`: title alignment (`left`, `center`, or `right`).
- `fontsize`: title text size.
- `fontweight`: text weight.
- `pad`: spacing between title and axes.

### 6.3 Customize tick labels

```python
ax.tick_params(
    axis="both",
    which="major",
    labelsize=10,
    rotation=0,
    length=5,
    width=1
)
```

Use tick formatting to improve readability, but avoid rotating labels unnecessarily or making them too small.

### 6.4 Set explicit tick locations

```python
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_yticks([0, 2, 4, 6, 8, 10, 12])
```

Use explicit ticks when a fixed scale makes comparisons easier. Do not add so many ticks that the axis becomes crowded.

---

## 7. Axis Limits and Scales

Axis limits determine the visible data range.

```python
ax.set_xlim(0, 60)
ax.set_ylim(0, 12)
```

For logarithmic scales:

```python
ax.set_xscale("log")
ax.set_yscale("log")
```

A logarithmic scale is useful when values span several orders of magnitude and multiplicative differences matter. It is not appropriate for zero or negative values on a standard logarithmic axis.

### 7.1 Important interpretation warning

Changing axis limits can emphasize a region, but it can also exaggerate visual differences. Always choose limits that preserve the intended interpretation and disclose any truncation when it matters.

---

## 8. Grid, Spines, and Plot Borders

A grid can help readers estimate values. Too much grid contrast can compete with the data.

```python
ax.grid(
    visible=True,
    axis="y",
    linestyle="--",
    linewidth=0.7,
    alpha=0.35
)
```

Disable the grid:

```python
ax.grid(False)
```

### 8.1 Remove unnecessary spines

```python
sns.despine()
```

Or target a specific axes:

```python
sns.despine(ax=ax, top=True, right=True)
```

Spines are the boundary lines around the plotting region. Removing the top and right spines can create a cleaner visual style.

---

## 9. Markers, Lines, Transparency, and Point Size

For relational plots, markers and lines can encode groups or improve visibility.

### 9.1 Scatter plot properties

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    style="sex",
    size="size",
    sizes=(30, 150),
    alpha=0.75,
    edgecolor="black",
    linewidth=0.4
)
```

| Parameter | Meaning |
|---|---|
| `hue` | Maps a variable to color |
| `style` | Maps a variable to marker style |
| `size` | Maps a variable to marker size |
| `sizes` | Sets the minimum and maximum marker sizes |
| `alpha` | Controls transparency, from 0 to 1 |
| `edgecolor` | Sets marker border color |
| `linewidth` | Sets marker border width |

### 9.2 Line plot properties

```python
sns.lineplot(
    data=some_time_series_df,
    x="date",
    y="sales",
    hue="region",
    style="region",
    markers=True,
    dashes=False,
    linewidth=2
)
```

This example assumes `some_time_series_df` contains `date`, `sales`, and `region` columns.

- `markers=True` enables markers.
- `dashes=False` disables dashed line patterns.
- `linewidth=2` increases line thickness.

---

## 10. Legends

Legends explain visual mappings such as color, marker shape, or size.

### 10.1 Customize an axes-level legend

```python
fig, ax = plt.subplots()

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    ax=ax
)

ax.legend(
    title="Meal time",
    loc="upper left",
    frameon=True,
    fontsize=9,
    title_fontsize=10
)

plt.show()
```

Common `legend()` parameters:

| Parameter | Purpose |
|---|---|
| `title` | Legend heading |
| `loc` | Legend position |
| `frameon` | Show or hide legend frame |
| `fontsize` | Legend text size |
| `title_fontsize` | Legend title size |

### 10.2 Remove a legend

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    legend=False
)
```

Remove a legend when the encoding is already explained clearly elsewhere or when the legend duplicates information.

### 10.3 Figure-level legends

Figure-level functions manage legends at the grid level. For example:

```python
g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    col="sex",
    kind="scatter"
)

g.add_legend(title="Meal time")
plt.show()
```

Avoid adding duplicate legends unless there is a clear reason.

---

## 11. Annotations

Annotations add explanatory text or arrows to a chart. Use them to identify a meaningful observation, threshold, or event.

```python
fig, ax = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    ax=ax
)

ax.annotate(
    "Example observation",
    xy=(45, 8),
    xytext=(30, 10),
    arrowprops={"arrowstyle": "->", "color": "black"}
)

plt.show()
```

- `xy`: point being annotated, in data coordinates.
- `xytext`: location of the annotation text.
- `arrowprops`: controls the arrow appearance.

Do not annotate every point. Excessive annotations make a chart difficult to read.

---

## 12. Complete Customization Example

This example combines themes, palette selection, labels, limits, grid styling, legend formatting, and annotations.

```python
import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="colorblind"
)

fig, ax = plt.subplots(figsize=(9, 5.5))

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    style="sex",
    s=75,
    alpha=0.8,
    edgecolor="white",
    linewidth=0.5,
    ax=ax
)

ax.set_title(
    "Relationship Between Total Bill and Tip",
    fontsize=15,
    fontweight="bold",
    pad=14
)
ax.set_xlabel("Total bill (USD)", fontsize=11)
ax.set_ylabel("Tip (USD)", fontsize=11)
ax.set_xlim(0, 60)
ax.set_ylim(0, 12)
ax.grid(axis="y", linestyle=":", alpha=0.4)
ax.legend(title="Meal time / Sex", frameon=True, loc="upper left")

sns.despine(ax=ax)
fig.tight_layout()
plt.show()
```

**Expected result:** A clean scatter plot with:
- Color representing meal time.
- Marker style representing sex.
- Moderately sized, semi-transparent points.
- Descriptive title and axis labels.
- A readable legend and subtle horizontal grid.

The exact point positions and category counts are determined by the loaded `tips` dataset.

---

## 13. Visual Demonstrations

### 13.1 Fully customized scatter plot

![Customized scatter plot with palette, marker, legend, grid, and annotation](Seaborn_Chapter_05_Assets/customized_scatterplot.png)

**Visual encoding:**
- Horizontal axis: years of experience.
- Vertical axis: performance score.
- Color and marker shape: department.
- Marker size: experience.
- Dashed line: fitted linear trend.
- Annotation: explanatory callout.

This chart illustrates how several styling decisions can be combined while preserving the underlying data mapping.

### 13.2 Reusable styling configuration

For consistent plots across a notebook, define a single theme configuration near the beginning.

```python
import seaborn as sns

sns.set_theme(
    context="notebook",
    style="whitegrid",
    palette="colorblind",
    font="DejaVu Sans",
    font_scale=1.0,
    rc={
        "figure.figsize": (8, 5),
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.titlesize": 14,
        "grid.alpha": 0.3,
        "lines.linewidth": 1.8
    }
)
```

Apply the configuration once, then use consistent plot-specific labels and limits.

---

## 14. Saving Publication-Quality Figures

Use `savefig()` on the figure object.

```python
fig.savefig(
    "performance_analysis.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)
```

For vector formats:

```python
fig.savefig("performance_analysis.pdf", bbox_inches="tight")
fig.savefig("performance_analysis.svg", bbox_inches="tight")
```

### Recommended output choices

| Format | Best use |
|---|---|
| PNG | General documents, notebooks, web |
| PDF | Reports and print workflows |
| SVG | Scalable vector graphics and editable design workflows |

A high DPI does not make a poor chart informative. First ensure correct encodings, readable labels, and suitable dimensions.

---

## 15. Common Mistakes and Troubleshooting

### Mistake 1: Using too many colors

Too many similar colors make categories difficult to distinguish.

**Fix:** Use a suitable qualitative palette and avoid encoding too many categories with color alone.

### Mistake 2: Using a sequential palette for unrelated categories

A sequential palette can imply that categories have an order or magnitude.

**Fix:** Use a qualitative palette for nominal categories.

### Mistake 3: Using a diverging palette without a meaningful center

Diverging palettes imply two directions around a midpoint.

**Fix:** Use them when a meaningful center exists, such as zero deviation.

### Mistake 4: Making text too small

A plot may look acceptable in a notebook but become unreadable in a report.

**Fix:** Select the context and figure size for the final display medium, then inspect the saved output.

### Mistake 5: Rotating every tick label

Rotation is not a substitute for sensible category ordering or figure sizing.

**Fix:** First increase width, shorten labels, or reorder categories. Rotate only when necessary.

### Mistake 6: Setting inconsistent axis limits across comparable plots

Different scales can make similar groups look different or hide meaningful differences.

**Fix:** Use common limits when the purpose is direct comparison.

### Mistake 7: Confusing `set_palette()` and `palette=`

- `sns.set_palette()` changes the default color cycle.
- `palette=` specifies colors for a particular plotting call.

Use the narrowest scope that fits your goal.

### Mistake 8: Forgetting that Seaborn uses Matplotlib

Seaborn does not replace Matplotlib. Use Matplotlib methods for fine-grained control over axes, ticks, annotations, figure titles, and saving.

---

## 16. Rules and Edge Cases

1. `sns.set_theme()` configures the overall plotting theme and related Matplotlib defaults.
2. `sns.set_style()` changes axes styling, such as background and grid appearance.
3. `sns.set_context()` changes the relative scale of plot elements.
4. `sns.set_palette()` changes the default color cycle used by subsequent plots.
5. `sns.axes_style()` can be used as a context manager for temporary axes styling.
6. `sns.color_palette()` returns palette colors and can also create a colormap with `as_cmap=True`.
7. Qualitative palettes are generally appropriate for nominal categories; sequential palettes are appropriate for ordered numerical values.
8. A dictionary palette must use category values that match the data.
9. `figsize` is measured in inches, whereas DPI controls raster resolution.
10. Figure-level functions may expose `height` and `aspect` rather than `figsize`.
11. Axis limits can change the visual impression of a chart; document meaningful truncation.
12. A palette should remain interpretable for readers with color-vision deficiencies. Consider redundant encodings such as marker style.
13. Styling should not conceal uncertainty, outliers, missing observations, or the actual distribution.
14. Global theme changes can affect later plots in the same Python session. Set a deliberate theme at the start of a notebook.
15. Some Matplotlib and Seaborn defaults vary by version. Consult the installed version's documentation when a parameter behaves differently.

---

## 17. Best Practices for EDA and ML Engineering

- Establish a consistent theme at the beginning of an analysis notebook.
- Use colorblind-friendly palettes for categorical comparisons.
- Use sequential palettes for magnitude and diverging palettes for deviations around a meaningful center.
- Keep units in axis labels, such as `Revenue (USD)` or `Temperature (°C)`.
- Use common scales when comparing distributions or relationships across groups.
- Prefer direct labels or concise legends over unexplained colors.
- Avoid excessive gridlines, annotations, and decorative effects.
- Save important figures at a resolution appropriate to their destination.
- Use the same category-to-color mapping across related charts.
- Do not let styling imply causation or statistical significance.
- Separate reusable style configuration from data preparation and plotting logic.

---

## 18. Summary

- Themes, styles, and contexts control different aspects of plot appearance.
- `set_theme()` provides a convenient global configuration.
- `set_style()` controls axes appearance; `set_context()` controls relative element scale.
- Qualitative palettes distinguish categories, sequential palettes encode magnitude, and diverging palettes emphasize deviations around a center.
- `figsize` controls physical dimensions; DPI controls raster resolution.
- Matplotlib methods provide detailed control over titles, labels, ticks, limits, grids, legends, and annotations.
- Consistent styling improves readability and comparability, but must never distort the data.

---

## 19. Review Questions

1. What is the difference between a theme, an axes style, and a context?
2. What are the five common Seaborn axes styles?
3. When should you use `paper`, `notebook`, `talk`, or `poster` context?
4. What is the difference between qualitative, sequential, and diverging palettes?
5. Why is a sequential palette usually unsuitable for unrelated nominal categories?
6. What is the difference between `sns.set_palette()` and the `palette=` argument?
7. What does `figsize=(8, 5)` represent?
8. What does DPI control?
9. How can you change only the y-axis grid?
10. How do you customize a legend title and position?
11. What is the purpose of `sns.despine()`?
12. Why should comparable facets often use consistent axis limits?

---

## 20. Practical Exercises

### Beginner

1. Create a scatter plot from the `tips` dataset using the `darkgrid` style.
2. Recreate it using `whitegrid`, `white`, and `ticks`.
3. Apply `paper`, `notebook`, `talk`, and `poster` contexts and compare the text scale.
4. Change the title, x-axis label, and y-axis label.
5. Set explicit x- and y-axis limits.

### Intermediate

6. Create the same categorical scatter plot using `deep`, `muted`, `pastel`, and `colorblind` palettes.
7. Create a custom dictionary palette for the `day` categories.
8. Customize marker size, transparency, edge color, and marker style.
9. Add a horizontal-only grid and remove the top and right spines.
10. Save a chart as PNG at 150 DPI and 300 DPI, then compare the output files.
11. Create a figure-level faceted plot with consistent axis limits and descriptive facet titles.

### Advanced

12. Define a reusable theme configuration for an entire EDA notebook.
13. Create a colorblind-friendly chart using both color and marker style to distinguish categories.
14. Build a plot with a meaningful annotation and explain why the annotated point is relevant.
15. Design a consistent visual system for at least four charts in one report.
16. Compare two charts with different axis limits and explain how the limits change the visual interpretation.

---

## 21. Mini-Project: Build a Consistent EDA Visual Style

Use a dataset containing the following fields, or adapt the exercise to the `tips` dataset:

| Column | Description | Type |
|---|---|---|
| `experience` | Years of experience | Numerical |
| `performance` | Performance score | Numerical |
| `department` | Department name | Categorical |
| `level` | Experience level | Categorical |

### Requirements

1. Define one global Seaborn theme.
2. Choose a palette suitable for categorical department values.
3. Create a scatter plot of experience against performance.
4. Create a box plot of performance by department.
5. Create a distribution plot of performance.
6. Create a count plot of experience level.
7. Apply consistent title, label, and legend conventions.
8. Save each plot in PNG format at 300 DPI.
9. Explain the palette choice and any axis-limit decisions.
10. Write 5–8 observations without making unsupported causal claims.

### Deliverables

- Python notebook or source file.
- Four saved chart images.
- A short style guide documenting theme, palette, font scale, and figure dimensions.
- A brief interpretation of the plots.

---

## 22. Further Reading

- [Seaborn — Controlling figure aesthetics](https://seaborn.pydata.org/tutorial/aesthetics.html)
- [Seaborn — Choosing color palettes](https://seaborn.pydata.org/tutorial/color_palettes.html)
- [Seaborn — `set_theme()`](https://seaborn.pydata.org/generated/seaborn.set_theme.html)
- [Seaborn — `set_context()`](https://seaborn.pydata.org/generated/seaborn.set_context.html)
- [Seaborn — `color_palette()`](https://seaborn.pydata.org/generated/seaborn.color_palette.html)
- [Matplotlib — Customizing Matplotlib](https://matplotlib.org/stable/users/explain/customizing.html)

---
