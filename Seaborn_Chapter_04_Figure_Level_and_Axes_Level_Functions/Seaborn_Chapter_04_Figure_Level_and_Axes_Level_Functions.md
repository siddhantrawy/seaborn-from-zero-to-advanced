# Chapter 4: Understanding Figure-Level and Axes-Level Functions

---

## Chapter promise

By the end of this chapter, you will be able to distinguish figure-level and axes-level functions, select the right API for a plotting task, compose multiple plots reliably, and control Seaborn plots through Matplotlib.

---

## Learning Objectives

After completing this chapter, you will be able to:

1. Explain the relationship between a Matplotlib `Figure`, an `Axes`, and a Seaborn plot.
2. Distinguish figure-level functions from axes-level functions.
3. Identify the figure-level and axes-level counterparts in Seaborn's API.
4. Use `ax=` to place plots inside Matplotlib subplots.
5. Use `FacetGrid` and `relplot()` to create small-multiple visualizations.
6. Understand why figure-level functions do not generally accept an `ax` parameter.
7. Customize titles, labels, legends, limits, and layout without fighting the plotting API.
8. Choose an appropriate plotting level for EDA, reporting, and machine-learning analysis.

---

## 1. Why Seaborn Has Two Plotting Levels

Seaborn is built on top of Matplotlib. Matplotlib provides the underlying figure and axes objects, while Seaborn provides higher-level statistical plotting functions.

Seaborn exposes two broad categories of plotting functions:

- **Axes-level functions:** Draw a plot onto one Matplotlib `Axes` object.
- **Figure-level functions:** Manage a complete figure and may create multiple coordinated axes, such as facets.

The distinction is architectural, not merely a difference in visual appearance. Understanding it helps you decide how a plot should fit into a larger visualization.

### 1.1 The Matplotlib Figure–Axes hierarchy

A Matplotlib figure is the complete drawing canvas. An axes object is an individual plotting area inside that canvas. A single figure can contain one or many axes.

```text
Figure
│
├── Axes 1
│   ├── x-axis
│   ├── y-axis
│   ├── data artists
│   └── title / labels
│
├── Axes 2
│   ├── x-axis
│   ├── y-axis
│   └── data artists
│
└── Figure-level elements
    ├── suptitle
    └── shared legend / layout
```

**Key idea:** An axes-level Seaborn function operates on one `Axes`. A figure-level function manages the overall figure and its axes.

### 1.2 Create a basic Matplotlib figure

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4))

ax.set_title("One Axes inside a Figure")
ax.set_xlabel("X variable")
ax.set_ylabel("Y variable")

plt.show()
```

**What the variables represent:**

| Object | Meaning |
|---|---|
| `fig` | The complete Matplotlib figure |
| `ax` | One axes object inside the figure |
| `figsize=(6, 4)` | Figure width and height in inches |
| `ax.set_title()` | Sets the title of this axes |
| `plt.show()` | Displays the figure |

This distinction is essential because Seaborn axes-level functions can receive `ax`, whereas figure-level functions create and manage their own figure structure.

---

## 2. Axes-Level Functions

An axes-level function draws a visualization on a single Matplotlib axes. If you do not provide an axes object, Seaborn uses the current Matplotlib axes.

Common axes-level functions include:

| Plot family | Axes-level function |
|---|---|
| Relational | `scatterplot()`, `lineplot()` |
| Distribution | `histplot()`, `kdeplot()`, `ecdfplot()`, `rugplot()` |
| Categorical | `stripplot()`, `swarmplot()`, `boxplot()`, `violinplot()`, `barplot()`, `countplot()`, `pointplot()` |
| Regression | `regplot()`, `residplot()` |
| Matrix | `heatmap()`, `clustermap()` is figure-oriented |
| Other | `stripplot()`, `despine()` |

> `clustermap()` is a special case: it is a figure-level plotting function and returns a `ClusterGrid`, not a regular `Axes`.

### 2.1 Basic axes-level example

```python
import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

fig, ax = plt.subplots(figsize=(7, 5))

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    ax=ax
)

ax.set_title("Total Bill vs Tip")
ax.set_xlabel("Total bill ($)")
ax.set_ylabel("Tip ($)")

plt.tight_layout()
plt.show()
```

**Expected result:** A single scatter plot appears on the axes created by `plt.subplots()`. Points are colored by `time`, and the axes labels and title are set through Matplotlib.

**Important parameter:**

- `ax=ax` tells Seaborn exactly where to draw the plot.
- `data=tips` supplies the DataFrame.
- `x` and `y` identify the columns mapped to the horizontal and vertical axes.
- `hue="time"` maps categories to colors.

### 2.2 Why `ax=` matters

The `ax` parameter is the main integration point between an axes-level Seaborn function and a Matplotlib layout.

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    ax=axes[0]
)

sns.histplot(
    data=tips,
    x="total_bill",
    kde=True,
    ax=axes[1]
)

axes[0].set_title("Bill vs Tip")
axes[1].set_title("Bill Distribution")

plt.tight_layout()
plt.show()
```

**Expected result:** Two plots appear side by side in one figure:
- Left: scatter plot of total bill against tip.
- Right: histogram of total bill with a KDE curve.

The two Seaborn functions draw into separate axes created by Matplotlib. This is a common pattern for custom EDA dashboards and multi-panel reports.

---

## 3. Figure-Level Functions

A figure-level function manages the figure rather than drawing into an axes supplied by the user. Many figure-level functions can create multiple subplots automatically using variables such as `col`, `row`, or `col_wrap`.

Common figure-level functions include:

| Plot family | Figure-level function | Typical axes-level counterpart |
|---|---|---|
| Relational | `relplot()` | `scatterplot()`, `lineplot()` |
| Distribution | `displot()` | `histplot()`, `kdeplot()`, `ecdfplot()` |
| Categorical | `catplot()` | `stripplot()`, `boxplot()`, `violinplot()`, `barplot()` |

The figure-level functions provide a consistent interface for faceting. They can generate a grid of plots based on categorical variables.

### 3.1 Example: `relplot()`

```python
import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    col="sex",
    kind="scatter",
    height=4,
    aspect=1
)

g.set_axis_labels("Total bill ($)", "Tip ($)")
g.set_titles("Sex: {col_name}")
g.figure.suptitle("Bill and Tip by Sex", y=1.05)

plt.show()
```

**Expected result:** Seaborn creates one panel for each value of `sex`. Each panel contains a scatter plot, with points colored by `time`.

Notice that the return value is stored in `g`. It is a `FacetGrid`, not a Matplotlib `Axes`.

### 3.2 The role of `col`, `row`, and `col_wrap`

| Parameter | Purpose |
|---|---|
| `col` | Creates separate panels for each category of a variable across columns |
| `row` | Creates separate panels for each category across rows |
| `col_wrap` | Wraps column facets into multiple rows |
| `height` | Sets the height of each facet in inches |
| `aspect` | Controls facet width relative to its height |

Example:

```python
g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    col="day",
    col_wrap=2,
    kind="scatter",
    height=3.5,
    aspect=1.2
)

g.set_axis_labels("Total bill ($)", "Tip ($)")
g.set_titles("Day: {col_name}")

plt.show()
```

**Expected result:** A set of scatter plots is arranged in a wrapped grid, with one panel for each day.

---

## 4. Figure-Level vs Axes-Level: Complete Comparison

| Feature | Axes-level | Figure-level |
|---|---|---|
| Controls | One axes | Complete figure / grid |
| Typical return value | `Axes` | Grid object such as `FacetGrid` |
| Accepts `ax=` | Usually yes | No |
| Creates facets directly | No | Yes |
| Works naturally with `plt.subplots()` | Yes | Not as the plotting destination |
| Supports custom multi-panel layouts | Yes, through Matplotlib | Yes, through faceting |
| Best suited for | Custom layouts and individual plots | Consistent small-multiple plots |
| Examples | `scatterplot()`, `histplot()`, `boxplot()` | `relplot()`, `displot()`, `catplot()` |

### 4.1 The most important rule

Do not pass `ax=` to a figure-level function such as `relplot()`, `displot()`, or `catplot()`.

Incorrect:

```python
fig, ax = plt.subplots()

# Incorrect: relplot() manages its own figure.
sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    ax=ax
)
```

Correct — use the axes-level function when you need a specific axes:

```python
fig, ax = plt.subplots()

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    ax=ax
)

plt.show()
```

Correct — use the figure-level function when you want Seaborn to manage the figure:

```python
g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    col="time",
    kind="scatter"
)

plt.show()
```

---

## 5. Understanding Return Objects

Knowing what a function returns is important because it determines how you customize the plot after creation.

### 5.1 Axes-level return object

```python
fig, ax = plt.subplots()

returned_ax = sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    ax=ax
)

print(type(returned_ax))
```

**Expected output** (class path may vary by Matplotlib/Seaborn version):

```text
<class 'matplotlib.axes._axes.Axes'>
```

The returned object is an `Axes`. You can use standard Matplotlib methods:

```python
returned_ax.set_title("Scatter Plot")
returned_ax.set_xlim(0, 60)
returned_ax.set_ylim(0, 12)
returned_ax.grid(True, alpha=0.25)

plt.show()
```

### 5.2 Figure-level return object

```python
g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    col="time",
    kind="scatter"
)

print(type(g))
```

**Expected output** (class path may vary by version):

```text
<class 'seaborn.axisgrid.FacetGrid'>
```

A `FacetGrid` manages multiple axes. Access its figure and axes through:

```python
print(type(g.figure))
print(g.axes.shape)
```

The exact shape depends on the number and arrangement of facets in the dataset.

Common `FacetGrid` attributes and methods:

| Attribute / method | Purpose |
|---|---|
| `g.figure` | Underlying Matplotlib figure |
| `g.axes` | Array of axes in the grid |
| `g.axes.flat` | Iterator over the axes |
| `g.set_axis_labels()` | Sets labels across facets |
| `g.set_titles()` | Sets facet titles |
| `g.add_legend()` | Adds a grid-level legend |
| `g.savefig()` | Saves the complete grid |

---

## 6. Combining Axes-Level Functions in a Custom Layout

For a report or EDA page, you often need plots with different sizes, shared labels, or custom positioning. Matplotlib should control the layout, while Seaborn axes-level functions draw each plot.

```python
import matplotlib.pyplot as plt
import seaborn as sns

tips = sns.load_dataset("tips")

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9)
)

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    ax=axes[0, 0]
)
axes[0, 0].set_title("Bill vs Tip")

sns.histplot(
    data=tips,
    x="total_bill",
    kde=True,
    ax=axes[0, 1]
)
axes[0, 1].set_title("Total Bill Distribution")

sns.boxplot(
    data=tips,
    x="day",
    y="total_bill",
    ax=axes[1, 0]
)
axes[1, 0].set_title("Bill by Day")

sns.countplot(
    data=tips,
    x="day",
    ax=axes[1, 1]
)
axes[1, 1].set_title("Observations by Day")

fig.suptitle("Restaurant Tips: Exploratory Data Analysis", fontsize=15)
fig.tight_layout()
plt.show()
```

**Expected result:** One figure with four panels:
1. Relationship between total bill and tip.
2. Distribution of total bills.
3. Total bill spread across days.
4. Number of observations for each day.

**Why this pattern is useful:** It gives you precise control over the figure layout while retaining Seaborn's statistical plotting features.

---

## 7. FacetGrid: The Figure-Level Foundation

`FacetGrid` is a figure-level class that creates a grid of axes based on categorical subsets of a dataset. It is useful when you need to apply an axes-level plotting function repeatedly across subsets.

### 7.1 Basic FacetGrid workflow

```python
import seaborn as sns

tips = sns.load_dataset("tips")

g = sns.FacetGrid(
    data=tips,
    col="time",
    row="smoker",
    height=3.5,
    aspect=1.1
)

g.map_dataframe(
    sns.scatterplot,
    x="total_bill",
    y="tip"
)

g.set_axis_labels("Total bill ($)", "Tip ($)")
g.set_titles("Time: {col_name} | Smoker: {row_name}")

plt.show()
```

**Expected result:** A grid is created for combinations of `time` and `smoker`. The scatter plot is drawn separately in each panel.

### 7.2 `map()` vs `map_dataframe()`

| Method | How data is passed | Typical use |
|---|---|---|
| `map()` | Passes selected columns as positional arguments | Functions designed to accept arrays |
| `map_dataframe()` | Passes the subset as a `data=` DataFrame argument | Seaborn functions that accept `data`, `x`, and `y` |

For most Seaborn plotting functions, `map_dataframe()` is a convenient choice because it follows the familiar `data=`, `x=`, and `y=` interface.

### 7.3 When to use FacetGrid directly

Use `FacetGrid` when:
- You need a custom axes-level function mapped across subsets.
- You want to build a faceted plot not directly covered by `relplot()`, `displot()`, or `catplot()`.
- You need explicit control over the mapping process.

Prefer the figure-level convenience functions when they already provide the plot you need. They are generally shorter and easier to maintain.

---

## 8. Visual Demonstrations

The following images are generated from a deterministic local dataset using Seaborn. They demonstrate the structural differences between the two plotting levels.

### 8.1 Figure-level `relplot()`

![Figure-level relplot showing facets by outcome](Seaborn_Chapter_04_Assets/figure_level_relplot.png)

**How to read it:**
- Each panel represents one outcome category.
- The x-axis represents study hours.
- The y-axis represents exam score.
- Color represents department.
- Faceting allows the relationship to be compared across outcomes.

### 8.2 Axes-level functions in Matplotlib subplots

![Axes-level scatterplot and boxplot in one Matplotlib figure](Seaborn_Chapter_04_Assets/axes_level_subplots.png)

**How to read it:**
- The left panel is an axes-level scatter plot.
- The right panel is an axes-level box plot.
- Both are placed in a figure whose layout is controlled by Matplotlib.

### 8.3 FacetGrid with `map_dataframe()`

![FacetGrid created with map_dataframe](Seaborn_Chapter_04_Assets/facetgrid_map_dataframe.png)

**How to read it:**
- Each panel corresponds to a department.
- Color distinguishes Pass and Fail.
- The same axes-level scatter function is applied to each subset.

---

## 9. Customizing Figure-Level and Axes-Level Plots

The customization interface differs because the returned objects differ.

### 9.1 Customize an axes-level plot

```python
fig, ax = plt.subplots(figsize=(7, 5))

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    ax=ax
)

ax.set(
    title="Total Bill vs Tip",
    xlabel="Total bill ($)",
    ylabel="Tip ($)",
    xlim=(0, 60),
    ylim=(0, 12)
)

ax.legend(title="Meal time")
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()
```

### 9.2 Customize a figure-level plot

```python
g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    col="sex",
    kind="scatter",
    height=4
)

g.set_axis_labels("Total bill ($)", "Tip ($)")
g.set_titles("Sex: {col_name}")
g.set(xlim=(0, 60), ylim=(0, 12))

g.figure.suptitle("Bill and Tip by Sex", y=1.05)
g.figure.tight_layout()

plt.show()
```

**Remember:** Use axes methods to customize an individual axes. Use grid methods or the underlying figure/axes objects to customize a figure-level result.

---

## 10. Choosing the Right Function: Practical Decision Process

Use this decision process before writing your plotting code:

```text
What do you need to create?
          |
          v
Do you need a single plot inside a Matplotlib-controlled layout?
          |
         Yes ----> Use an axes-level function
          |       and pass ax=...
          |
          No
          |
          v
Do you need automatic panels based on categorical variables?
          |
         Yes ----> Use relplot(), displot(),
          |       catplot(), or FacetGrid
          |
          No
          |
          v
Do you need a custom multi-plot layout?
          |
         Yes ----> Use plt.subplots() with
          |       axes-level functions
          |
          No
          |
          v
Choose the simplest function that matches the visualization task.
```

### Practical examples

| Task                                       | Recommended approach                    | Reason                                  |
| ------------------------------------------ | --------------------------------------- | --------------------------------------- |
| One scatter plot                           | `scatterplot()`                         | One axes is sufficient                  |
| Histogram in a dashboard                   | `histplot(ax=...)`                      | Fits a custom Matplotlib layout         |
| Scatter plots by category                  | `relplot(col=...)`                      | Automatic faceting                      |
| Several different plot types in one figure | `plt.subplots()` + axes-level functions | Different plot types need explicit axes |
| Custom plot repeated across many subsets   | `FacetGrid`                             | Flexible mapping across facets          |
| Distribution panels by category            | `displot(col=...)`                      | Figure-level distribution interface     |

---

## 11. Common Mistakes and How to Fix Them

### Mistake 1: Passing `ax=` to a figure-level function

Incorrect:

```python
fig, ax = plt.subplots()
sns.displot(data=tips, x="total_bill", ax=ax)
```

Correct:

```python
fig, ax = plt.subplots()
sns.histplot(data=tips, x="total_bill", ax=ax)
```

Or let the figure-level function manage its own figure:

```python
sns.displot(data=tips, x="total_bill")
```

### Mistake 2: Treating a FacetGrid as an Axes

Incorrect:

```python
g = sns.relplot(data=tips, x="total_bill", y="tip")
g.set_xlabel("Total bill")
```

Correct:

```python
g = sns.relplot(data=tips, x="total_bill", y="tip")
g.set_axis_labels("Total bill ($)", "Tip ($)")
```

### Mistake 3: Creating a new figure unnecessarily

If you use an axes-level function without passing `ax`, it draws on the current axes. If you need deterministic placement, create the axes explicitly and pass it.

```python
fig, ax = plt.subplots()
sns.histplot(data=tips, x="total_bill", ax=ax)
```

### Mistake 4: Confusing figure title and axes title

- `ax.set_title()` sets the title of one axes.
- `fig.suptitle()` sets a title for the complete figure.
- `g.set_titles()` sets facet titles on a grid.

### Mistake 5: Overusing faceting

Faceting can become difficult to read when a variable has many unique categories. Before creating dozens of panels, inspect category counts and consider filtering, grouping, or using another visualization.

---

## 12. Rules and Edge Cases

1. **Axes-level functions generally return an `Axes`.** Use the returned object or the `ax` variable for customization.
2. **Figure-level functions return grid objects.** For example, `relplot()` returns a `FacetGrid`, and `displot()` returns a `FacetGrid`.
3. **Figure-level functions manage their own figure.** Do not expect to position them inside an existing `plt.subplots()` axes using `ax=`.
4. **`FacetGrid` is not limited to one plot family.** It can map compatible plotting functions across subsets.
5. **An axes-level function can be used without `ax=`.** Seaborn draws on the current axes, but explicit axes assignment is usually clearer in multi-panel work.
6. **The exact return class path can vary by library version.** Test behavior and object capabilities rather than relying on a printed class string.
7. **Figure dimensions differ in meaning.** In a figure-level grid, `height` and `aspect` commonly describe each facet, not necessarily the entire figure.
8. **Avoid mixing layout managers blindly.** Use `tight_layout()` or constrained layout deliberately; titles and legends may need additional space.
9. **Not every plotting function has a figure-level counterpart.** Use an axes-level function with `FacetGrid` when you need faceting for a plot without a convenience wrapper.
10. **Seaborn and Matplotlib versions matter.** Some parameters, such as legend controls, may differ across releases. Check the installed function signature when behavior differs.

---

## 13. Best Practices for EDA and ML Engineering

- Use axes-level functions when building a multi-panel EDA figure with different plot types.
- Use figure-level functions when comparing the same relationship or distribution across categories.
- Keep the same axis limits across comparable facets when visual comparison requires it.
- Use descriptive titles and axis labels; do not rely only on column names.
- Keep category order consistent across panels.
- Avoid creating too many facets from high-cardinality features.
- Separate exploratory plotting code from reusable plotting utilities.
- Save complete figure-level grids through their grid object, for example `g.savefig(...)`.
- Record the dataset filters and preprocessing steps used to create a plot.
- When analyzing a target variable, use facets or hue to compare feature behavior across target classes without confusing association with causation.

---

## 14. Summary

- Matplotlib's `Figure` is the complete canvas; an `Axes` is an individual plotting area.
- Axes-level Seaborn functions draw on one axes and generally accept `ax=`.
- Figure-level functions manage a figure and can create facets automatically.
- `scatterplot()`, `histplot()`, and `boxplot()` are examples of axes-level functions.
- `relplot()`, `displot()`, and `catplot()` are figure-level functions.
- `FacetGrid` provides flexible faceting and can map axes-level functions over subsets.
- Use axes-level functions for custom layouts and figure-level functions for convenient small multiples.

---

## 15. Review Questions

1. What is the difference between a Matplotlib `Figure` and an `Axes`?
2. What is an axes-level Seaborn function?
3. What is a figure-level Seaborn function?
4. Why does `relplot()` not use `ax=` in the same way as `scatterplot()`?
5. What object does `relplot()` return?
6. What is the purpose of `col` and `row` in figure-level functions?
7. When should you use `plt.subplots()` with axes-level functions?
8. What is the role of `FacetGrid`?
9. What is the difference between `map()` and `map_dataframe()`?
10. How would you create four different plot types in a single figure?

---

## 16. Practical Exercises

### Beginner

1. Create a single `scatterplot()` of `total_bill` against `tip`.
2. Create a single `histplot()` of `total_bill` and enable `kde=True`.
3. Store the returned axes object and change its title and axis labels.
4. Create a `relplot()` with `col="time"` and `kind="scatter"`.

### Intermediate

5. Create a 2 × 2 Matplotlib layout containing a scatter plot, histogram, box plot, and count plot.
6. Create a `catplot()` with `kind="box"` and `col="time"`.
7. Create a `displot()` with `hue="sex"` and compare the distributions.
8. Create a `FacetGrid` with `row="smoker"` and `col="time"` and map a scatter plot using `map_dataframe()`.

### Advanced

9. Build a reusable function that accepts a DataFrame and an existing `Axes`, then draws a scatter plot using an axes-level Seaborn function.
10. Create a faceted comparison with consistent x- and y-axis limits across panels.
11. Build a custom EDA figure with at least four different axes-level plots and a figure-level title.
12. Compare the same feature relationship with a single axes-level plot and a figure-level faceted plot. Explain which is more useful for the question being investigated.

---

## 17. Mini-Project: Student Performance EDA Layout

Use the `student_performance.csv` dataset if available. Otherwise, create or use a dataset with these columns:

| Column | Description | Type |
|---|---|---|
| `study_hours` | Weekly study hours | Numerical |
| `attendance` | Attendance percentage | Numerical |
| `score` | Final examination score | Numerical |
| `department` | Academic department | Categorical |
| `passed` | Pass/fail outcome | Categorical |

### Requirements

1. Create a 2 × 2 custom EDA layout using axes-level functions.
2. Plot `study_hours` against `score`.
3. Plot the distribution of `score`.
4. Compare `score` across `department` with a box plot.
5. Plot the number of records in each `passed` category.
6. Create a figure-level `relplot()` with `col="passed"` to compare the study-hours relationship across outcomes.
7. Add meaningful titles, axis labels, and legends.
8. Write 5–8 observations based on the plots. Do not claim causation from correlation or group differences.

### Deliverables

- Python source file or notebook.
- Saved custom EDA figure.
- Saved figure-level faceted figure.
- Short interpretation of the main patterns and limitations.

---

## 18. Further Reading

- [Seaborn — Overview of the API](https://seaborn.pydata.org/tutorial/function_overview.html)
- [Seaborn — Figure-level vs. Axes-level functions](https://seaborn.pydata.org/tutorial/function_overview.html)
- [Seaborn — `FacetGrid`](https://seaborn.pydata.org/generated/seaborn.FacetGrid.html)
- [Seaborn — `relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html)
- [Matplotlib — Figures and Axes](https://matplotlib.org/stable/users/explain/quick_start.html)

---
