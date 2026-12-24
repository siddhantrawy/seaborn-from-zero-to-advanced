# Chapter 2: Understanding Seaborn Architecture and Fundamentals

## Chapter Promise

Understand how Seaborn transforms structured data into statistical graphics, how its plotting functions are organized, how variables are mapped to visual properties, and how to select, customize, and interpret the right plot for an analytical question.

## Learning Objectives

By the end of this chapter, you should be able to:

1. Explain Seaborn's architecture and its relationship with Matplotlib.
2. Describe the complete workflow from input data to a rendered visualization.
3. Distinguish long-form and wide-form data.
4. Understand the roles of `data`, `x`, `y`, `hue`, `size`, `style`, `row`, and `col`.
5. Classify Seaborn functions into their major plotting families.
6. Distinguish axes-level and figure-level functions.
7. Identify the return objects produced by common Seaborn functions.
8. Read function signatures and verify parameter support.
9. Customize Seaborn plots using Matplotlib objects.
10. Diagnose common plotting errors and interpret visual output responsibly.

## 1. Seaborn Architecture: The Big Picture

Seaborn is a high-level Python library for statistical data visualization. It provides a convenient interface for creating informative graphics from structured datasets. It is built on top of Matplotlib, which provides the underlying figure, axes, and rendering infrastructure.

A useful conceptual model is:

**Input data → Variable mapping → Statistical transformation (when applicable) → Visual representation → Matplotlib rendering**

| Stage | What happens | Example |
|---|---|---|
| Input data | Seaborn receives observations and variables | Pandas DataFrame |
| Variable mapping | Variables are assigned to visual channels | `x`, `y`, `hue` |
| Statistical transformation | Data may be binned, aggregated, smoothed, or summarized | Histogram bins, mean estimate |
| Visual representation | Results become points, lines, bars, or cells | Scatter plot, box plot |
| Rendering | Matplotlib draws the figure | Figure and Axes |

Not every Seaborn function performs a statistical calculation. A scatter plot usually displays individual observations directly. A histogram groups observations into bins. A bar plot commonly estimates an aggregate for each category.

### 1.1 Seaborn and Matplotlib have different roles

- **Seaborn:** Provides high-level statistical plotting functions, semantic mappings, convenient defaults, and plot-specific statistical behavior.
- **Matplotlib:** Provides the foundational Figure and Axes objects, rendering, layout, annotations, and detailed customization.
- **Pandas:** Provides labelled tabular data structures and data preparation operations.
- **NumPy:** Provides numerical arrays and mathematical operations used throughout the Python scientific ecosystem.

Seaborn does not replace Matplotlib. It makes common statistical plots easier to create while allowing Matplotlib customization when more control is required.

### 1.2 The object hierarchy

A Matplotlib visualization commonly contains:

```text
Figure
└── Axes
    ├── X-axis and Y-axis
    ├── Title and labels
    ├── Data artists
    │   ├── Points
    │   ├── Lines
    │   ├── Bars
    │   └── Other graphical elements
    └── Legend
```

- A **Figure** is the complete drawing canvas.
- An **Axes** is an individual plotting area inside the Figure.
- An **Axis** represents a coordinate axis, such as the x-axis or y-axis.
- An **Artist** is a visual element drawn on the Figure, such as a line, text object, patch, or collection.

A Figure can contain one Axes or multiple Axes.

## 2. The Core Seaborn Workflow

A reliable workflow keeps visualization code readable and reproducible.

### 2.1 Import the libraries

```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
```

| Alias | Responsibility |
|---|---|
| `np` | Numerical arrays and mathematical operations |
| `pd` | DataFrames, Series, loading, and transformation |
| `sns` | Statistical visualization |
| `plt` | Matplotlib figure creation, display, and utilities |

### 2.2 Load or prepare data

For an online Seaborn example dataset:

```python
tips = sns.load_dataset("tips")
```

This may require internet access if the dataset is not cached. For an offline demonstration, construct a small DataFrame:

```python
tips = pd.DataFrame({
    "total_bill": [16.99, 10.34, 21.01, 23.68, 24.59, 25.29],
    "tip": [1.01, 1.66, 3.50, 3.31, 3.61, 4.71],
    "time": ["Dinner", "Dinner", "Dinner", "Dinner", "Dinner", "Dinner"],
    "smoker": ["No", "No", "Yes", "No", "Yes", "No"],
    "size": [2, 3, 3, 2, 4, 4]
})

print(tips.head())
```

**Expected output**

```text
   total_bill   tip    time smoker  size
0       16.99  1.01  Dinner     No     2
1       10.34  1.66  Dinner     No     3
2       21.01  3.50  Dinner    Yes     3
3       23.68  3.31  Dinner     No     2
4       24.59  3.61  Dinner    Yes     4
```

The local sample is intentionally small and illustrative. Use a larger real dataset for meaningful statistical analysis.

### 2.3 Inspect the data

```python
print("Shape:", tips.shape)
print("Columns:", tips.columns.tolist())
print("\nData types:")
print(tips.dtypes)
print("\nMissing values:")
print(tips.isna().sum())
```

**Expected output**

```text
Shape: (6, 5)
Columns: ['total_bill', 'tip', 'time', 'smoker', 'size']

Data types:
total_bill    float64
tip           float64
time           object
smoker         object
size            int64
dtype: object

Missing values:
total_bill    0
tip           0
time          0
smoker        0
size          0
dtype: int64
```

Inspection helps detect missing values, unexpected types, invalid ranges, and incorrect category labels before plotting.

### 2.4 State the analytical question

Choose the plot based on the question, not the other way around.

| Analytical question | Possible plot |
|---|---|
| Are two numerical variables related? | Scatter plot |
| How is a numerical variable distributed? | Histogram, KDE, ECDF |
| How does a numerical variable vary by group? | Box plot, violin plot, strip plot |
| How do category counts compare? | Count plot |
| Is there a fitted trend? | Regression plot |
| How do numeric variables correlate? | Heatmap |
| Does a relationship differ across subgroups? | Faceted plot |

### 2.5 Map variables, draw, customize, interpret

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip"
)

plt.title("Restaurant Bill vs Tip")
plt.xlabel("Total bill")
plt.ylabel("Tip")
plt.tight_layout()
plt.show()
```

The `data` argument supplies the DataFrame. The `x` and `y` arguments identify the columns mapped to horizontal and vertical position.

## 3. Understanding the `data` Parameter

The `data` parameter identifies the dataset from which variables are selected. In DataFrame-oriented Seaborn code, `x`, `y`, and other semantic parameters can refer to column names.

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip"
)
plt.show()
```

- `data=tips` supplies the observations.
- `x="total_bill"` maps the `total_bill` column to horizontal position.
- `y="tip"` maps the `tip` column to vertical position.

### 3.1 Column-name mapping versus direct Series input

Both forms are commonly valid:

```python
# DataFrame column-name mapping
sns.scatterplot(data=tips, x="total_bill", y="tip")

# Direct Series input
sns.scatterplot(x=tips["total_bill"], y=tips["tip"])

plt.show()
```

Column-name mapping is often clearer when multiple variables and semantic mappings are used. Direct Series input is useful when the data has already been selected or transformed.

### 3.2 Column names are exact identifiers

This is incorrect if the DataFrame has no column named `total_bil`:

```python
# Incorrect: misspelled column name
sns.scatterplot(data=tips, x="total_bil", y="tip")
```

Inspect the actual names:

```python
print(tips.columns.tolist())
```

**Expected output**

```text
['total_bill', 'tip', 'time', 'smoker', 'size']
```

Column names are case-sensitive. `Tip` and `tip` are different names.

## 4. Long-Form and Wide-Form Data

Seaborn supports long-form and wide-form data. Understanding the distinction helps you choose the correct data layout and map variables clearly.

### 4.1 Long-form data

In long-form data, each variable has its own column and each row represents one observation.

| student | subject | score |
|---|---|---:|
| Asha | Maths | 82 |
| Asha | Science | 88 |
| Ravi | Maths | 75 |
| Ravi | Science | 91 |

```python
scores = pd.DataFrame({
    "student": ["Asha", "Asha", "Ravi", "Ravi"],
    "subject": ["Maths", "Science", "Maths", "Science"],
    "score": [82, 88, 75, 91]
})

print(scores)
```

**Expected output**

```text
  student  subject  score
0    Asha    Maths     82
1    Asha  Science     88
2    Ravi    Maths     75
3    Ravi  Science     91
```

Plot the variables explicitly:

```python
sns.barplot(
    data=scores,
    x="subject",
    y="score",
    hue="student",
    errorbar=None
)
plt.title("Student Scores by Subject")
plt.tight_layout()
plt.show()
```

### 4.2 Wide-form data

In wide-form data, multiple measurements are stored in separate columns.

| student | Maths | Science |
|---|---:|---:|
| Asha | 82 | 88 |
| Ravi | 75 | 91 |

```python
wide_scores = pd.DataFrame({
    "student": ["Asha", "Ravi"],
    "Maths": [82, 75],
    "Science": [88, 91]
})

print(wide_scores)
```

**Expected output**

```text
  student  Maths  Science
0    Asha     82       88
1    Ravi     75       91
```

Some Seaborn functions accept wide-form input, but the interpretation depends on the function and supplied structure. For explicit mappings, long-form data is often easier to reason about.

### 4.3 Convert wide form to long form using `melt()`

```python
long_scores = wide_scores.melt(
    id_vars="student",
    var_name="subject",
    value_name="score"
)

print(long_scores)
```

**Expected output**

```text
  student  subject  score
0    Asha    Maths     82
1    Ravi    Maths     75
2    Asha  Science     88
3    Ravi  Science     91
```

- `id_vars` preserves identifier columns.
- `var_name` names the column containing former measurement-column names.
- `value_name` names the column containing measurement values.

### 4.4 Comparison

| Aspect | Long-form | Wide-form |
|---|---|---|
| Variable layout | One column per variable | Measurements may occupy multiple columns |
| Observation layout | Each row is an observation | One row may contain multiple measurements |
| Grouping | Often represented by a category column | Often implied by separate columns |
| Seaborn mapping | Usually explicit | Depends on function and structure |
| Common transformation | `melt()` | `pivot()` or `pivot_table()` |

**Practical guideline:** Prefer long-form data when explicit variable mappings are useful. Do not reshape data without checking what one row represents.

## 5. Mapping Variables to Visual Properties

Seaborn semantic mappings assign variables to visual channels. These mappings can communicate additional dimensions without creating separate plots.

### 5.1 `x` and `y`: position

`x` and `y` specify horizontal and vertical position.

```python
sns.scatterplot(data=tips, x="total_bill", y="tip")
plt.show()
```

Position is a precise visual channel and is effective for comparing numerical values.

### 5.2 `hue`: colour

`hue` maps a variable to colour.

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time"
)
plt.show()
```

For a categorical variable, Seaborn assigns different colours to categories. For a numeric variable, colour can represent a continuous range, depending on the plot and settings.

**Expected visual output**

![Scatter plot with meal-time hue](Seaborn_Chapter_02_Assets/01_scatter_semantic_hue.png)

- **X-axis:** Total bill.
- **Y-axis:** Tip.
- **Colour:** Meal time (`Lunch` or `Dinner`).
- **Marks:** Individual observations.
- **Interpretation:** The plot allows the relationship to be inspected while distinguishing meal-time groups.

Use colours with sufficient contrast. Avoid using many nearly indistinguishable colours.

### 5.3 `size`: marker size

`size` maps a variable to marker size in supported functions.

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    size="size",
    hue="time"
)
plt.show()
```

Here, party size controls marker size. A size legend helps readers interpret the mapping. Use size encoding only when it adds useful information; marker area and diameter are not perceived in the same way.

### 5.4 `style`: marker or line style

`style` maps a variable to marker shape or line style, depending on the function.

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    style="smoker"
)
plt.show()
```

Colour and marker shape encode two categorical variables. This can improve accessibility, but too many combinations can clutter the plot.

### 5.5 `row` and `col`: faceting

In supported figure-level functions, `row` and `col` create separate panels for categories.

```python
sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="smoker",
    col="time",
    kind="scatter"
)
plt.show()
```

This creates one panel for each meal-time category.

**Expected visual output**

![Faceted comparison by meal time](Seaborn_Chapter_02_Assets/02_faceted_comparison.png)

Faceting is useful when a single chart becomes crowded or when you want to compare the same relationship across subgroups using consistent axes.

### 5.6 Semantic mapping summary

| Parameter | Typical visual role | Example |
|---|---|---|
| `x` | Horizontal position | `x="total_bill"` |
| `y` | Vertical position | `y="tip"` |
| `hue` | Colour | `hue="time"` |
| `size` | Marker size | `size="size"` |
| `style` | Marker or line style | `style="smoker"` |
| `row` | Facet rows | `row="day"` |
| `col` | Facet columns | `col="time"` |

Not every function supports every parameter. Check the specific function's documentation.

## 6. Main Seaborn Function Families

Seaborn functions are organized around analytical questions.

| Family | Main question | Representative functions |
|---|---|---|
| Relational | How are variables related? | `scatterplot()`, `lineplot()`, `relplot()` |
| Distribution | What is the distribution of a variable? | `histplot()`, `kdeplot()`, `ecdfplot()`, `displot()` |
| Categorical | How do values or distributions differ by group? | `barplot()`, `countplot()`, `boxplot()`, `violinplot()`, `catplot()` |
| Regression | What fitted trend is present? | `regplot()`, `lmplot()`, `residplot()` |
| Matrix | How can matrix values be represented? | `heatmap()`, `clustermap()` |
| Multi-plot grids | How do patterns vary across panels or variable pairs? | `FacetGrid`, `PairGrid`, `JointGrid`, `pairplot()`, `jointplot()` |

### 6.1 Relational plots

Use relational plots to investigate relationships between variables.

```python
sns.scatterplot(data=tips, x="total_bill", y="tip")
plt.show()
```

A scatter plot shows individual observations. A line plot is useful when the x-axis has a meaningful order, such as time.

### 6.2 Distribution plots

Use distribution plots to understand shape, centre, spread, and tails.

```python
sns.histplot(data=tips, x="total_bill", bins=6)
plt.show()
```

**Expected visual output**

![Histogram and categorical distribution examples](Seaborn_Chapter_02_Assets/03_distribution_and_categorical.png)

A histogram groups numerical values into bins. The bin count and width affect the appearance; very few bins can hide structure, while too many can make random variation look meaningful.

### 6.3 Categorical plots

Use categorical plots to compare values or distributions across groups.

```python
sns.boxplot(data=tips, x="time", y="tip")
plt.show()
```

A box plot summarizes a distribution using quartiles, a median, and whiskers. By default, Seaborn's boxplot whiskers extend to the most extreme observations within 1.5 IQR of the quartiles. Points beyond them are plotted as fliers; they are not automatically data errors.

### 6.4 Regression plots

Use regression plots to show observations with a fitted relationship.

```python
sns.regplot(data=tips, x="total_bill", y="tip")
plt.show()
```

**Expected visual output**

![Illustrative regression trend](Seaborn_Chapter_02_Assets/04_regression_illustration.png)

A fitted line summarizes a selected model form. It does not establish causality. A linear fit may be inappropriate when the relationship is nonlinear or strongly affected by influential observations.

### 6.5 Matrix plots

A heatmap represents a matrix using colour.

```python
numeric = tips.select_dtypes(include="number")
correlation = numeric.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    center=0
)
plt.show()
```

**Expected visual output**

![Correlation heatmap](Seaborn_Chapter_02_Assets/05_correlation_heatmap.png)

The example computes Pearson correlation for numerical columns. Correlation measures linear association, not causation, and may miss nonlinear relationships.

## 7. Axes-Level and Figure-Level Functions

This distinction affects how you create multi-panel plots and customize the result.

### 7.1 Axes-level functions

Axes-level functions draw a plot onto one Matplotlib `Axes`. Examples include:

- `scatterplot()`
- `lineplot()`
- `histplot()`
- `kdeplot()`
- `boxplot()`
- `violinplot()`
- `regplot()`
- `heatmap()`

Example:

```python
fig, ax = plt.subplots(figsize=(7, 5))

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    ax=ax
)

ax.set_title("Total Bill and Tip")
ax.set_xlabel("Total bill")
ax.set_ylabel("Tip")
fig.tight_layout()
plt.show()
```

**Expected output:** One figure containing one scatter plot, with meal time encoded by colour.

Explanation:

- `plt.subplots()` creates a Figure and an Axes.
- `fig` refers to the complete figure.
- `ax` refers to one plotting area.
- `ax=ax` tells Seaborn to draw on that existing Axes.
- `ax.set_title()` and axis-label methods customize the Axes.
- `fig.tight_layout()` adjusts spacing to reduce overlap.

Axes-level functions are useful when you want control over subplot placement or need to combine several plot types in a custom Matplotlib layout.

### 7.2 Figure-level functions

Figure-level functions manage a complete figure, often with one or more subplots. Examples include:

- `relplot()`
- `displot()`
- `catplot()`
- `lmplot()`
- `jointplot()`
- `pairplot()`
- `clustermap()`

Example:

```python
g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    col="smoker",
    kind="scatter"
)

g.set_axis_labels("Total bill", "Tip")
g.set_titles("Smoker: {col_name}")
plt.show()
```

Here, `relplot()` creates a figure-level grid. `g` is a `FacetGrid` object, not a single Matplotlib Axes. The `col` parameter creates panels for the categories in `smoker`.

### 7.3 Axes-level versus figure-level

| Aspect | Axes-level | Figure-level |
|---|---|---|
| Drawing target | One Matplotlib Axes | Complete figure or grid |
| Typical use | Single plot or custom subplot layout | Faceted or coordinated panels |
| Example | `scatterplot()` | `relplot()` |
| Return object | Usually Matplotlib Axes | Usually a Seaborn grid object |
| `ax=` support | Commonly accepts `ax=` | Usually manages its own figure |
| Layout | You manage the layout | Seaborn manages the grid layout |

**Important:** Do not pass `ax=` to a figure-level function unless its documented signature explicitly supports it. Figure-level functions generally create and manage their own figure.

## 8. Understanding Return Objects

Knowing what a plotting function returns is essential for customization.

### 8.1 Axes-level return value

```python
ax = sns.scatterplot(data=tips, x="total_bill", y="tip")

print(type(ax).__name__)
print(hasattr(ax, "set_title"))
```

**Expected output**

```text
Axes
True
```

An axes-level function generally returns a Matplotlib Axes object. You can use it to set labels, limits, ticks, annotations, and other properties.

```python
ax.set_title("Bill vs Tip")
ax.set_xlim(0, 40)
ax.set_ylim(0, 6)
plt.show()
```

Choose axis limits carefully. A truncated axis can exaggerate differences or hide observations.

### 8.2 Figure-level return value

```python
g = sns.relplot(
    data=tips,
    x="total_bill",
    y="tip",
    col="time",
    kind="scatter"
)

print(type(g).__name__)
print(type(g.figure).__name__)
```

**Expected output**

```text
FacetGrid
Figure
```

A figure-level function such as `relplot()` returns a grid object such as `FacetGrid`. The grid provides access to the underlying Figure and Axes and has grid-specific methods.

```python
g.set_axis_labels("Total bill", "Tip")
g.figure.suptitle("Bill and Tip by Meal Time")
g.figure.tight_layout()
plt.show()
```

The grid object is not interchangeable with a single Axes. Use methods appropriate to the returned object.

### 8.3 Common return-object pattern

| Function | Level | Typical return |
|---|---|---|
| `scatterplot()` | Axes-level | `matplotlib.axes.Axes` |
| `histplot()` | Axes-level | `matplotlib.axes.Axes` |
| `boxplot()` | Axes-level | `matplotlib.axes.Axes` |
| `heatmap()` | Axes-level | `matplotlib.axes.Axes` |
| `relplot()` | Figure-level | `FacetGrid` |
| `displot()` | Figure-level | `FacetGrid` |
| `catplot()` | Figure-level | `FacetGrid` |
| `pairplot()` | Figure-level | `PairGrid` |
| `jointplot()` | Figure-level | `JointGrid` |

Return types are useful for deciding how to customize a plot. Verify the return behavior for the installed library version.

## 9. Reading Function Signatures and Parameters

A function signature describes accepted arguments, required parameters, and default values.

Inspect the installed signature:

```python
import inspect
print(inspect.signature(sns.scatterplot))
```

The exact signature depends on the Seaborn version. A commonly seen signature includes parameters such as:

```python
sns.scatterplot(
    data=None,
    *,
    x=None,
    y=None,
    hue=None,
    size=None,
    style=None,
    palette=None,
    hue_order=None,
    hue_norm=None,
    sizes=None,
    size_order=None,
    size_norm=None,
    markers=True,
    style_order=None,
    legend="auto",
    ax=None,
    **kwargs
)
```

Important parameter groups:

- **Data and variables:** `data`, `x`, `y`.
- **Semantic mappings:** `hue`, `size`, `style`.
- **Mapping control:** `palette`, `hue_order`, `hue_norm`, `sizes`, `size_order`, `markers`, `style_order`.
- **Legend control:** `legend`.
- **Axes target:** `ax`.
- **Additional properties:** `**kwargs` may pass supported properties to underlying plotting elements.

### 9.1 Inspect documentation and version

```python
help(sns.scatterplot)
print(inspect.signature(sns.scatterplot))
print("Seaborn version:", sns.__version__)
```

Use documentation to verify parameter support. A parameter accepted by `scatterplot()` may not be accepted by `heatmap()`.

## 10. A Complete Fundamental Example

This example combines data preparation, semantic mapping, axes-level customization, and interpretation.

```python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

tips = pd.DataFrame({
    "total_bill": [16.99, 10.34, 21.01, 23.68, 24.59, 25.29,
                   8.77, 26.88, 15.04, 14.78, 10.27, 35.26],
    "tip": [1.01, 1.66, 3.50, 3.31, 3.61, 4.71,
            2.00, 3.12, 1.96, 3.23, 1.71, 5.00],
    "time": ["Dinner", "Dinner", "Dinner", "Dinner", "Dinner", "Dinner",
             "Lunch", "Dinner", "Lunch", "Lunch", "Lunch", "Dinner"],
    "smoker": ["No", "No", "Yes", "No", "Yes", "No",
               "No", "Yes", "No", "Yes", "No", "Yes"],
    "size": [2, 3, 3, 2, 4, 4, 2, 4, 2, 2, 2, 4]
})

fig, ax = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    style="smoker",
    size="size",
    ax=ax
)

ax.set_title("Restaurant Bill and Tip Relationship")
ax.set_xlabel("Total bill")
ax.set_ylabel("Tip amount")
fig.tight_layout()
plt.show()
```

**Expected output:** A scatter plot with total bill on the x-axis and tip on the y-axis. Colour distinguishes meal time, marker shape distinguishes smoker status, and marker size represents party size.

### Interpretation checklist

1. Is there an overall upward or downward pattern?
2. Do lunch and dinner observations appear in different regions?
3. Does the pattern look similar for smokers and non-smokers?
4. Are there clusters or unusually distant observations?
5. Are some groups represented by fewer observations?
6. What additional analysis is required before making a statistical claim?

Do not treat visual separation as proof of statistical significance. Use appropriate statistical methods and account for the data-collection process.

## 11. Common Errors and Troubleshooting

| Problem | Likely cause | What to check |
|---|---|---|
| `ModuleNotFoundError: seaborn` | Package missing from active environment | Install in the active interpreter |
| Variable-related `ValueError` | Invalid column name or mapping | Check `df.columns` and spelling |
| Empty plot | Data may be empty, missing, or filtered out | Check row count and missing values |
| Unexpected grouping | Unexpected values or dtype | Inspect `unique()`, `value_counts()`, and `dtypes` |
| Too many legend entries | High-cardinality variable mapped to a category | Review the variable and mapping |
| Overlapping labels | Figure too small or layout crowded | Increase figure size and use `tight_layout()` |
| `ax` argument error | Figure-level function given unsupported `ax` | Check the function's interface level |
| Different appearance across machines | Different versions or settings | Record versions and set style explicitly |

Useful inspection commands:

```python
print(tips.columns.tolist())
print(tips.dtypes)
print(tips.shape)
print(tips.isna().sum())
print(tips.nunique())
print(tips["time"].value_counts(dropna=False))
```

### 11.1 Package installation check

Run installation in the same Python environment that executes your code:

```bash
python -m pip install seaborn matplotlib pandas numpy
```

Then verify:

```python
import seaborn as sns
print(sns.__version__)
```

## 12. Best Practices

1. Inspect the data before creating a plot.
2. State the analytical question before selecting a function.
3. Prefer explicit `data`, `x`, and `y` mappings for readable DataFrame-based code.
4. Understand whether a function is axes-level or figure-level.
5. Store the returned object when you need to customize the plot.
6. Use `hue`, `size`, and `style` only when the mappings add useful information.
7. Keep legends readable and avoid excessive categories.
8. Use long-form data when explicit variable mappings make the analysis clearer.
9. Check function documentation rather than assuming all functions accept the same parameters.
10. Avoid interpreting a visual association as a causal effect.
11. Record package versions for reproducible analysis.
12. Use Matplotlib for detailed customization when necessary.

## 13. Chapter Summary

- Seaborn maps data variables to visual properties and uses Matplotlib to render graphics.
- A Figure is the complete canvas; an Axes is an individual plotting area.
- A typical workflow is inspect data, define a question, choose a plot, map variables, customize, and interpret.
- Long-form data stores variables in columns and observations in rows; wide-form data stores multiple measurements in separate columns.
- `data`, `x`, and `y` define the dataset and primary positional mappings.
- `hue`, `size`, and `style` encode additional variables.
- `row` and `col` create facets in supported figure-level functions.
- Seaborn functions are organized into relational, distribution, categorical, regression, matrix, and grid interfaces.
- Axes-level functions generally draw on one Matplotlib Axes and return an Axes object.
- Figure-level functions manage a complete figure or grid and return a Seaborn grid object.
- Function signatures and documentation should be checked because parameters vary by function.
- Good visualization depends on data quality, appropriate plot selection, clear communication, and careful interpretation.

## 14. Review Questions

Answer in your own words. Use the code examples to verify your understanding.

1. Describe the conceptual stages from input data to a rendered Seaborn visualization.
2. Why does not every Seaborn function perform a statistical calculation?
3. What is the role of the `data` parameter?
4. Explain the difference between long-form and wide-form data.
5. What does `pandas.melt()` do, and when can it be useful?
6. Explain the purpose of `x`, `y`, `hue`, `size`, and `style`.
7. What are `row` and `col` used for in figure-level functions?
8. Name the main Seaborn function families and give one example from each.
9. What is an axes-level function?
10. What is a figure-level function?
11. What is the difference between the return values of `scatterplot()` and `relplot()`?
12. Why should you not assume that every Seaborn function accepts `ax=`?
13. How can you inspect a function's signature in Python?
14. Why can an overly complicated semantic mapping reduce readability?
15. Why does a visual pattern not automatically establish causation?

## 15. Practical Exercises

Use the `tips` dataset unless an exercise specifies otherwise. You can use the official example dataset or the local illustrative DataFrame from Section 2.

### Beginner

1. Import Seaborn, Pandas, and Matplotlib using conventional aliases.
2. Load or construct the `tips` dataset and print its column names, shape, and dtypes.
3. Create a scatter plot mapping `total_bill` to x and `tip` to y.
4. Store the returned Axes object and use it to set the title and axis labels.
5. Inspect `time` and `smoker` using `value_counts()`.

### Intermediate

6. Recreate the scatter plot using `hue="time"`.
7. Add `style="smoker"` and describe the additional information conveyed.
8. Create a figure-level `relplot()` with `col="time"` and explain how the panels differ.
9. Create a wide-form DataFrame with at least two measurement columns, then convert it to long form using `melt()`.
10. Create a plot from the long-form DataFrame using a category on x and the measurement on y.

### Advanced

11. Create a custom Matplotlib Figure and Axes, then draw a Seaborn plot on the supplied Axes.
12. Create a figure-level plot and customize its axis labels and figure title using the returned grid object.
13. Inspect the signatures of `scatterplot()`, `relplot()`, and `heatmap()`. Record three differences in their accepted parameters.
14. Design a plot using at least two semantic mappings. Explain why each mapping is useful and whether the legend remains readable.
15. Write a short analysis explaining one supported observation and one conclusion that cannot be made from the chart alone.

## 16. Mini-Project: Explore Restaurant Data Using Seaborn's Core Interfaces

**Objective:** Demonstrate that you can prepare data, select an appropriate Seaborn function, map variables, customize the result, and explain the output.

**Dataset:** Use Seaborn's built-in `tips` dataset. If working offline, use the local illustrative dataset from Section 2 and clearly identify it as a sample.

### Tasks

1. Load or construct the dataset and inspect it.
2. Identify numerical and categorical variables.
3. Write four analytical questions that can be investigated using different plot families.
4. Create at least one axes-level plot and one figure-level plot.
5. Use at least two semantic mappings, such as `hue` and `style`.
6. Convert a small wide-form dataset to long form and visualize it.
7. Customize titles, labels, legends, and figure layout.
8. Document the main patterns and limitations of your observations.

### Deliverables

- A reproducible Python notebook or script.
- At least four labelled visualizations.
- An explanation of the variable mappings used.
- A comparison of axes-level and figure-level functions.
- A concise findings and limitations section.

## 17. Further Reading

- Seaborn tutorial: https://seaborn.pydata.org/tutorial.html
- Seaborn function API: https://seaborn.pydata.org/api.html
- Seaborn relational plots: https://seaborn.pydata.org/generated/seaborn.relplot.html
- Seaborn scatter plot: https://seaborn.pydata.org/generated/seaborn.scatterplot.html
- Pandas `melt()`: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.melt.html
- Matplotlib Figure API: https://matplotlib.org/stable/api/figure_api.html
- Matplotlib Axes API: https://matplotlib.org/stable/api/axes_api.html