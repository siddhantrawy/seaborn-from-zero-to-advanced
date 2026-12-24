# Chapter 1: Introduction to Seaborn

## Chapter Promise

Understand what Seaborn is, why it exists, how it fits into the Python data-science ecosystem, how it differs from Matplotlib, and how to prepare a Python environment and create, customize, and interpret your first statistical visualizations.

## Learning Objectives

After completing this chapter, you should be able to:

1. Define data visualization and explain its role in data analysis.
2. Explain Seaborn's purpose, design philosophy, strengths, and limitations.
3. Describe the relationship between Seaborn, Matplotlib, NumPy, Pandas, SciPy, and Scikit-learn.
4. Distinguish Seaborn's high-level interface from Matplotlib's plotting infrastructure.
5. Install Seaborn and verify the active Python environment.
6. Load and inspect a dataset.
7. Create and customize scatter plots using Seaborn.
8. Explain how `hue`, `size`, and `style` encode variables.
9. Interpret a visualization without confusing association with causation.
10. Apply visualization in exploratory data analysis and AI/ML workflows.

## 1. Introduction: Why Data Visualization Matters

Data visualization represents data using visual forms such as points, lines, bars, distributions, and colour-encoded matrices. It helps people inspect patterns, compare groups, detect unusual observations, and communicate findings.

A table is useful for exact values. A plot is useful for seeing structure across many values. With 10,000 customer records, manually reading each row is a poor way to answer questions such as:

- How are customer ages distributed?
- Do higher monthly charges tend to occur with longer customer tenure?
- Does churn differ across contract types?
- Are there extreme values in transaction amounts?
- Which numerical variables move together?

Visualization does not replace numerical analysis. It complements numerical analysis by revealing structure that may be difficult to notice in raw tables or summary statistics.

### 1.1 Common analytical questions and useful plots

| Analytical question | Common visualization | What to inspect |
|---|---|---|
| How is one numerical variable distributed? | Histogram, KDE, ECDF | Shape, centre, spread, skew, tails |
| How do two numerical variables relate? | Scatter plot, line plot | Direction, form, clusters, outliers |
| How does a numerical variable differ across groups? | Box plot, violin plot, strip plot | Median, spread, overlap, unusual values |
| How do category counts compare? | Count plot, bar plot | Frequencies or estimated values |
| How do numerical variables correlate? | Correlation heatmap | Strength and direction of linear association |
| Do patterns differ across subgroups? | Faceted plots | Group-specific patterns and possible interactions |

A plot is a model of the data, not the data itself. Axis limits, bin widths, aggregation, sampling, and colour scales can affect the impression it creates.

### 1.2 Why visualization is important in AI and Machine Learning

Visualization is useful throughout an AI/ML workflow:

1. **Before training:** Understand distributions, missing values, class imbalance, and feature relationships.
2. **During preprocessing:** Check transformations, scaling, encoding, and outlier treatment.
3. **During training:** Inspect learning curves and compare experiments.
4. **After training:** Analyze predictions, residuals, confusion matrices, and error patterns.
5. **During communication:** Explain findings to technical and non-technical stakeholders.

A model can produce a metric even when the dataset contains data-quality problems. Visualization helps expose issues that a single metric may hide.

## 2. What Is Seaborn?

Seaborn is a Python library for statistical data visualization. It provides a high-level interface for drawing informative statistical graphics and is built on top of Matplotlib.

In practical terms, Seaborn makes common statistical plots easier to create, especially when data is stored in a Pandas DataFrame. It provides functions for distributions, relationships, categorical comparisons, regression visualizations, and matrix-style plots.

The conventional import alias is `sns`:

```python
import seaborn as sns
```

The alias is a community convention, not a special Python keyword. The library could technically be imported under another name, but `sns` is the standard used in most examples and documentation.

### 2.1 What Seaborn provides

- **High-level plotting functions:** Create common statistical graphics with concise code.
- **DataFrame-friendly interface:** Refer to columns by name using `data`, `x`, `y`, and related parameters.
- **Statistical summaries:** Several plots calculate estimates and uncertainty intervals.
- **Distribution tools:** Explore shape, density, cumulative distributions, and group differences.
- **Categorical tools:** Compare numerical distributions and estimates across categories.
- **Multivariate tools:** Examine relationships among several variables.
- **Faceting and grids:** Repeat plots across subsets of a dataset.
- **Themes and palettes:** Apply consistent visual styling.
- **Matplotlib integration:** Refine axes, figures, annotations, and layout using Matplotlib.

### 2.2 What Seaborn does not do

Seaborn is not:

- A database or data-storage system.
- A replacement for Pandas data cleaning.
- A Machine Learning training framework.
- A substitute for statistical reasoning.
- A complete interactive dashboard platform.
- A replacement for Matplotlib when fine-grained figure control is needed.

Seaborn draws visualizations. You still need to validate data, choose appropriate statistics, interpret results carefully, and communicate limitations.

### 2.3 A simple mental model

```text
Dataset
   |
   v
Pandas / NumPy data preparation
   |
   v
Seaborn plotting function
   |
   v
Matplotlib Figure and Axes
   |
   v
Rendered visualization
   |
   v
Human interpretation and further analysis
```

This is a conceptual workflow, not a mandatory architecture. Some Seaborn functions accept arrays directly, and some workflows use Matplotlib without Pandas.

## 3. The Python Data-Science Visualization Ecosystem

Seaborn commonly works with other Python libraries. Each has a different responsibility.

| Library | Main responsibility | Typical role in a workflow |
|---|---|---|
| NumPy | Numerical arrays and vectorized computation | Numerical transformations and calculations |
| Pandas | Tabular data manipulation | Read, clean, join, filter, and prepare data |
| Matplotlib | Figure and axes plotting infrastructure | Fine-grained plot and layout control |
| Seaborn | Statistical data visualization | EDA and statistical graphics |
| SciPy | Scientific and statistical computation | Statistical tests and numerical methods |
| Scikit-learn | Machine Learning | Preprocessing, model training, and evaluation |
| PyTorch | Deep Learning | Tensor computation and neural-network training |

A typical workflow is:

1. Load data with Pandas.
2. Validate and clean the data.
3. Use NumPy, Pandas, or SciPy for calculations.
4. Use Seaborn and Matplotlib to explore and communicate patterns.
5. Prepare features and train models with Scikit-learn or PyTorch.
6. Visualize model errors, predictions, metrics, and training behaviour.

Seaborn is often used before model training for exploratory data analysis (EDA), and after training for error analysis and model diagnostics.

### 3.1 Example: how the libraries work together

```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.DataFrame({
    "feature": [10, 12, 13, 15, 18, 20],
    "target": [21, 24, 25, 29, 34, 37]
})

# NumPy calculation
print("Mean feature:", np.mean(data["feature"]))

# Pandas inspection
print(data.describe())

# Seaborn visualization
sns.scatterplot(data=data, x="feature", y="target")

plt.title("Feature vs Target")
plt.tight_layout()
plt.show()
```

**Expected console output**

```text
Mean feature: 14.666666666666666

         feature     target
count   6.000000   6.000000
mean   14.666667  28.333333
std     3.829708   6.055301
min    10.000000  21.000000
25%    12.250000  24.250000
50%    14.000000  27.000000
75%    17.250000  32.750000
max    20.000000  37.000000
```

**Expected visual output:** Six points, with `feature` on the x-axis and `target` on the y-axis. The points show an increasing pattern.

## 4. Seaborn and Matplotlib: How They Differ

Seaborn is built on Matplotlib. They are complementary rather than competing libraries.

| Aspect | Matplotlib | Seaborn |
|---|---|---|
| Abstraction | General plotting foundation with detailed control | Higher-level statistical plotting interface |
| Typical code | Often more explicit setup | Often concise for statistical plots |
| DataFrame columns | Supported, but mapping is commonly more manual | Column names can be mapped directly |
| Statistical graphics | Can be built, but calculations may need separate code | Many common statistical graphics are built in |
| Styling | Flexible, with many manual choices | Useful statistical themes and palettes |
| Customization | Very extensive | Extensive, with Matplotlib available underneath |
| Best use | Precise figure construction and custom graphics | Fast, consistent statistical exploration |

### 4.1 A conceptual comparison

Matplotlib gives you plotting building blocks: figures, axes, artists, lines, markers, text, and patches. Seaborn adds convenient statistical plotting functions and sensible defaults on top of those building blocks.

For example, Seaborn can map a DataFrame column to an axis and use another column to divide observations by colour. Matplotlib can create the same final graphic, but you may need to manage more of the mapping and styling yourself.

### 4.2 Why learn both?

Professional visualization often uses both libraries:

- Start with Seaborn for concise statistical plots.
- Access the returned Matplotlib Axes or Figure when detailed control is needed.
- Use Matplotlib directly for plot types or layouts that Seaborn does not provide.

Learning Seaborn does not remove the need to understand Matplotlib's Figure and Axes concepts. These concepts are covered in detail in later chapters.

### 4.3 A small code comparison

**Seaborn version**

```python
sns.scatterplot(data=data, x="feature", y="target")
plt.show()
```

**Matplotlib version**

```python
fig, ax = plt.subplots()
ax.scatter(data["feature"], data["target"])
ax.set_xlabel("feature")
ax.set_ylabel("target")
ax.set_title("Feature vs Target")
plt.show()
```

Both can create a scatter plot. Seaborn provides a concise data-oriented interface; Matplotlib gives direct control over the plotting objects.

## 5. Installing and Setting Up Seaborn

Use a virtual environment for each project when possible. This isolates dependencies and makes projects easier to reproduce.

### 5.1 Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If activation is restricted by the system's PowerShell execution policy, follow your organization's or system administrator's approved setup rather than changing security settings blindly.

### 5.2 Install the required libraries

```bash
python -m pip install --upgrade pip
python -m pip install seaborn matplotlib pandas numpy
```

Some Seaborn features use SciPy for particular statistical operations. Install it when needed:

```bash
python -m pip install scipy
```

### 5.3 Verify the installation

```python
import seaborn as sns
import matplotlib
import pandas as pd
import numpy as np

print("Seaborn:", sns.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
```

**Expected output:** Four version lines, for example:

```text
Seaborn: 0.x.x
Matplotlib: 3.x.x
Pandas: 2.x.x
NumPy: 2.x.x
```

The exact version numbers depend on the installed environment. If imports and version output run without an exception, the libraries are available in the active Python environment.

**Important:** Run installation commands in the same environment or interpreter that your notebook, IDE, or script uses. A common beginner problem is installing a package into one Python environment and running code in another.

### 5.4 Save project dependencies

For a simple project, create a `requirements.txt` file:

```text
seaborn
matplotlib
pandas
numpy
scipy
```

Install the listed packages with:

```bash
python -m pip install -r requirements.txt
```

For reproducible production projects, pin tested versions or use a lockfile and record the Python version. Unpinned package names do not guarantee that every future installation will use identical versions.

### 5.5 Verify the active Python interpreter

```bash
python -c "import sys; print(sys.executable)"
```

**Expected output:** The path to the Python executable used by the current environment. When a virtual environment is active, the path should normally point inside the project's `.venv` directory.

## 6. Your First Seaborn Visualization

We will use the restaurant `tips` dataset as the conceptual example. Seaborn's built-in example datasets may require internet access if they are not cached. To make the chapter's code and charts reproducible offline, the following small local sample is used for the expected outputs.

### 6.1 Create a local sample dataset

```python
import pandas as pd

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

This is a deliberately small teaching sample, not the complete official `tips` dataset. Use the full dataset for realistic statistical analysis.

### 6.2 Load the official Seaborn sample dataset

When internet access is available, the full example dataset can be loaded with:

```python
import seaborn as sns

tips = sns.load_dataset("tips")
print(tips.head())
```

The official dataset contains 244 rows and 7 columns in the commonly distributed Seaborn example dataset. The local sample above contains only 12 rows and 5 columns.

### 6.3 Inspect the dataset

```python
print("Shape:", tips.shape)
print("Columns:", tips.columns.tolist())
print("\nData types:")
print(tips.dtypes)
print("\nMissing values:")
print(tips.isna().sum())
```

**Expected output for the local sample**

```text
Shape: (12, 5)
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

### 6.4 Create a scatter plot

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip"
)

plt.show()
```

**Expected visual output**

![First Seaborn-style scatter plot](Seaborn_Chapter_01_Assets/01_first_scatter_plot.png)

**Parameter explanation**

- `data=tips`: the DataFrame that contains the variables.
- `x="total_bill"`: use the `total_bill` column on the horizontal axis.
- `y="tip"`: use the `tip` column on the vertical axis.
- `plt.show()`: display the figure in a standard Python script.

**How to interpret the plot**

- Each point represents one restaurant bill.
- Its horizontal position indicates the total bill.
- Its vertical position indicates the tip.
- An upward tendency suggests a positive association: larger bills tend to be accompanied by larger tips.
- The points do not all lie on one line, so the relationship is not exact.

Do not conclude that a larger bill causes a larger tip from this plot alone. A scatter plot reveals association, not causation. Other variables and the way the data was collected may matter.

### 6.5 Add a grouping variable with `hue`

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time"
)

plt.show()
```

`hue="time"` assigns different colours to the categories in the `time` column. This lets you inspect whether lunch and dinner observations occupy different regions or show different patterns.

**Expected visual output**

![Scatter plot with hue encoding](Seaborn_Chapter_01_Assets/02_scatter_with_hue.png)

- **X-axis:** Total bill.
- **Y-axis:** Tip.
- **Colour:** Meal time (`Lunch` or `Dinner`).
- **Marks:** Individual observations.

`hue` is a visual encoding. It does not automatically prove that the groups differ statistically. Check group sizes, distributions, and suitable statistical summaries before making a strong conclusion.

### 6.6 Add marker size with `size`

```python
sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time",
    size="size"
)

plt.show()
```

`size="size"` maps the party-size variable to marker size. Larger parties are represented by larger markers.

**Expected visual output**

![Scatter plot with marker size encoding](Seaborn_Chapter_01_Assets/03_scatter_with_size.png)

Use marker-size encoding only when it adds useful information. Too many encodings can make a chart difficult to interpret.

### 6.7 Add marker style with `style`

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

`style="smoker"` maps smoker status to marker shape. Colour and marker shape now encode two different categorical variables.

### 6.8 Add a title and axis labels

```python
ax = sns.scatterplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="time"
)

ax.set(
    title="Restaurant Bill Amount vs Tip",
    xlabel="Total Bill",
    ylabel="Tip"
)

plt.tight_layout()
plt.show()
```

Here, `sns.scatterplot()` returns a Matplotlib `Axes` object, stored in `ax`. The `set()` method applies a title and axis labels to that axes.

Using the returned Axes is a common pattern for customizing Seaborn plots. Figure-level functions return different objects, which will be explained in a later chapter.

## 7. Understanding the Main Visual Encodings

A visualization maps data values to visual properties. Understanding these mappings helps you read plots correctly.

| Visual property | What it can represent | Example |
|---|---|---|
| Horizontal position | Numerical or categorical value | Bill amount on the x-axis |
| Vertical position | Numerical or categorical value | Tip amount on the y-axis |
| Colour (`hue`) | Group or numerical level | Lunch vs dinner |
| Marker size (`size`) | Another variable | Party size |
| Marker style (`style`) | Category | Different marker shapes |
| Facet / panel | Subset of observations | Separate plot for each day |

Use visual encodings deliberately. Too many colours, marker sizes, and styles can make a chart difficult to interpret. Prefer a small number of meaningful encodings and label them clearly.

### 7.1 Position

Position is usually one of the most precise visual channels. It is useful for comparing numerical values and identifying relationships.

### 7.2 Colour

Colour can represent a category or a numerical range. For categories, use distinguishable colours. For continuous values, use a perceptually ordered colour map where appropriate.

### 7.3 Size

Size can encode an additional numerical variable. It should be used carefully because viewers may interpret marker area and diameter differently.

### 7.4 Shape

Marker shape can distinguish categories without relying only on colour. Too many categories can still make the legend difficult to read.

### 7.5 Facets

Facets create separate panels for subsets of the data. They are useful when one combined plot becomes crowded or when group-specific patterns need to be compared.

## 8. Other Important Plot Types: A Preview

The detailed study of these plot families comes in later chapters. This section introduces their purpose.

### 8.1 Histogram

A histogram groups numerical values into intervals called bins. Bar height represents the number of observations or another selected statistic in each bin.

```python
sns.histplot(data=tips, x="total_bill", bins=6)
plt.title("Distribution of Total Bill")
plt.xlabel("Total bill")
plt.ylabel("Frequency")
plt.show()
```

**Expected visual output**

![Total bill histogram](Seaborn_Chapter_01_Assets/04_total_bill_histogram.png)

Use a histogram to inspect distribution shape, concentration, spread, and possible skew. The chosen bin width affects the visible pattern.

### 8.2 Box plot

A box plot summarizes a numerical distribution using quartiles, a median, and whiskers.

```python
sns.boxplot(data=tips, x="time", y="tip")
plt.show()
```

It is useful for comparing distributions across categories. The whisker convention and treatment of points beyond the whiskers should be understood before interpreting them.

### 8.3 Bar plot and count plot

A bar plot commonly displays an estimated statistic, such as a mean, for each category. A count plot displays the number of observations in each category.

```python
sns.countplot(data=tips, x="time")
plt.show()
```

Use `countplot()` when the question is about category frequency. Do not confuse a count plot with a bar plot of an estimated numerical value.

### 8.4 Heatmap

A heatmap represents a matrix of values using colour. It is often used to display a correlation matrix.

```python
numeric = tips.select_dtypes(include="number")
correlation = numeric.corr()

sns.heatmap(correlation, annot=True, cmap="coolwarm", center=0)
plt.show()
```

Correlation describes association, not causation. Pearson correlation measures linear association and can miss nonlinear relationships.

## 9. Where Seaborn Is Used in Real-World AI Work

### 9.1 Exploratory Data Analysis

Before training a model, inspect:

- Distribution of numerical features.
- Frequency of categorical values.
- Relationships between features.
- Missing values and unusual observations.
- Differences between target classes.
- Potential data leakage and suspiciously predictive variables.

### 9.2 Machine Learning

Seaborn can help investigate:

- Feature distributions by target class.
- Correlations among numerical features.
- Differences between training and test data.
- Residual patterns in regression.
- False positives and false negatives when results are organized appropriately.
- Model performance across meaningful subgroups.

Seaborn does not calculate every model metric for you. Use appropriate Scikit-learn functions to compute metrics, then visualize the results.

### 9.3 Deep Learning

Seaborn can visualize values collected during neural-network training:

- Training and validation loss over epochs.
- Accuracy or other metrics over epochs.
- Comparisons across experiments.
- Distributions of prediction scores.
- Error patterns across classes.

Training logs must first be collected into arrays or a DataFrame. Seaborn visualizes those recorded values; it does not train the neural network.

## 10. Common Beginner Mistakes

1. **Confusing correlation with causation:** A visible relationship does not prove that one variable causes another.
2. **Ignoring data types:** A numeric-looking identifier may be a category, not a meaningful continuous measurement.
3. **Plotting before checking data quality:** Missing values, invalid values, and duplicate records can distort conclusions.
4. **Using the wrong plot:** A histogram, box plot, and scatter plot answer different questions.
5. **Overusing colour:** Too many categories can make a chart hard to read.
6. **Ignoring sample size:** A pattern based on a few observations may be unstable.
7. **Misreading bar plots:** A bar plot often shows an estimated statistic, commonly a mean, rather than raw category counts. Use a count plot when the question is about frequency.
8. **Forgetting uncertainty:** An estimated group difference should be interpreted with its uncertainty and sample size in mind.
9. **Assuming defaults are always appropriate:** Bin width, axis range, aggregation, and colour scales should suit the analytical question.
10. **Installing into the wrong environment:** Verify the Python interpreter used by your IDE or notebook.

## 11. Best Practices

- Start with a specific analytical question.
- Inspect the dataset before plotting.
- Choose a plot that matches the data types and question.
- Use readable titles, axis labels, and legends.
- Use colour consistently and meaningfully.
- Show units where relevant.
- Avoid unnecessary 3D effects and decorative clutter.
- Consider sample size and missing data.
- Do not hide important observations through arbitrary axis limits.
- Distinguish descriptive patterns from statistical evidence.
- Keep analysis code reproducible and record package versions.
- Use Matplotlib when you need fine-grained control beyond Seaborn's interface.

## 12. Chapter Summary

- Data visualization represents data graphically to support exploration, analysis, and communication.
- Seaborn is a high-level Python library for statistical data visualization, built on Matplotlib.
- Seaborn works naturally with Pandas DataFrames.
- NumPy supports numerical computation; Pandas handles tabular data; Matplotlib provides plotting infrastructure; Seaborn provides convenient statistical graphics.
- Seaborn and Matplotlib are complementary.
- The `sns` alias is the conventional import name.
- A virtual environment helps isolate project dependencies.
- `sns.load_dataset()` loads example datasets; online access may be required if the dataset is not cached.
- `sns.scatterplot()` can visualize the relationship between two variables.
- `hue`, `size`, and `style` can encode additional variables.
- Histograms, box plots, count plots, and heatmaps answer different analytical questions.
- A plot can reveal association, but association alone does not establish causation.

## 13. Review Questions

Answer these in your own words. Solutions are intentionally not included.

1. What is data visualization, and why is it useful when a dataset contains thousands of rows?
2. Define Seaborn and explain what makes it a high-level visualization library.
3. Why is Seaborn described as being built on top of Matplotlib?
4. Give three differences between Seaborn and Matplotlib.
5. Explain the responsibilities of NumPy, Pandas, Matplotlib, Seaborn, and Scikit-learn in a typical ML workflow.
6. What does `sns` represent in `import seaborn as sns`?
7. What does `sns.load_dataset("tips")` return?
8. What information is represented by the x-axis and y-axis in the first scatter plot?
9. What does the `hue` parameter do?
10. What does the `size` parameter encode in the example?
11. How can `style` add information to a scatter plot?
12. Why does a positive association between bill amount and tip amount not prove causation?
13. Why should you inspect data types and missing values before plotting?
14. When might Matplotlib be preferable to a Seaborn function?
15. What is the difference between a count plot and a bar plot?

## 14. Practical Exercises

Complete these exercises without looking for solutions. Use the local sample DataFrame from Section 6 or the full `tips` dataset.

### Beginner

1. Import Seaborn, Matplotlib, and Pandas using their conventional aliases.
2. Create or load a DataFrame named `tips`.
3. Display the first 10 rows.
4. Print the dataset shape and inspect its data types.
5. Create a scatter plot with `total_bill` on the x-axis and `tip` on the y-axis.
6. Add a descriptive title and clear axis labels.

### Intermediate

7. Recreate the scatter plot and use `hue` to distinguish lunch and dinner.
8. Explain the visible relationship between total bill and tip in two or three sentences.
9. Create another scatter plot using `size="size"` and describe what marker size represents.
10. Use `style="smoker"` and explain the extra information.
11. Create a histogram for `total_bill` and experiment with different bin counts.
12. Compare plots with and without a grouping variable. State what additional information the grouping provides.

### Advanced

13. Create a plot that encodes `time` using colour and `smoker` using marker style. Keep the legend readable.
14. Create a visualization for a clearly stated analytical question about the dataset. Explain why the selected plot is appropriate.
15. Identify one conclusion that the plot supports and one conclusion that cannot be justified from the plot alone.
16. Write a short, reproducible analysis script that loads the data, checks its basic structure, creates a plot, labels it, and displays it.

## 15. Mini-Project: First Statistical Exploration of Restaurant Tips

**Objective:** Perform a small, reproducible exploratory analysis of restaurant bills and tips using Seaborn.

**Dataset:** Seaborn's built-in `tips` dataset. If working offline, use the local illustrative dataset from Section 6 and identify it as a sample.

### Tasks

1. Load or construct the dataset and inspect its dimensions, columns, data types, and summary statistics.
2. Identify the numerical and categorical columns.
3. Formulate three questions that can be investigated with visualizations.
4. Select a suitable plot for each question.
5. Add informative titles, axis labels, and legends where appropriate.
6. Describe the patterns you observe without claiming causation.
7. Write a short conclusion that includes at least one limitation of the analysis.

### Deliverables

- A Python script or notebook.
- Three clearly labelled visualizations.
- A short written interpretation.
- A note describing data or interpretation limitations.

## 16. Further Reading

Use official documentation as the primary reference:

- Seaborn documentation: https://seaborn.pydata.org/
- Seaborn tutorial: https://seaborn.pydata.org/tutorial.html
- Seaborn API reference: https://seaborn.pydata.org/api.html
- Matplotlib documentation: https://matplotlib.org/stable/
- Pandas documentation: https://pandas.pydata.org/docs/
- NumPy documentation: https://numpy.org/doc/
- SciPy documentation: https://docs.scipy.org/doc/scipy/
- Scikit-learn documentation: https://scikit-learn.org/stable/
