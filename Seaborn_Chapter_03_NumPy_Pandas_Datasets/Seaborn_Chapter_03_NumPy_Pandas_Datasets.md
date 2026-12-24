# Chapter 3: Working with Datasets — NumPy, Pandas and Seaborn

## Chapter Promise

Learn how to prepare, inspect, transform, and connect data from NumPy and Pandas to Seaborn so that your visualizations are accurate, reproducible, and suitable for real-world Data Science and AI workflows.

## Learning Objectives

By the end of this chapter, you should be able to:

1.  Explain the types of data structures that Seaborn can visualize.
2.  Understand how NumPy arrays, Pandas Series, and Pandas DataFrames differ.
3.  Create Seaborn-ready datasets from NumPy arrays.
4.  Load, inspect, select, filter, and transform data with Pandas before visualization.
5.  Understand how Seaborn interprets DataFrame columns, indexes, and array inputs.
6.  Prepare long-form and wide-form data for different visualization tasks.
7.  Handle missing values, duplicates, incorrect data types, and invalid observations before plotting.
8.  Work with numerical and categorical variables appropriately.
9.  Use grouping, aggregation, reshaping, and feature engineering to prepare analytical datasets.
10. Build reliable visualization workflows using real and synthetic datasets.
11. Recognize data-preparation mistakes that can produce misleading visualizations.

## 1. Understanding the Data Pipeline

Seaborn is primarily a visualization library. In a typical Data Science workflow, data is loaded and prepared before it is passed to Seaborn.

A common pipeline is:

**Raw data → NumPy/Pandas processing → Data validation → Data transformation → Seaborn visualization → Interpretation**

Each stage has a distinct responsibility:

- **Raw data:** Data may come from CSV files, Excel files, databases, APIs, sensors, or machine-learning experiments.
- **NumPy processing:** Numerical arrays, vectorized calculations, mathematical transformations, and simulation.
- **Pandas processing:** Tabular data loading, cleaning, filtering, joining, grouping, and reshaping.
- **Data validation:** Check missing values, duplicates, data types, ranges, and invalid observations.
- **Data transformation:** Create the variables and table structure required by the analytical question.
- **Seaborn visualization:** Map prepared variables to positions, colours, marker sizes, styles, and statistical graphics.
- **Interpretation:** Explain patterns while considering uncertainty, sample size, and limitations.

The quality of a visualization depends heavily on the quality and structure of the data supplied to it. A technically correct plot can still communicate a wrong conclusion if the input data is incorrectly prepared.

## 2. Data Structures Used with Seaborn

Seaborn works with several Python data structures. The most common are NumPy arrays, Pandas Series, and Pandas DataFrames.

### 2.1 NumPy arrays

NumPy’s main data structure is the `ndarray`. It stores elements in a multidimensional array and supports efficient numerical computation.

``` python
import numpy as np

# One-dimensional array
ages = np.array([21, 25, 30, 35, 40])

# Two-dimensional array
measurements = np.array([
    [21, 45000],
    [25, 52000],
    [30, 61000],
    [35, 72000],
    [40, 85000]
])

print(ages)
print(measurements)
print(measurements.shape)
print(measurements.ndim)
print(measurements.dtype)
```

Important attributes:

- `shape` returns the dimensions of the array.
- `ndim` returns the number of dimensions.
- `dtype` identifies the element data type.
- `size` returns the total number of elements.

A NumPy array is useful for numerical computation, but it does not naturally provide named columns like a DataFrame.

### 2.2 Pandas Series

A Pandas Series is a one-dimensional labelled data structure.

``` python
import pandas as pd

ages = pd.Series([21, 25, 30, 35, 40], name="age")

print(ages)
print(ages.dtype)
print(ages.index)
```

A Series has: - Values. - An index. - A data type. - An optional name.

A Series can be passed directly to many Seaborn functions as a variable. However, a DataFrame is often more convenient when a plot uses multiple columns and semantic mappings.

### 2.3 Pandas DataFrame

A DataFrame is a two-dimensional labelled table. Each column can have a different data type.

``` python
df = pd.DataFrame({
    "age": [21, 25, 30, 35, 40],
    "salary": [45000, 52000, 61000, 72000, 85000],
    "department": ["IT", "HR", "IT", "Finance", "HR"]
})

print(df)
print(df.shape)
print(df.columns)
print(df.dtypes)
```

A DataFrame is especially useful with Seaborn because you can map variables by their column names.

``` python
import seaborn as sns
import matplotlib.pyplot as plt

sns.scatterplot(
    data=df,
    x="age",
    y="salary",
    hue="department"
)
plt.show()
```

### 2.4 NumPy array vs Series vs DataFrame

| Feature            | NumPy `ndarray`                       | Pandas Series         | Pandas DataFrame           |
|--------------------|---------------------------------------|-----------------------|----------------------------|
| Dimensions         | 1D, 2D, or higher                     | 1D                    | 2D                         |
| Labels             | No named row/column labels by default | Index labels          | Row and column labels      |
| Column names       | No                                    | One Series name       | Yes                        |
| Mixed column types | Usually one common array dtype        | One dtype per Series  | Different dtype per column |
| Main use           | Numerical computation                 | One labelled variable | Tabular data analysis      |
| Seaborn use        | Direct arrays or converted data       | Individual variables  | Named variable mapping     |

**Practical guideline:** Use NumPy for numerical computation, Pandas for tabular preparation, and DataFrames for most Seaborn workflows.

## 3. Creating Seaborn-Ready Data with NumPy

NumPy arrays can be passed to Seaborn directly or converted into a Pandas DataFrame.

### 3.1 Passing NumPy arrays directly

``` python
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

hours_studied = np.array([1, 2, 3, 4, 5, 6, 7, 8])
exam_scores = np.array([42, 48, 55, 61, 68, 74, 81, 88])

sns.scatterplot(
    x=hours_studied,
    y=exam_scores
)

plt.xlabel("Hours studied")
plt.ylabel("Exam score")
plt.title("Study Hours vs Exam Score")
plt.show()
```

Here, the x and y values are supplied as separate arrays. Their lengths must be compatible because each x value must correspond to a y value.

### 3.2 Converting NumPy arrays into a DataFrame

For a more descriptive and reusable workflow, create a DataFrame with named columns.

``` python
data = np.column_stack((hours_studied, exam_scores))

df = pd.DataFrame(
    data,
    columns=["hours_studied", "exam_score"]
)

print(df)
```

Now create the plot using column names:

``` python
sns.scatterplot(
    data=df,
    x="hours_studied",
    y="exam_score"
)
plt.show()
```

`np.column_stack()` combines one-dimensional arrays as columns. The resulting array is then used to construct a DataFrame.

**Important:** `column_stack()` requires compatible array lengths. Also, when arrays with different types are combined, NumPy may choose a common dtype. For mixed numerical and categorical data, constructing a DataFrame from a dictionary is generally clearer.

### 3.3 Creating a DataFrame from separate arrays

``` python
student_data = pd.DataFrame({
    "hours_studied": hours_studied,
    "exam_score": exam_scores
})

print(student_data)
```

This dictionary-based approach is often the most readable way to create a DataFrame from named variables.

## 4. Loading Datasets with Pandas and Seaborn

Data can be loaded from several sources. The appropriate loading function depends on the file format and data source.

### 4.1 Loading a CSV file

``` python
import pandas as pd

df = pd.read_csv("data.csv")

print(df.head())
```

Important `read_csv()` parameters:

| Parameter            | Purpose                             | Example                     |
|----------------------|-------------------------------------|-----------------------------|
| `filepath_or_buffer` | File path or supported input source | `"data.csv"`                |
| `sep`                | Field separator                     | `sep=","`                   |
| `header`             | Row used as column names            | `header=0`                  |
| `names`              | Explicit column names               | `names=["age", "salary"]`   |
| `index_col`          | Column used as the index            | `index_col="id"`            |
| `usecols`            | Columns to load                     | `usecols=["age", "salary"]` |
| `dtype`              | Specify column data types           | `dtype={"age": "int64"}`    |
| `parse_dates`        | Parse date columns                  | `parse_dates=["date"]`      |
| `na_values`          | Additional missing-value markers    | `na_values=["?", "NA"]`     |

Example:

``` python
df = pd.read_csv(
    "customers.csv",
    usecols=["CustomerId", "Age", "Balance", "Exited"],
    na_values=["?", "NA", "unknown"]
)
```

Only the selected columns are loaded, and the specified strings are treated as missing values.

### 4.2 Loading an Excel file

``` python
df = pd.read_excel("data.xlsx")
```

To load a particular worksheet:

``` python
df = pd.read_excel(
    "data.xlsx",
    sheet_name="Customers"
)
```

Pandas may require an additional Excel engine package depending on the file format and environment.

### 4.3 Loading a built-in Seaborn dataset

Seaborn provides example datasets for learning and demonstration.

``` python
import seaborn as sns

tips = sns.load_dataset("tips")

print(tips.head())
```

Other commonly used example datasets include:

- `penguins`
- `titanic`
- `iris`
- `diamonds`
- `flights`
- `exercise`
- `planets`

The available dataset collection can be inspected with:

``` python
print(sns.get_dataset_names())
```

**Important:** `load_dataset()` may need internet access to retrieve a dataset that is not already cached. For offline or production workflows, use a locally stored, version-controlled dataset instead of relying on an online example-data source.

### 4.4 Choosing a dataset for a visualization task

| Dataset    | Useful columns or structure           | Learning application                   |
|------------|---------------------------------------|----------------------------------------|
| `tips`     | Bills, tips, meal time, party size    | Relationships and categorical analysis |
| `penguins` | Species, bill measurements, body mass | Classification-oriented EDA            |
| `titanic`  | Survival, class, age, sex             | Binary classification EDA              |
| `iris`     | Species and flower measurements       | Multiclass classification EDA          |
| `flights`  | Year, month, passenger count          | Time and seasonal patterns             |
| `diamonds` | Price, carat, cut, colour             | Distribution and feature relationships |

## 5. Inspecting a Dataset Before Visualization

Never assume that a dataset is ready for plotting immediately after loading it. Inspect its structure and quality first.

For this section, use the `penguins` dataset:

``` python
penguins = sns.load_dataset("penguins")
```

### 5.1 Inspect the first and last rows

``` python
print(penguins.head())
print(penguins.tail())
```

- `head()` displays the first five rows by default.
- `tail()` displays the last five rows by default.

You can change the number of rows:

``` python
print(penguins.head(10))
```

### 5.2 Inspect dimensions and columns

``` python
print(penguins.shape)
print(penguins.columns.tolist())
```

`shape` returns a tuple containing the number of rows and columns.

### 5.3 Inspect data types

``` python
print(penguins.dtypes)
penguins.info()
```

Data types matter because Seaborn may interpret variables differently depending on whether they are numerical, categorical, or datetime values.

### 5.4 Generate descriptive statistics

``` python
print(penguins.describe())
print(penguins.describe(include="all"))
```

`describe()` provides summary statistics. For numerical variables, these commonly include count, mean, standard deviation, minimum, quartiles, and maximum.

`describe(include="all")` also includes summaries for non-numerical columns where applicable.

### 5.5 Count unique values

``` python
print(penguins.nunique())
```

For an individual categorical column:

``` python
print(penguins["species"].value_counts(dropna=False))
```

This helps identify category frequencies and unexpected values.

## 6. Selecting and Filtering Data with Pandas

Visualization often requires selecting only the relevant rows and columns.

### 6.1 Selecting one column

``` python
species = penguins["species"]
print(species.head())
```

This returns a Pandas Series.

### 6.2 Selecting multiple columns

``` python
selected = penguins[
    ["species", "bill_length_mm", "bill_depth_mm", "body_mass_g"]
]

print(selected.head())
```

This returns a DataFrame.

### 6.3 Filtering rows using a condition

``` python
large_penguins = penguins[
    penguins["body_mass_g"] > 4500
]

print(large_penguins.head())
```

Only rows satisfying the condition are retained.

### 6.4 Filtering with multiple conditions

``` python
filtered = penguins[
    (penguins["species"] == "Adelie") &
    (penguins["body_mass_g"] > 3500)
]
```

Use: - `&` for logical AND. - `|` for logical OR. - `~` for logical NOT.

Wrap each condition in parentheses when combining conditions.

### 6.5 Using `query()`

``` python
filtered = penguins.query(
    "species == 'Adelie' and body_mass_g > 3500"
)
```

`query()` can make some filtering expressions easier to read. For complex conditions or variable names with special characters, ordinary Boolean indexing may be clearer.

### 6.6 Visualizing filtered data

``` python
sns.scatterplot(
    data=filtered,
    x="bill_length_mm",
    y="body_mass_g",
    hue="sex"
)

plt.title("Bill Length vs Body Mass — Adelie Penguins")
plt.show()
```

Filtering changes which observations appear in the plot. Always state the filtering conditions in the title, caption, or accompanying explanation so the chart is not mistaken for a visualization of the full dataset.

## 7. Handling Missing Values Before Plotting

Missing data is common in real-world datasets. It can affect summaries, statistical estimates, and the number of observations displayed.

### 7.1 Detect missing values

``` python
print(penguins.isna().sum())
```

This returns the number of missing values in each column.

To calculate missing-value percentages:

``` python
missing_percentage = penguins.isna().mean() * 100

print(missing_percentage)
```

### 7.2 Remove rows containing missing values

``` python
clean_penguins = penguins.dropna()
```

To remove rows only when selected columns are missing:

``` python
clean_penguins = penguins.dropna(
    subset=["bill_length_mm", "body_mass_g"]
)
```

Removing rows reduces the sample size and can introduce bias if missingness is systematic. Do not use `dropna()` automatically without understanding why values are missing.

### 7.3 Fill missing numerical values

A simple example is median imputation:

``` python
penguins_filled = penguins.copy()

penguins_filled["bill_length_mm"] = (
    penguins_filled["bill_length_mm"].fillna(
        penguins_filled["bill_length_mm"].median()
    )
)
```

Median imputation can be more robust to extreme values than mean imputation, but it changes the distribution and may weaken relationships.

For machine-learning evaluation, learn preprocessing statistics from the training data only. Do not calculate imputation values using the full dataset before splitting, because that can cause data leakage.

### 7.4 Visualize missingness after handling it

``` python
sns.histplot(
    data=clean_penguins,
    x="bill_length_mm",
    bins=20
)
plt.title("Bill Length Distribution After Removing Missing Rows")
plt.show()
```

When reporting a visualization, mention how missing values were handled and how many observations remain.

## 8. Handling Duplicate Records and Invalid Values

Duplicate and invalid records can distort counts, distributions, and statistical estimates.

### 8.1 Detect duplicate rows

``` python
print(penguins.duplicated().sum())
```

### 8.2 Remove duplicate rows

``` python
penguins_unique = penguins.drop_duplicates()
```

Not every repeated row is necessarily an error. In repeated-measurement data, identical values may be legitimate observations. Understand the meaning of a row before deleting duplicates.

### 8.3 Check numerical ranges

``` python
print(penguins[[
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g"
]].describe())
```

Use domain knowledge to determine whether values are plausible. A value can be statistically unusual without being invalid.

### 8.4 Filter invalid values only when justified

For example, a negative body mass would be physically invalid:

``` python
valid_penguins = penguins[
    penguins["body_mass_g"].isna() |
    (penguins["body_mass_g"] > 0)
]
```

This condition preserves missing values while excluding non-positive recorded masses. Whether missing values should remain depends on the next analytical operation.

**Important distinction:** An outlier is an observation that is unusual relative to a distribution. An invalid value violates a data or domain constraint. Do not automatically delete outliers.

## 9. Working with Numerical and Categorical Variables

Seaborn’s behaviour depends partly on how variables are represented and interpreted.

### 9.1 Numerical variables

Numerical variables represent measurable quantities or counts.

Examples: - Age. - Salary. - Body mass. - Temperature. - Number of transactions.

Inspect numerical columns:

``` python
numeric_columns = penguins.select_dtypes(
    include="number"
)

print(numeric_columns.head())
```

### 9.2 Categorical variables

Categorical variables represent groups or labels.

Examples: - Species. - Gender. - Department. - Product category. - Contract type.

Inspect categorical columns:

``` python
categorical_columns = penguins.select_dtypes(
    include=["object", "category"]
)

print(categorical_columns.head())
```

Pandas may store category labels as `object` or `category`. A numeric column can also represent categories, such as a coded class label. Choose the representation based on meaning, not only on the stored dtype.

### 9.3 Convert a column to categorical dtype

``` python
penguins["species"] = penguins["species"].astype("category")
```

Categorical dtype can make the intended role of a variable explicit and can store category levels.

To inspect categories:

``` python
print(penguins["species"].cat.categories)
```

### 9.4 Set category order

For an ordinal variable, the category order may carry meaning.

``` python
penguins["species"] = pd.Categorical(
    penguins["species"],
    categories=["Adelie", "Chinstrap", "Gentoo"],
    ordered=True
)
```

For a real ordinal feature, define the order according to its actual meaning. Do not impose an arbitrary order on nominal categories.

### 9.5 Compare numerical and categorical variables

``` python
sns.boxplot(
    data=penguins,
    x="species",
    y="body_mass_g"
)
plt.title("Body Mass by Penguin Species")
plt.show()
```

The categorical variable defines the groups on the x-axis, while the numerical variable is summarized within each group.

## 10. Grouping and Aggregating Data with Pandas

Some visualizations use raw observations, while others use summaries calculated from groups.

### 10.1 Group by a categorical variable

``` python
species_summary = (
    penguins
    .groupby("species", observed=True)["body_mass_g"]
    .mean()
)

print(species_summary)
```

This calculates the mean body mass for each species.

### 10.2 Aggregate multiple statistics

``` python
species_summary = (
    penguins
    .groupby("species", observed=True)
    .agg(
        mean_mass=("body_mass_g", "mean"),
        median_mass=("body_mass_g", "median"),
        min_mass=("body_mass_g", "min"),
        max_mass=("body_mass_g", "max"),
        sample_count=("body_mass_g", "count")
    )
    .reset_index()
)

print(species_summary)
```

Named aggregation creates clearly named output columns. `reset_index()` converts the group labels from the index into a regular column.

### 10.3 Visualize an aggregated DataFrame

``` python
sns.barplot(
    data=species_summary,
    x="species",
    y="mean_mass"
)

plt.title("Mean Body Mass by Species")
plt.xlabel("Species")
plt.ylabel("Mean body mass (g)")
plt.show()
```

This plot visualizes the precomputed group means. Because the aggregation was performed in Pandas, Seaborn receives one summarized row per species.

Do not confuse this with plotting raw observations. Aggregating first removes within-group detail from the plotted dataset.

### 10.4 Raw data versus aggregated data

| Aspect       | Raw observations                                 | Aggregated data                 |
|--------------|--------------------------------------------------|---------------------------------|
| Rows         | Individual observations                          | Group summaries                 |
| Detail       | Preserves individual variation                   | Reduces detail                  |
| Useful for   | Distribution and observation-level relationships | Group comparisons and summaries |
| Example plot | Strip plot or scatter plot                       | Bar plot of group means         |
| Main risk    | Overplotting                                     | Hiding within-group variation   |

Choose the representation based on the question. A mean alone may conceal skewness, multimodality, or substantial variation within groups.

## 11. Reshaping Data for Seaborn

Real-world datasets are not always stored in the structure that makes a plot easiest to create. Pandas provides reshaping operations such as `melt()` and `pivot()`.

### 11.1 Wide-form example

``` python
wide_data = pd.DataFrame({
    "student": ["Asha", "Ravi", "Neha"],
    "maths": [82, 75, 91],
    "science": [88, 91, 85],
    "english": [79, 80, 89]
})

print(wide_data)
```

Here, each subject occupies a separate column.

### 11.2 Convert wide form to long form with `melt()`

``` python
long_data = wide_data.melt(
    id_vars="student",
    var_name="subject",
    value_name="score"
)

print(long_data)
```

Parameter meanings:

- `id_vars`: columns that identify or describe each observation and should remain as columns.
- `var_name`: name of the column that stores the former measurement-column names.
- `value_name`: name of the column that stores the measurement values.

### 11.3 Visualize the long-form dataset

``` python
sns.barplot(
    data=long_data,
    x="subject",
    y="score",
    hue="student"
)

plt.title("Student Scores by Subject")
plt.ylabel("Score")
plt.show()
```

Long-form data makes it straightforward to map subject to x, score to y, and student to hue.

### 11.4 Convert long form to wide form with `pivot()`

``` python
wide_again = long_data.pivot(
    index="student",
    columns="subject",
    values="score"
)

print(wide_again)
```

`pivot()` reshapes data but requires each index-column combination to identify a single value. If duplicate combinations exist, use `pivot_table()` with an appropriate aggregation function.

### 11.5 Use `pivot_table()` when aggregation is needed

``` python
pivoted = long_data.pivot_table(
    index="student",
    columns="subject",
    values="score",
    aggfunc="mean"
)

print(pivoted)
```

`pivot_table()` can aggregate duplicate combinations. The aggregation function must match the meaning of the data.

## 12. Working with Indexes and Alignment

Pandas aligns Series by index labels in many operations. This behaviour is powerful but can cause unexpected results if indexes do not represent matching observations.

### 12.1 Inspect the index

``` python
print(penguins.index)
```

### 12.2 Reset the index

``` python
reset_penguins = penguins.reset_index(drop=True)
```

`drop=True` prevents the old index from being added as a new column.

### 12.3 Why index alignment matters

Consider two Series with different indexes:

``` python
a = pd.Series([10, 20, 30], index=[0, 1, 2])
b = pd.Series([100, 200, 300], index=[1, 2, 3])

combined = pd.DataFrame({
    "a": a,
    "b": b
})

print(combined)
```

Pandas aligns values using index labels, not merely their physical positions. The resulting DataFrame contains missing values where an index label is absent from one Series.

If the values are intended to correspond by position, reset or construct the data carefully. Never reset indexes blindly when labels represent meaningful identifiers.

## 13. Datetime Data and Time-Series Preparation

Time-based data is common in monitoring, finance, IoT, and model-training logs. Convert date strings to datetime values before using time-aware plots.

### 13.1 Create a sample time-series DataFrame

``` python
dates = pd.date_range(
    start="2025-01-01",
    periods=10,
    freq="D"
)

sales = [120, 135, 128, 150, 160, 155, 172, 180, 176, 195]

sales_df = pd.DataFrame({
    "date": dates,
    "sales": sales
})

print(sales_df)
```

### 13.2 Parse dates from a CSV file

``` python
sales_df = pd.read_csv(
    "sales.csv",
    parse_dates=["date"]
)
```

If a date column was loaded as text:

``` python
sales_df["date"] = pd.to_datetime(
    sales_df["date"],
    errors="coerce"
)
```

`errors="coerce"` converts invalid date values to `NaT`, which should then be inspected and handled.

### 13.3 Create a time-series line plot

``` python
sns.lineplot(
    data=sales_df,
    x="date",
    y="sales",
    marker="o"
)

plt.title("Daily Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

For time-series data, check that observations are correctly ordered and that duplicate timestamps, missing periods, and aggregation rules are handled appropriately.

## 14. Preparing Machine Learning Datasets for Visualization

Seaborn is frequently used during EDA and model analysis. A machine-learning dataset often contains feature columns and a target column.

### 14.1 Example: Customer churn-style data

``` python
customers = pd.DataFrame({
    "age": [22, 35, 46, 29, 51, 41, 33, 27],
    "monthly_charges": [45, 80, 95, 55, 110, 88, 65, 50],
    "tenure": [2, 24, 48, 8, 60, 36, 18, 5],
    "contract": [
        "Month-to-month", "One year", "Two year", "Month-to-month",
        "Two year", "One year", "One year", "Month-to-month"
    ],
    "exited": [1, 0, 0, 1, 0, 0, 0, 1]
})
```

Here: - `age`, `monthly_charges`, and `tenure` are numerical features. - `contract` is a categorical feature. - `exited` is a binary target, where 1 indicates the positive class in this example.

### 14.2 Compare a numerical feature across target classes

``` python
sns.boxplot(
    data=customers,
    x="exited",
    y="monthly_charges"
)

plt.title("Monthly Charges by Customer Exit Status")
plt.xlabel("Exited (0 = No, 1 = Yes)")
plt.ylabel("Monthly charges")
plt.show()
```

This plot compares the distribution of monthly charges across the two target classes.

### 14.3 Compare category counts by target

``` python
sns.countplot(
    data=customers,
    x="contract",
    hue="exited"
)

plt.title("Customer Exit Counts by Contract Type")
plt.xticks(rotation=20)
plt.show()
```

This shows counts for each contract and exit-status combination. If group sizes differ substantially, compare proportions as well as raw counts.

### 14.4 Check class balance

``` python
print(customers["exited"].value_counts())
print(customers["exited"].value_counts(normalize=True))
```

Class balance matters because a large class can dominate raw counts. For imbalanced classification, visualizing proportions or normalized rates can be more informative than counts alone.

### 14.5 Avoid data leakage during visualization and preprocessing

For predictive modelling: - Split data before fitting preprocessing transformations. - Calculate imputation values, scaling parameters, and feature-selection decisions from training data only. - Do not use the target to create features that would be unavailable at prediction time. - Keep exploratory analysis separate from decisions that use information from the test set. - Document any exclusions and transformations.

Exploratory visualization can use the available dataset to understand its structure, but model-selection decisions based on test-set performance can compromise an unbiased final evaluation.

## 15. A Reusable Data-Preparation Workflow

The following example demonstrates a compact workflow that can be adapted to many datasets.

``` python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load data
df = sns.load_dataset("penguins")

# 2. Inspect structure
print(df.shape)
print(df.dtypes)
print(df.isna().sum())

# 3. Select relevant columns
plot_data = df[
    ["species", "bill_length_mm", "body_mass_g"]
].copy()

# 4. Remove rows missing required plotting variables
plot_data = plot_data.dropna(
    subset=["species", "bill_length_mm", "body_mass_g"]
)

# 5. Validate remaining data
print(plot_data.shape)
print(plot_data.describe(include="all"))

# 6. Create a visualization
sns.scatterplot(
    data=plot_data,
    x="bill_length_mm",
    y="body_mass_g",
    hue="species"
)

plt.title("Bill Length vs Body Mass by Species")
plt.xlabel("Bill length (mm)")
plt.ylabel("Body mass (g)")
plt.tight_layout()
plt.show()
```

This workflow is intentionally explicit. It preserves the original dataset, creates a separate plotting DataFrame, removes rows missing the variables required for this plot, and reports the resulting data structure.

For a production pipeline, data validation should also include schema checks, allowed-value checks, domain constraints, and reproducible preprocessing rules.

## 16. Common Data-Preparation Mistakes

| Mistake                                           | Why it is a problem                                         | Better approach                                         |
|---------------------------------------------------|-------------------------------------------------------------|---------------------------------------------------------|
| Plotting before inspecting data                   | Invalid values and missingness may go unnoticed             | Inspect shape, dtypes, summaries, and missing values    |
| Mixing unrelated arrays                           | x and y observations may not correspond                     | Verify lengths and observation order                    |
| Ignoring Pandas index alignment                   | Values may align by labels rather than position             | Check indexes and intended row correspondence           |
| Treating numeric codes as continuous              | Category labels may be interpreted as quantities            | Use categorical dtype or explicit categorical mappings  |
| Converting all columns to strings                 | Numerical analysis and continuous mappings become difficult | Convert only columns whose meaning is categorical       |
| Removing all missing rows automatically           | Sample size and representativeness may change               | Investigate missingness and choose a justified strategy |
| Deleting every outlier                            | Valid extreme observations may be lost                      | Distinguish unusual values from invalid records         |
| Aggregating too early                             | Individual variation becomes unavailable                    | Keep raw data when distribution matters                 |
| Using counts when rates are needed                | Unequal group sizes can mislead                             | Compare normalized proportions or rates                 |
| Reshaping without understanding rows              | Observations may be duplicated or misrepresented            | Define what one row represents before reshaping         |
| Preprocessing before train/test split             | Can cause data leakage                                      | Fit preprocessing on training data only                 |
| Relying on an online sample dataset in production | Data availability and versions may change                   | Store and version the required dataset locally          |

## 17. Best Practices

1.  Understand what one row represents before selecting or reshaping data.
2.  Use NumPy for numerical operations and Pandas for structured data preparation.
3.  Prefer named DataFrame columns for multi-variable Seaborn plots.
4.  Inspect data types, ranges, missing values, duplicates, and category frequencies.
5.  Keep an untouched copy of the original data when applying transformations.
6.  Use `.copy()` when creating a DataFrame that will be modified independently.
7.  Use long-form data when explicit variable mappings improve clarity.
8.  Preserve meaningful identifiers and indexes.
9.  Use category ordering only when the order has a real interpretation.
10. Distinguish raw observations from pre-aggregated summaries.
11. Report sample sizes and missing-data handling when they affect interpretation.
12. Use domain knowledge to validate numerical ranges.
13. Avoid data leakage in Machine Learning workflows.
14. Keep data preparation reproducible and document each transformation.
15. Check the final plotting DataFrame before creating the visualization.

## 18. Chapter Summary

- Seaborn can work with NumPy arrays, Pandas Series, and Pandas DataFrames.
- NumPy provides efficient numerical arrays, while Pandas provides labelled tabular structures.
- DataFrames are particularly convenient for Seaborn because variables can be mapped by column names.
- Data can be loaded using Pandas readers or Seaborn’s example-dataset loader.
- Dataset inspection should include dimensions, columns, data types, summaries, unique values, and missing-value counts.
- Pandas selection and filtering help isolate the observations and variables relevant to a visualization.
- Missing values, duplicates, invalid values, and outliers require different treatment.
- Numerical and categorical variables should be represented according to their meaning.
- Grouping and aggregation create summary datasets, but can hide individual variation.
- `melt()` converts wide-form data to long-form data, while `pivot()` and `pivot_table()` reshape in the opposite direction.
- Pandas aligns Series by index labels, so index handling matters when combining data.
- Datetime values should be parsed and ordered correctly for time-series visualization.
- Machine-learning visualizations should respect class balance and avoid data leakage.
- Reliable visualizations begin with correct, well-documented data preparation.

## 19. Review Questions

Answer in your own words. Solutions are intentionally not included.

1.  What is the difference between a NumPy `ndarray`, a Pandas Series, and a Pandas DataFrame?
2.  Why are DataFrames especially convenient for Seaborn?
3.  How can you create a DataFrame from two NumPy arrays?
4.  What is the difference between `read_csv()` and `sns.load_dataset()`?
5.  Why should you inspect data types before plotting?
6.  What information do `shape`, `dtypes`, `describe()`, and `nunique()` provide?
7.  How do you select one column and multiple columns from a DataFrame?
8.  Explain how to combine two filtering conditions with Pandas.
9.  What are the risks of removing every row containing a missing value?
10. Explain the difference between an outlier and an invalid observation.
11. Why might a numeric column need to be converted to categorical dtype?
12. What does `groupby()` do?
13. What is the difference between raw observations and aggregated data?
14. Explain the purpose of `melt()`, `pivot()`, and `pivot_table()`.
15. Why can Pandas index alignment introduce missing values when combining Series?
16. Why should date columns be parsed as datetime values?
17. Why should class proportions sometimes be visualized instead of raw counts?
18. What is data leakage, and how can preprocessing cause it?
19. Why should the original DataFrame be preserved before applying transformations?
20. Describe a reproducible workflow for preparing a dataset for Seaborn.

## 20. Practical Exercises

Use the `penguins` dataset, the `tips` dataset, or a clearly documented synthetic dataset. Do not use solutions; implement the tasks independently.

### Beginner

1.  Create a NumPy array containing at least 10 numerical values and inspect its `shape`, `ndim`, `size`, and `dtype`.
2.  Convert the array into a Pandas Series and inspect its index and name.
3.  Create a DataFrame from at least three arrays with meaningful column names.
4.  Load the `penguins` dataset and inspect its first five rows, shape, columns, data types, and numerical summary.
5.  Identify numerical and categorical columns in the dataset.
6.  Create a scatter plot using two numerical columns from the DataFrame.
7.  Use `hue` to distinguish a categorical variable.

### Intermediate

8.  Filter the `penguins` dataset to one species and create a scatter plot for two numerical measurements.
9.  Calculate missing-value counts and percentages for every column.
10. Create a cleaned plotting DataFrame using a justified missing-value strategy. Report how many rows remain.
11. Convert a numeric-looking category code into a categorical variable and visualize it as a group.
12. Group the dataset by species and calculate the mean, median, minimum, maximum, and count for body mass.
13. Visualize the aggregated result and explain what information is no longer visible compared with raw observations.
14. Create a wide-form student-score DataFrame, convert it to long form with `melt()`, and visualize the result.
15. Create a date column with `pd.to_datetime()` and produce a line plot from time-series data.

### Advanced

16. Create a synthetic dataset with NumPy using at least three numerical variables and one categorical variable. Convert it into a DataFrame and visualize two numerical variables using `hue`.
17. Create two Pandas Series with different indexes, combine them into a DataFrame, and explain the alignment behaviour.
18. Build a data-validation routine that checks required columns, missing values, duplicates, data types, and valid numerical ranges.
19. Create a categorical comparison in which you show both raw counts and normalized proportions. Explain why the two views may lead to different interpretations.
20. Prepare a machine-learning-style dataset with a binary target. Compare numerical feature distributions and category frequencies across target classes without using test-set information to tune a model.
21. Create a reusable function that accepts a DataFrame and selected x, y, and hue columns, validates the requested columns, and creates a labelled Seaborn scatter plot.
22. Write a short report documenting the original data, transformations, rows removed, variables used, visual findings, and limitations.

## 21. Mini-Project: End-to-End Dataset Preparation and Visualization

**Objective:** Build a reproducible data-preparation and visualization workflow that starts with raw data and ends with interpretable Seaborn graphics.

**Dataset:** Use the `penguins` dataset for the main project. You may additionally use `tips` or a dataset of your choice for an extension.

### Tasks

1.  Load the dataset and record its source.
2.  Inspect the number of rows, columns, data types, and summary statistics.
3.  Identify numerical, categorical, and any date-related variables.
4.  Investigate missing values, duplicates, unusual values, and category frequencies.
5.  Create a separate cleaned DataFrame and document every transformation.
6.  Select at least three analytical questions.
7.  Prepare any required long-form, wide-form, or aggregated datasets.
8.  Create at least five visualizations using suitable Seaborn function families.
9.  Include at least one visualization using `hue`.
10. Include at least one categorical comparison and one numerical relationship plot.
11. Explain the interpretation and limitations of each visualization.
12. Summarize how data preparation changed the number of usable observations and the resulting analysis.

### Deliverables

- A reproducible Python notebook or script.
- A data-inspection and validation section.
- A documented data-cleaning workflow.
- At least five labelled Seaborn visualizations.
- A short interpretation for each visualization.
- A final findings and limitations section.

### Evaluation Criteria

| Criterion          | What good work demonstrates                                 |
|--------------------|-------------------------------------------------------------|
| Data understanding | Correct identification of variables and row meaning         |
| Data quality       | Missing values, duplicates, and invalid values investigated |
| Transformation     | Correct filtering, aggregation, and reshaping               |
| Visualization      | Plot types match the analytical questions                   |
| Interpretation     | Conclusions are supported by the plotted data               |
| Reproducibility    | Code runs from a documented starting point                  |
| Communication      | Labels, titles, and findings are clear                      |

## 22. Further Reading

- NumPy documentation: https://numpy.org/doc/
- NumPy array fundamentals: https://numpy.org/doc/stable/user/basics.html
- Pandas documentation: https://pandas.pydata.org/docs/
- Pandas `read_csv()`: https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
- Pandas `melt()`: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.melt.html
- Pandas `pivot()`: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pivot.html
- Pandas `pivot_table()`: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pivot_table.html
- Seaborn dataset loading: https://seaborn.pydata.org/generated/seaborn.load_dataset.html
- Seaborn tutorial: https://seaborn.pydata.org/tutorial.html

---

## 23. Expected Outputs and Visual References

This section supplements the code examples above with concrete output references. Text output is deterministic when the input data is fixed. Outputs from `sns.load_dataset()` can depend on the dataset release and installed library versions.

### 23.1 NumPy array output

For the NumPy example in Section 2.1, the expected values are:

```text
[21 25 30 35 40]
[[   21 45000]
 [   25 52000]
 [   30 61000]
 [   35 72000]
 [   40 85000]]
(5, 2)
2
int64
```

The dtype label can vary by platform (for example, `int32` or `int64`).

### 23.2 NumPy-to-DataFrame scatter plot

![Study hours versus exam score](Seaborn_Chapter_03_Assets/01_numpy_scatter.png)

- **X-axis:** Hours studied.
- **Y-axis:** Exam score.
- **Marks:** Each point is one observation.
- **Interpretation:** The illustrative observations show a positive association. This does not prove causation.

### 23.3 Group comparison plot

![Illustrative body mass by penguin species](Seaborn_Chapter_03_Assets/02_penguin_boxplot.png)

This chart uses locally generated illustrative data so the image is available offline. It demonstrates how a boxplot compares medians, interquartile ranges, and spread across categories. It is not a plot of the official Seaborn penguins dataset.

### 23.4 Long-form data visualization

![Student scores by subject](Seaborn_Chapter_03_Assets/03_long_form_scores.png)

- **X-axis:** Subject.
- **Y-axis:** Score.
- **Lines/markers:** One series per student.
- **Legend:** Identifies Asha, Ravi, and Neha.

### 23.5 Time-series visualization

![Daily sales](Seaborn_Chapter_03_Assets/04_daily_sales.png)

The markers represent daily observations. The connecting line makes the overall direction and day-to-day changes visible.

### 23.6 Target-group comparison

![Monthly charges by customer exit status](Seaborn_Chapter_03_Assets/05_customer_target_boxplot.png)

The chart compares monthly-charge distributions for the two target classes in the small illustrative customer dataset. Do not draw business conclusions from such a small synthetic sample.

### 23.7 Reproducibility note

- Set a random seed when generating synthetic data, for example `np.random.default_rng(42)`.
- Record the dataset source and version.
- Record the Python, NumPy, Pandas, Seaborn, and Matplotlib versions when exact reproduction matters.
- For `sns.load_dataset()`, use a local saved copy if the exercise must work offline.
- Minor differences in default styling, dtype labels, and statistical output may occur across library versions.

