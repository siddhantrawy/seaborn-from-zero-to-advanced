# Chapter 6: Distribution Visualization

## Chapter promise

Learn to analyze one numerical variable at a time using histograms, kernel density estimates, empirical cumulative distribution functions, rug plots, and figure-level distribution grids. Understand the probability concepts behind these plots, control their statistical normalization, and make defensible distribution comparisons.

## Learning Objectives

After completing this chapter, you will be able to:

1. Distinguish a probability mass function (PMF), probability density function (PDF), cumulative distribution function (CDF), and empirical CDF (ECDF).
2. Create and interpret histograms using `histplot()`.
3. Control bins, bin width, bin boundaries, and histogram normalization.
4. Distinguish `count`, `frequency`, `probability`, `percent`, and `density`.
5. Explain Kernel Density Estimation (KDE), kernels, and bandwidth.
6. Diagnose over-smoothing, under-smoothing, and boundary bias.
7. Create and interpret ECDF plots using `ecdfplot()`.
8. Use rug plots to display individual observations.
9. Compare univariate distributions across categories using `hue`.
10. Use `displot()` for figure-level distribution visualization and faceting.
11. Select a plot based on data type, sample size, and analytical question.
12. Apply distribution analysis to EDA, data quality checks, and ML preprocessing.

---

## 1. Scope: What Is a Distribution?

A **univariate distribution** describes the behavior of a single variable. It summarizes which values occur, how frequently or densely they occur, and how probability is allocated across the variable's range.

Typical questions include:

- Where are observations concentrated?
- What values are common or rare?
- Is the distribution symmetric or skewed?
- Does it have one peak or several peaks?
- How heavy are its tails?
- What proportion of observations is at or below a threshold?
- Do two groups have different distributions of the same feature?

Distribution analysis is a foundation of exploratory data analysis (EDA). It helps identify skewness, unusual values, invalid ranges, discretization, possible subpopulations, and feature-scale issues.

### 1.1 Univariate versus later topics

This chapter is strictly about **one variable at a time**. `hue` is used only to compare separate univariate distributions across groups.

| Analysis                |              Variables | Example question                            |
| ----------------------- | ---------------------: | ------------------------------------------- |
| Univariate distribution |                      1 | How is customer age distributed?            |
| Bivariate distribution  |                      2 | How are age and income jointly distributed? |
| Relationship analysis   |              2 or more | Does income tend to increase with age?      |
| Categorical comparison  | Category + measurement | Does spending differ across segments?       |

The latter topics are covered in later chapters and are not developed here.

---

## 2. Probability Foundations for Distribution Plots

### 2.1 Discrete random variables: PMF

For a discrete random variable \(X\), the probability mass function is:

$$
p_X(x) = P(X = x)
$$

A PMF assigns probability to individual values and satisfies:

$$
p_X(x) \geq 0
\qquad\text{and}\qquad
\sum_x p_X(x) = 1
$$

Example: the number of children in a household is discrete. The probability of exactly two children is meaningful.

### 2.2 Continuous random variables: PDF

For a continuous random variable \(X\), a probability density function \(f_X(x)\) describes probability density, not point probability.

For an interval \([a,b]\):

$$
P(a \leq X \leq b) = \int_a^b f_X(x)\,dx
$$

A valid PDF satisfies:

$$
f_X(x) \geq 0
\qquad\text{and}\qquad
\int_{-\infty}^{\infty} f_X(x)\,dx = 1
$$

For a continuous variable, \(P(X=x)=0\). Probability is represented by area over an interval.

### 2.3 Cumulative distribution function: CDF

The CDF is defined for discrete and continuous random variables:

$$
F_X(x) = P(X \leq x)
$$

Its values lie between 0 and 1, and it never decreases as \(x\) increases. If \(F_X(50)=0.80\), then 80% of the probability lies at or below 50.

### 2.4 Empirical CDF: ECDF

Given observations \(x_1,\ldots,x_n\), the empirical CDF is:

$$
\widehat{F}_n(x)
=
\frac{1}{n}
\sum_{i=1}^{n}
\mathbb{1}(x_i \leq x)
$$

Here, \(\mathbb{1}(\cdot)\) is an indicator function: it equals 1 when the condition is true and 0 otherwise. The ECDF is a step function and requires neither histogram bins nor KDE bandwidth.

### 2.5 Which mathematical object does each plot represent?

| Plot | Main representation | Interpretation |
|---|---|---|
| Histogram | Binned count, frequency, probability, or density | Approximate distribution using intervals |
| KDE | Estimated PDF | Smoothed density estimate |
| ECDF | Empirical CDF | Observed cumulative proportion |
| Rug plot | Raw sample locations | Where individual observations occur |

---

## 3. Prepare the Environment and Dataset

The examples use Seaborn's built-in `tips` dataset. The visual assets bundled with this chapter use a deterministic synthetic dataset, so the images are available offline and do not depend on Seaborn's online dataset repository.

```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid", context="notebook")

tips = sns.load_dataset("tips")

print(tips.head())
print(tips["total_bill"].describe())
```

**Expected output:** The first statement displays sample records. The second prints count, mean, standard deviation, minimum, quartiles, and maximum. Exact values depend on the dataset version. If the dataset cannot be downloaded in an offline environment, use a local CSV with equivalent numeric and categorical columns.

### 3.1 Validate a feature before plotting

```python
column = "total_bill"

print("Data type:", tips[column].dtype)
print("Missing values:", tips[column].isna().sum())
print("Unique values:", tips[column].nunique())
print(tips[column].describe())
```

Check that the feature is numeric, inspect missing values, and verify domain constraints. A plot cannot correct invalid data.

### 3.2 Handle missing values deliberately

```python
bill = tips["total_bill"].dropna()

print("Original rows:", len(tips))
print("Non-missing bills:", len(bill))
print("Missing bills:", tips["total_bill"].isna().sum())
```

Seaborn generally omits missing values for the variable being plotted, but the analysis should make handling explicit. Do not silently impute a feature merely to make a plot.

---

## 4. Histograms with `histplot()`

A histogram divides the numerical axis into intervals called **bins**. Each bar summarizes observations falling within one interval.

### 4.1 Basic histogram

```python
plt.figure(figsize=(9, 5))

sns.histplot(
    data=tips,
    x="total_bill",
    bins=20
)

plt.title("Distribution of Total Bill")
plt.xlabel("Total bill (USD)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
```

**Interpretation:** The x-axis contains bill intervals. The y-axis shows how many observations fall into each interval.

### 4.2 Bins, bin width, and bin edges

- `bins` controls the number of bins or explicit bin boundaries.
- `binwidth` controls the width of each bin.
- `binrange` restricts the range used to define bins.
- Values outside the binning range are not represented in the displayed bins.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, width in zip(axes, [2, 5, 10]):
    sns.histplot(data=tips, x="total_bill", binwidth=width, ax=ax)
    ax.set_title(f"Bin width = {width}")
    ax.set_xlabel("Total bill (USD)")

plt.tight_layout()
plt.show()
```

![Histogram comparison with different bin widths](Seaborn_Chapter_06_Assets_Revised/histogram_binwidth_comparison.png)

A small bin width reveals fine detail but can look noisy. A large bin width smooths the display but can hide structure. A histogram's apparent shape depends partly on bin choice.

### 4.3 Histogram statistics: count, frequency, probability, percent, density

The `stat` parameter changes the vertical quantity.

| `stat` | Meaning | Typical interpretation |
|---|---|---|
| `"count"` | Number of observations in each bin | Raw sample count |
| `"frequency"` | Count divided by bin width | Count per unit on the x-axis |
| `"probability"` | Bin count divided by total count | Fraction of observations in each bin |
| `"percent"` | Probability multiplied by 100 | Percentage in each bin |
| `"density"` | Density scaled so total histogram area is 1 | Approximation of a PDF |

For equal-width bins of width \(h\), with count \(c_j\) and total sample size \(n\):

**Probability height**

$$
p_j = \frac{c_j}{n}
$$

**Density height**

$$
d_j = \frac{c_j}{n h}
$$

The total area of a density histogram is approximately 1:

$$
\sum_j d_j h = 1
$$

For unequal-width bins, bar area—not bar height alone—represents probability mass.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, stat, title in zip(
    axes,
    ["count", "probability", "density"],
    ["Count", "Probability", "Density"]
):
    sns.histplot(data=tips, x="total_bill", bins=22, stat=stat, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Total bill (USD)")

plt.tight_layout()
plt.show()
```

![Histogram normalization comparison](Seaborn_Chapter_06_Assets_Revised/histogram_normalization.png)

Use `count` when the number of records matters. Use `probability` or `percent` to compare bin proportions. Use `density` when comparing a histogram to a PDF or KDE.

### 4.4 Cumulative histogram

```python
sns.histplot(
    data=tips,
    x="total_bill",
    bins=20,
    cumulative=True,
    stat="count"
)

plt.title("Cumulative Count of Total Bill")
plt.xlabel("Total bill (USD)")
plt.ylabel("Cumulative count")
plt.show()
```

For a cumulative probability display, use a normalized statistic such as `stat="probability"`. The final cumulative value should reach 1 (or 100 for percent).

### 4.5 Discrete data and `discrete=True`

For integer-valued measurements with meaningful integer support, consider discrete binning:

```python
sns.histplot(data=tips, x="size", discrete=True)
plt.title("Party Size Distribution")
plt.xlabel("Party size")
plt.ylabel("Count")
plt.show()
```

Do not use continuous-looking binning automatically for count variables. Conversely, do not force continuous measurements into integer bins without a reason.

---

## 5. Kernel Density Estimation (KDE) with `kdeplot()`

A Kernel Density Estimate is a smooth estimate of a continuous probability density function.

### 5.1 KDE intuition and estimator

KDE places a smooth kernel around each observation and adds the contributions. A common one-dimensional estimator is:

$$
\widehat{f}_h(x)
=
\frac{1}{n h}
\sum_{i=1}^{n}
K\left(\frac{x-x_i}{h}\right)
$$

Where \(n\) is the number of observations, \(x_i\) is an observed value, \(K\) is the kernel function, and \(h\) is the bandwidth.

A common Gaussian kernel is:

$$
K(u)
=
\frac{1}{\sqrt{2\pi}}
\exp\left(-\frac{u^2}{2}\right)
$$

The bandwidth usually has a larger practical effect on visual smoothness than the exact kernel choice.

### 5.2 Basic KDE

```python
sns.kdeplot(data=tips, x="total_bill")

plt.title("KDE of Total Bill")
plt.xlabel("Total bill (USD)")
plt.ylabel("Density")
plt.show()
```

The curve estimates where observations are concentrated. Its area over the full support is approximately 1 for a normalized density estimate.

### 5.3 Histogram and KDE together

```python
sns.histplot(
    data=tips,
    x="total_bill",
    stat="density",
    bins=25,
    kde=True
)

plt.title("Histogram with KDE")
plt.xlabel("Total bill (USD)")
plt.ylabel("Density")
plt.show()
```

The histogram and KDE must use compatible vertical scales. `stat="density"` makes the histogram area comparable to a normalized density curve.

### 5.4 Understand bandwidth

- **Too small:** the curve follows local fluctuations and may show spurious peaks.
- **Too large:** the curve hides genuine structure and may merge separate modes.
- **Reasonable:** the curve reveals broad shape without treating every local fluctuation as meaningful.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, adjustment in zip(axes, [0.5, 1, 2]):
    sns.kdeplot(
        data=tips,
        x="total_bill",
        bw_adjust=adjustment,
        fill=True,
        cut=0,
        ax=ax
    )
    ax.set_title(f"bw_adjust = {adjustment}")
    ax.set_xlabel("Total bill (USD)")

plt.tight_layout()
plt.show()
```

![KDE bandwidth comparison](Seaborn_Chapter_06_Assets_Revised/kde_bandwidth_comparison.png)

`bw_adjust` multiplies the automatically selected bandwidth. It is not a bandwidth value expressed directly in the feature's units.

### 5.5 KDE parameters

| Parameter | Purpose |
|---|---|
| `bw_method` | Method or value used to select bandwidth |
| `bw_adjust` | Multiplier applied to the selected bandwidth |
| `cut` | How far the curve extends beyond observed extremes |
| `clip` | Restricts the range where density is evaluated |
| `cumulative` | Estimates a cumulative density |
| `fill` | Fills the area under the curve |
| `hue` | Separates groups by category |
| `common_norm` | Controls normalization across groups |
| `common_grid` | Uses a common evaluation grid for group estimates |
| `multiple` | Controls how multiple group densities are drawn |

### 5.6 Boundary bias and invalid support

A KDE can extend beyond the observed minimum and maximum. For a variable that cannot be negative, it may display density below zero near the boundary.

```python
sns.kdeplot(data=tips, x="total_bill", cut=0)
plt.title("KDE Restricted to Observed Range")
plt.show()
```

`cut=0` stops evaluation outside the observed range; it does **not** fully correct boundary bias. For strongly bounded variables, consider a transformation, a boundary-aware estimator, or an ECDF/histogram.

### 5.7 When KDE is unsuitable

Avoid relying on KDE when the variable is discrete or has few unique values, the sample is very small, boundaries matter, or the bandwidth changes the apparent conclusion substantially.

---

## 6. Empirical Cumulative Distribution with `ecdfplot()`

An ECDF shows the proportion of observations less than or equal to each x-value.

### 6.1 Basic ECDF

```python
sns.ecdfplot(data=tips, x="total_bill")

plt.title("ECDF of Total Bill")
plt.xlabel("Total bill (USD)")
plt.ylabel("Cumulative proportion")
plt.ylim(0, 1)
plt.show()
```

At any x-value, read the y-value as the fraction of observations at or below that x-value.

### 6.2 Quantile interpretation

The median is the value at which the ECDF reaches approximately 0.5. The 90th percentile is the value at which it reaches approximately 0.9.

$$
\widehat{Q}(p)
=
\inf\{x:\widehat{F}_n(x)\geq p\}
$$

### 6.3 Compare ECDFs across groups

```python
sns.ecdfplot(data=tips, x="total_bill", hue="time")

plt.title("Total Bill ECDF by Meal Time")
plt.xlabel("Total bill (USD)")
plt.ylabel("Cumulative proportion")
plt.ylim(0, 1)
plt.show()
```

![ECDF comparison across meal-time groups](Seaborn_Chapter_06_Assets_Revised/ecdf_group_comparison.png)

A curve that rises earlier generally indicates smaller observed values. A curve shifted to the right generally indicates larger values. Compare the full curves, not only one point.

### 6.4 Why ECDF is useful

- No bin width must be selected.
- No KDE bandwidth must be selected.
- Quantiles and threshold proportions are easy to inspect.
- It works for discrete and continuous observations.
- It makes group comparisons transparent.

---

## 7. Rug Plots: Display Individual Observations

A rug plot displays each observation as a small mark along an axis.

```python
fig, ax = plt.subplots(figsize=(9, 4))

sns.rugplot(data=tips, x="total_bill", height=0.08, ax=ax)

ax.set_title("Rug Plot of Total Bill")
ax.set_xlabel("Total bill (USD)")
plt.tight_layout()
plt.show()
```

### 7.1 Combine histogram, KDE, and rug

```python
fig, ax = plt.subplots(figsize=(9, 5))

sns.histplot(
    data=tips, x="total_bill", stat="density",
    bins=22, alpha=0.35, ax=ax
)
sns.kdeplot(data=tips, x="total_bill", linewidth=2, ax=ax)
sns.rugplot(data=tips, x="total_bill", height=0.04, alpha=0.25, ax=ax)

ax.set_title("Histogram, KDE and Individual Observations")
ax.set_ylabel("Density")
plt.tight_layout()
plt.show()
```

![Histogram, KDE and rug plot](Seaborn_Chapter_06_Assets_Revised/hist_kde_rug_combined.png)

The histogram summarizes bins, the KDE estimates a smooth density, and the rug marks show actual sample locations. Rug plots can become crowded with large datasets.

---

## 8. Compare Univariate Distributions Across Groups

A grouped distribution comparison still studies one numerical variable. The category divides observations into subgroups.

### 8.1 Overlaid / step histograms

```python
sns.histplot(
    data=tips,
    x="total_bill",
    hue="time",
    bins=20,
    element="step",
    fill=False,
    stat="density",
    common_norm=False
)

plt.title("Total Bill Distribution by Meal Time")
plt.ylabel("Density")
plt.show()
```

`common_norm=False` normalizes each group independently. This is useful when comparing distribution shapes rather than each group's contribution to the full sample.

### 8.2 Histogram display modes

| Option | Behavior | Use |
|---|---|---|
| `multiple="layer"` | Groups overlap | Inspect shape; occlusion can occur |
| `multiple="stack"` | Group bars stack | Compare composition and total counts |
| `multiple="dodge"` | Bars sit side by side | Compare bin counts across groups |
| `element="step"` | Outline-style histograms | Reduce filled-area overlap |
| `element="poly"` | Polygon-style representation | Emphasize profile |

### 8.3 KDE by category

```python
sns.kdeplot(
    data=tips,
    x="total_bill",
    hue="time",
    common_norm=False,
    common_grid=True
)

plt.title("KDE by Meal Time")
plt.ylabel("Density")
plt.show()
```

Do not interpret a taller density curve as automatically meaning a larger group. Density is normalized; group sample size must be checked separately.

### 8.4 Show group sample sizes

```python
print(
    tips.groupby("time", observed=False)["total_bill"]
        .agg(sample_size="count", mean="mean", median="median", std="std")
)
```

Always inspect group counts when sample sizes differ. A smooth curve from a small group can look convincing while being statistically unstable.

---

## 9. Figure-Level Distribution Visualization with `displot()`

`displot()` is Seaborn's figure-level interface for distribution plots. It creates and manages its own figure and can produce facets.

By contrast, `histplot()`, `kdeplot()`, `ecdfplot()`, and `rugplot()` are axes-level functions that can draw into an existing Matplotlib axes using `ax=`.

### 9.1 Basic `displot()`

```python
g = sns.displot(
    data=tips,
    x="total_bill",
    kind="hist",
    bins=20,
    height=5,
    aspect=1.4
)

g.set_axis_labels("Total bill (USD)", "Count")
plt.show()
```

### 9.2 `displot()` with KDE

```python
sns.displot(
    data=tips,
    x="total_bill",
    kind="kde",
    fill=True,
    height=5,
    aspect=1.4
)
plt.show()
```

### 9.3 Facet distributions by category

```python
g = sns.displot(
    data=tips,
    x="total_bill",
    col="time",
    bins=20,
    kde=True,
    height=4,
    aspect=1.15,
    facet_kws={"sharex": True, "sharey": True}
)

g.set_axis_labels("Total bill (USD)", "Count")
g.set_titles("{col_name}")
plt.show()
```

![displot faceted by meal time](Seaborn_Chapter_06_Assets_Revised/displot_facets.png)

Shared axes make direct comparisons easier. If each facet uses independent axes, panels may look more similar or different than they really are.

### 9.4 `displot()` versus axes-level functions

| Function | Level | Behavior |
|---|---|---|
| `histplot()` | Axes-level | Draws on an `Axes` |
| `kdeplot()` | Axes-level | Draws on an `Axes` |
| `ecdfplot()` | Axes-level | Draws on an `Axes` |
| `rugplot()` | Axes-level | Draws on an `Axes` |
| `displot()` | Figure-level | Creates and manages a `FacetGrid` |

Use axes-level functions when building a custom Matplotlib layout. Use `displot()` when you want Seaborn to manage the figure and facets.

---

## 10. Distribution Shape and Statistical Interpretation

### 10.1 Symmetry and skewness

A symmetric distribution has broadly similar left and right sides around its center. A positively skewed distribution has a longer right tail; a negatively skewed distribution has a longer left tail.

A common moment-based sample skewness expression is:

$$
g_1 =
\frac{\frac{1}{n}\sum_{i=1}^{n}(x_i-\bar{x})^3}
{\left(\frac{1}{n}\sum_{i=1}^{n}(x_i-\bar{x})^2\right)^{3/2}}
$$

Software packages may apply small-sample bias corrections, so reported values can vary.

```python
print("Skewness:", tips["total_bill"].skew())
print("Mean:", tips["total_bill"].mean())
print("Median:", tips["total_bill"].median())
```

### 10.2 Modality

- Unimodal: one dominant peak.
- Bimodal: two peaks.
- Multimodal: several peaks.

A KDE peak can be created or removed by changing bandwidth. Verify suspected modes using raw data, histograms under multiple bin choices, group structure, and domain knowledge.

### 10.3 Tails and extreme observations

Long tails indicate that extreme values occur farther from the center than in a compact distribution. Do not assume every extreme value is an error. Investigate units, data-entry issues, domain constraints, and whether the observation belongs to a distinct population.

---

## 11. Choosing the Right Distribution Plot

| Analytical need | Recommended plot | Important caution |
|---|---|---|
| Inspect raw frequency | Histogram with `stat="count"` | Depends on binning |
| Compare proportions per bin | Histogram with `stat="probability"` | Bin definitions matter |
| Estimate continuous density | KDE | Depends on bandwidth |
| Read threshold proportions and quantiles | ECDF | Step shape may be unfamiliar |
| See individual sample locations | Rug plot | Crowds quickly |
| Compare group distributions | ECDF or step histogram | Include group sample sizes |
| Create small multiples | `displot()` with `col` / `row` | Prefer shared axes |
| Inspect a small discrete variable | Discrete histogram | KDE can mislead |

---

## 12. Common Mistakes and How to Avoid Them

1. **Treating density as probability at a point.** Density is probability per unit; probability is area over an interval.
2. **Comparing raw counts when group sizes differ.** Use normalized displays when the question concerns shape.
3. **Changing bins until a preferred story appears.** Check stability across reasonable bin choices.
4. **Over-smoothing KDE.** A large bandwidth can hide real structure.
5. **Under-smoothing KDE.** A small bandwidth can create noise and false modes.
6. **Ignoring boundaries.** KDE may extend beyond physically possible values.
7. **Using KDE for a low-cardinality discrete feature.** Prefer discrete-aware displays or ECDF.
8. **Confusing ECDF with PDF.** ECDF is cumulative; PDF is density.
9. **Ignoring group sample sizes.** Always report or inspect counts.
10. **Assuming a visual difference proves significance or causality.** Plots are exploratory evidence, not causal proof.
11. **Comparing facets with unrelated axes.** Shared axes are often necessary for fair comparison.
12. **Removing outliers automatically.** Investigate source and domain meaning first.

---

## 13. Rules, Edge Cases, and API Notes

1. `histplot()` is axes-level; it supports `ax=`.
2. `displot()` is figure-level; it creates and manages a figure grid.
3. `kdeplot()` estimates density, not raw observation counts.
4. `ecdfplot()` estimates cumulative proportions directly from observations.
5. `rugplot()` displays observed sample positions.
6. `stat="density"` normalizes histogram area, not the sum of bar heights.
7. `common_norm=False` normalizes groups independently; this changes group-comparison interpretation.
8. `cut=0` restricts KDE evaluation to the observed range but does not remove boundary bias.
9. `clip` restricts the evaluation range; it does not make an inappropriate estimator appropriate.
10. `discrete=True` is useful for integer-valued data with discrete support.
11. `multiple="stack"` and `"dodge"` change how grouped histograms are arranged.
12. A log scale changes axis representation; it does not automatically transform the underlying data.
13. `log_scale=True` can be useful for positive, highly skewed variables, but explain the scale clearly.
14. Missing values should be counted and handled intentionally.
15. For train/test distribution checks, do not fit preprocessing transformations on the test set.

---

## 14. Distribution Analysis in Machine Learning EDA

Distribution plots help diagnose feature behavior before model training.

### 14.1 Inspect numerical features

```python
numeric_columns = tips.select_dtypes(include="number").columns

for column in numeric_columns:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=tips, x=column, bins=20, kde=True, ax=ax)
    ax.set_title(f"Distribution of {column}")
    plt.tight_layout()
    plt.show()
```

### 14.2 Compare train and test distributions

Use this after creating a valid split. The plot can reveal distribution shift, but does not establish why it occurred.

```python
from sklearn.model_selection import train_test_split

X = tips[["total_bill", "size"]].copy()
y = tips["tip"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

comparison = pd.concat([
    X_train.assign(split="train"),
    X_test.assign(split="test")
])

sns.histplot(
    data=comparison,
    x="total_bill",
    hue="split",
    stat="density",
    common_norm=False,
    element="step",
    fill=False
)

plt.title("Train/Test Distribution Comparison")
plt.show()
```

For rigorous validation, use appropriate statistical tests and domain knowledge in addition to plots. Do not repeatedly tune decisions against the test set.

---

## 15. Practical Exercises

### Beginner

1. Load the `tips` dataset and inspect `total_bill` using `describe()`.
2. Create a histogram with 10, 20, and 40 bins. Explain how the shape changes.
3. Create histograms with `stat="count"`, `"probability"`, `"percent"`, and `"density"`.
4. Create a KDE plot for `tip`.
5. Create an ECDF plot for `total_bill`.
6. Create a rug plot for `total_bill`.

### Intermediate

7. Compare `total_bill` by `time` using step histograms with `common_norm=False`.
8. Compare the same groups using ECDF plots.
9. Create KDE plots with `bw_adjust` values 0.5, 1, and 2. Explain over- and under-smoothing.
10. Use `displot()` with `col="time"` and shared axes.
11. Compare `count`, `probability`, and `density` histogram interpretations.
12. Calculate mean, median, standard deviation, IQR, and skewness for `total_bill`.

### Advanced

13. Select a strongly skewed feature from a real dataset. Compare its original distribution with a justified transformation.
14. Compare a numerical feature between training and test partitions. Explain visible shift without using the test set to tune preprocessing.
15. Investigate a suspected multimodal distribution. Test whether modes persist across reasonable bin widths and KDE bandwidths.
16. Create a distribution report for a binary-target dataset. Include group sizes and distinguish density from count.
17. For a bounded feature, compare histogram, KDE with `cut=0`, and ECDF. Explain which representation is least misleading and why.

---

## 16. Mini-Project: Numerical Distribution Analysis

Choose a customer, retail, finance, healthcare, or employee dataset with at least three numerical features and one meaningful grouping variable.

### Requirements

1. Inspect data types, missing values, invalid values, and summary statistics.
2. Create histograms for at least three numerical features.
3. Compare at least two histogram normalization choices.
4. Create KDE plots for suitable continuous features and justify bandwidth choices.
5. Create ECDF plots for at least two features.
6. Compare one numerical feature across groups using a step histogram or ECDF.
7. Report group sample sizes.
8. Investigate one skewed feature and test a suitable transformation.
9. Investigate one suspected outlier without automatically deleting it.
10. Compare train and test distributions after a valid split.
11. Write a short interpretation with numerical and visual evidence.

### Deliverables

- A reproducible Python notebook.
- At least six saved distribution plots.
- A summary table of numerical statistics.
- A short EDA report.
- A preprocessing recommendation with justification.

---

## 17. Summary

- A univariate distribution describes one variable.
- A PMF assigns probability to discrete values; a PDF describes continuous probability density.
- A CDF gives the probability of being at or below a threshold.
- An ECDF is the empirical cumulative proportion from observed data.
- `histplot()` represents observations through bins; interpretation depends on `stat` and binning.
- `kdeplot()` estimates a smooth density and is sensitive to bandwidth and boundaries.
- `ecdfplot()` is useful for quantiles and cumulative comparisons without bins or bandwidth.
- `rugplot()` displays individual observation locations.
- `displot()` is a figure-level interface for distribution plots and facets.
- Group sample sizes, normalization, axis choices, and data validity matter before interpreting plots.

---

## 18. Further Reading

- [Seaborn — Visualizing distributions](https://seaborn.pydata.org/tutorial/distributions.html)
- [Seaborn — `histplot()`](https://seaborn.pydata.org/generated/seaborn.histplot.html)
- [Seaborn — `kdeplot()`](https://seaborn.pydata.org/generated/seaborn.kdeplot.html)
- [Seaborn — `ecdfplot()`](https://seaborn.pydata.org/generated/seaborn.ecdfplot.html)
- [Seaborn — `rugplot()`](https://seaborn.pydata.org/generated/seaborn.rugplot.html)
- [Seaborn — `displot()`](https://seaborn.pydata.org/generated/seaborn.displot.html)

---

## 19. Chapter Completion Checklist

- [ ] I can distinguish PMF, PDF, CDF, and ECDF.
- [ ] I can create and interpret histograms.
- [ ] I understand count, frequency, probability, percent, and density.
- [ ] I can control histogram bins and bin width.
- [ ] I understand KDE and bandwidth.
- [ ] I can identify KDE boundary problems.
- [ ] I can create and interpret ECDF plots.
- [ ] I can use rug plots appropriately.
- [ ] I can compare univariate distributions across groups.
- [ ] I understand the figure-level role of `displot()`.
- [ ] I can apply distribution analysis to ML EDA.
- [ ] I completed the exercises and mini-project.

**Chapter 6 complete.**
