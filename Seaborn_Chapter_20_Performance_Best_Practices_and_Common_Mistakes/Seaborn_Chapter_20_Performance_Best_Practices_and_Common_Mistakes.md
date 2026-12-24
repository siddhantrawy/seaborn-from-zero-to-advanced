# Chapter 20: Performance, Best Practices and Common Mistakes

## Chapter promise

Build efficient, reliable, reproducible, and statistically responsible Seaborn workflows by understanding computational costs, reducing rendering bottlenecks, managing data quality, and applying professional visualization standards.

## Learning Objectives

By the end of this chapter, you will be able to:

1. Identify common performance bottlenecks in Seaborn and Matplotlib workflows.
2. Choose suitable plot types for small, medium, and large datasets.
3. Use sampling, aggregation, and density-based plots without confusing visualization with statistical analysis.
4. Improve performance by reducing unnecessary computation and figure complexity.
5. Diagnose missing data, categorical ordering, scale, and overplotting problems.
6. Apply consistent palettes, labels, units, and axes across reports.
7. Export figures efficiently and reproducibly.
8. Audit visualizations for statistical, perceptual, and communication mistakes.

## 1. Performance Is Part of Visualization Design

A visualization workflow has several costs:

1. Data preparation and type conversion.
2. Statistical computation, such as KDE, aggregation, or regression.
3. Creation of Matplotlib artists.
4. Rendering to the display or file.
5. Export, image encoding, and file storage.

A plot that is statistically appropriate but takes too long to render may not be practical for iterative EDA. Conversely, a fast plot is not useful if its visual encoding hides important data structure.

The goal is not to maximize speed at all costs. It is to choose the simplest visualization that accurately answers the question within reasonable computational limits.

## 2. Choose Plot Types Based on Dataset Size

The right plot depends on the number of observations, number of categories, number of variables, and the analytical question.

| Data situation | Useful starting point | Main caution |
|---|---|---|
| Small numeric dataset | Scatter, strip, histogram | Avoid unnecessary complexity |
| Dense bivariate data | Hexbin, 2D histogram, KDE | Bin size and bandwidth matter |
| Many categories | Ordered bar or point plot | Too many labels create clutter |
| Many numeric variables | Selected PairGrid or correlation matrix | Pairwise panels grow quadratically |
| Large time series | Aggregated line plot or downsampled display | Preserve spikes and temporal structure |
| Large categorical dataset | Counts or proportions | State the denominator |
| High-cardinality category | Top categories plus explicit remainder | Do not silently discard groups |

A full PairGrid with \(p\) numeric variables contains \(p^2\) axes. The number of unique variable pairs is:

$$
N_{\text{pairs}} = \frac{p(p-1)}{2}
$$

For 15 variables, there are 105 unique pairs. PairGrid should therefore be used selectively rather than automatically on every numeric column.

## 3. Overplotting: Reduce Rendering Without Hiding Meaning

Overplotting is a visual and computational problem. Thousands of opaque markers may obscure density and make rendering slower.

### 3.1 Compare Strategies

```python
# Transparency for a moderately dense dataset
sns.scatterplot(
    data=df,
    x="spend",
    y="revenue",
    alpha=0.2,
    s=16
)

# Density aggregation for a very dense bivariate dataset
plt.hexbin(
    df["spend"],
    df["revenue"],
    gridsize=30,
    mincnt=1
)
```

![Overplotting strategy comparison](Seaborn_Chapter_20_Assets/overplotting_strategy_comparison.png)

Use transparency when individual observations remain meaningful. Use hexbin or 2D histograms when local density is the main question. Do not replace a scatter plot with aggregation if rare individual cases are the subject of analysis.

## 4. Sampling for Exploratory Visualization

Sampling can accelerate early plot development, especially when the full dataset is large.

```python
sample_df = df.sample(
    n=min(5000, len(df)),
    random_state=42
)

sns.scatterplot(
    data=sample_df,
    x="spend",
    y="revenue",
    hue="segment",
    alpha=0.35
)
```

A fixed `random_state` makes the sample reproducible. Stratified sampling may be preferable when rare categories or minority outcomes must remain represented.

**Important:** Sampling a dataset for plotting does not automatically make it appropriate for estimating population statistics. Use a sampling design appropriate to the statistical task, and verify important findings on the full data or with a justified analytical procedure.

![Sample versus full distribution](Seaborn_Chapter_20_Assets/sample_vs_full_distribution.png)

### 4.1 Practical Sampling Checks

- Compare category proportions in the sample and full dataset.
- Check whether rare groups disappear.
- Compare important quantiles and distribution tails.
- Preserve time order when sampling time-dependent data.
- Use stratification when group representation matters.
- Record sample size and random seed.

## 5. Aggregation and Downsampling

Aggregation reduces the number of plotted records but changes the information displayed.

For example, a daily time series may be summarized weekly:

```python
weekly = (
    time_df.set_index("date")
           .groupby("region")["sales"]
           .resample("W")
           .mean()
           .reset_index()
)

sns.lineplot(
    data=weekly,
    x="date",
    y="sales",
    hue="region",
    errorbar=None
)
```

Before aggregating, decide whether the goal is to show:

- Total volume: use sum.
- Typical level: use mean or median.
- Variability: show quantiles or an interval.
- Extremes: preserve minimum and maximum or relevant event points.

Never aggregate blindly. A mean can hide spikes, rare failures, or important local events.

## 6. Understand the Cost of Statistical Estimation

Some plotting functions perform additional computation:

| Operation | Typical cost driver | Practical consideration |
|---|---|---|
| Scatter plot | Number of points and artists | Marker count and rendering |
| Histogram | Number of observations and bins | Usually efficient |
| KDE | Sample size and evaluation grid | Can be expensive for large data |
| Regression plot | Model fitting and plotted points | Model complexity and repeated fits |
| PairGrid | Number of variables and plot functions | Quadratic panel growth |
| Clustermap | Matrix dimensions and clustering | Distance and linkage computation |
| Faceting | Number of panels and repeated computation | Panel count and data volume |

The figure below is a conceptual illustration of possible scaling patterns, not a measured benchmark. Actual timings depend on hardware, backend, Matplotlib version, data type, and plotting configuration.

![Illustrative scaling patterns](Seaborn_Chapter_20_Assets/illustrative_scaling_patterns.png)

### 6.1 Benchmark Your Own Workflow

Use `time.perf_counter()` to measure elapsed time:

```python
import time
import matplotlib.pyplot as plt
import seaborn as sns

start = time.perf_counter()

fig, ax = plt.subplots()
sns.scatterplot(data=df, x="spend", y="revenue", ax=ax)
fig.canvas.draw()

elapsed = time.perf_counter() - start
print(f"Elapsed time: {elapsed:.4f} seconds")

plt.close(fig)
```

For a fair comparison:

1. Use the same data and environment.
2. Separate data preparation from plot rendering.
3. Warm up the plotting path before repeated measurements.
4. Run multiple trials and compare median times.
5. Close figures between trials.
6. Record package versions and backend.

Do not present one local timing result as a universal performance claim.

## 7. Reduce Unnecessary Plot Complexity

Performance and readability often improve together when unnecessary elements are removed.

- Reduce the number of facets.
- Select a meaningful subset of variables for pairwise plots.
- Avoid repeated KDE or regression fits when not needed.
- Use smaller marker sizes for dense data.
- Avoid excessive annotations and text artists.
- Use sensible figure dimensions and export DPI.
- Avoid repeatedly rebuilding unchanged data transformations.
- Close figures in batch scripts.

```python
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="spend",
    y="revenue",
    hue="segment",
    alpha=0.35,
    s=14,
    ax=ax
)
fig.tight_layout()
fig.savefig("revenue_scatter.png", dpi=160, bbox_inches="tight")
plt.close(fig)
```

## 8. Missing Data Diagnostics

Missing data can change the population represented by a plot. Before plotting, inspect both the amount and the pattern of missingness.

```python
missing_count = df.isna().sum()
missing_fraction = df.isna().mean()

missing_summary = pd.DataFrame({
    "missing_count": missing_count,
    "missing_fraction": missing_fraction
})

print(missing_summary.sort_values("missing_fraction", ascending=False))
```

![Missing data diagnostic](Seaborn_Chapter_20_Assets/missing_data_diagnostic.png)

Do not automatically fill all missing values with zero. Zero may be a valid measurement and is not equivalent to an unknown value.

Consider whether missingness is:

- MCAR: missing completely at random.
- MAR: missing at random conditional on observed data.
- MNAR: missingness depends on unobserved values or mechanisms.

A complete-case plot describes only the records retained after filtering. State the filtering rule and investigate whether the excluded records differ systematically.

## 9. Consistent Categories, Palettes, and Scales

In multi-figure reports, the same category should retain the same color and order.

```python
category_order = ["Retail", "SMB", "Enterprise"]

palette = {
    "Retail": "#4C72B0",
    "SMB": "#DD8452",
    "Enterprise": "#55A868"
}

sns.boxplot(
    data=df,
    x="segment",
    y="revenue",
    order=category_order,
    palette=palette
)
```

![Scale and category consistency](Seaborn_Chapter_20_Assets/scale_and_category_consistency.png)

Use consistent axis limits when direct comparison is intended. A restricted axis can be appropriate for a focused view, but it must not conceal relevant values or exaggerate differences. Clearly indicate truncation where applicable.

## 10. Statistical Best Practices

### 10.1 Distinguish Counts, Proportions, and Estimates

A count plot shows frequencies. A normalized bar chart shows proportions. A bar plot commonly shows an estimated statistic. These are different quantities.

Always state the denominator for a proportion:

- Proportion within each row group.
- Proportion within each column group.
- Proportion of the entire dataset.

### 10.2 Show Uncertainty When It Matters

If the visual claim concerns an estimated mean or trend, uncertainty may be relevant. Define whether error bars show SD, SE, CI, or PI. Do not use error bars as decoration.

### 10.3 Avoid Causal Language for Descriptive Plots

A scatter plot, regression line, or correlation heatmap shows an association under the observed data structure. It does not establish causality by itself. Consider confounding, selection, temporal order, and the study design before making causal claims.

### 10.4 Respect Dependence and Sampling Structure

Repeated measurements, clustered samples, and time-series observations are not generally independent. A naive row-wise bootstrap or standard error can be misleading. Use methods that respect the observational unit and dependence structure.

## 11. Visual Communication Best Practices

A professional figure should make the analytical message easy to identify.

1. Use descriptive titles rather than generic labels.
2. Label axes with variable names and units.
3. Keep category order consistent.
4. Use accessible, interpretable palettes.
5. Avoid unnecessary grid lines and decorative effects.
6. Show sample sizes when they affect interpretation.
7. Use legends only when needed; direct labels may be clearer.
8. Keep fonts readable at the final output size.
9. Use a consistent visual system across a report.
10. Include source, date range, and important data-processing notes when relevant.

![Exploratory versus presentation-ready visualization](Seaborn_Chapter_20_Assets/exploratory_vs_presentation_quality.png)

## 12. Export and Reproducibility

Use a deliberate export configuration:

```python
fig.savefig(
    "figure.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "figure.pdf",
    bbox_inches="tight"
)
```

For reproducibility, record:

- Python, Seaborn, Matplotlib, Pandas, and NumPy versions.
- Random seeds used for synthetic data or sampling.
- Data filters and aggregation steps.
- Plot parameters, palette, category order, and axis limits.
- Export format and DPI.
- Data source and extraction date.

For large automated reports, close figures after saving them to release memory.

## 13. Common Mistakes and Corrective Actions

| Mistake | Why it is harmful | Better practice |
|---|---|---|
| Plotting every point in a very dense dataset | Overplotting and slow rendering | Transparency, hexbin, or aggregation |
| Sampling without checking group balance | Rare groups may disappear | Stratify or validate representation |
| Using KDE on unsuitable data | Can imply artificial smoothness | Inspect raw values and use ECDF or histogram |
| Aggregating without preserving extremes | Hides spikes and outliers | Retain range or event summaries |
| Automatically replacing missing values with zero | Changes the meaning of the data | Investigate missingness first |
| Inconsistent category colors | Creates false visual distinctions | Reuse explicit palette dictionaries |
| Different axis scales across comparison panels | Makes comparisons misleading | Use shared scales where appropriate |
| Unlabeled error bars | Unclear uncertainty meaning | Define SD, SE, CI, or PI |
| Excessive facets | Too many panels and repeated computation | Select relevant variables or groups |
| Exporting every figure at very high DPI | Large files and slow output | Match DPI to destination |

## 14. Practical Exercises

1. Measure scatter plot rendering time for several sample sizes.
2. Compare scatter, transparent scatter, and hexbin for dense data.
3. Create a reproducible random sample and compare category proportions.
4. Compare sample and full-data quantiles.
5. Aggregate a time series weekly and compare it with daily data.
6. Preserve minima and maxima while aggregating a time series.
7. Benchmark histogram and KDE generation on the same dataset.
8. Measure the effect of increasing PairGrid variable count.
9. Reduce an overloaded PairGrid to a meaningful feature subset.
10. Inspect missing counts and missing fractions.
11. Visualize missingness patterns and discuss possible bias.
12. Compare complete-case and imputed-data visualizations.
13. Create an explicit category order and palette dictionary.
14. Compare shared and independent axis limits.
15. Create a plot with labeled uncertainty intervals.
16. Demonstrate how a mean can hide outliers or spikes.
17. Export a figure to PNG and PDF and compare file size and clarity.
18. Build a reusable plotting configuration function.
19. Record environment versions and random seeds for a report.
20. Audit an existing visualization for performance and interpretation mistakes.

## 15. Mini-Project: Performance and Quality Audit

**Goal:** Turn an exploratory visualization workflow into an efficient, reproducible, professional reporting workflow.

**Tasks:**

1. Choose a dataset with at least 10,000 observations or create a realistic synthetic dataset.
2. Identify expensive transformations and plotting functions.
3. Benchmark at least three visualization approaches.
4. Compare raw scatter, transparent scatter, and density aggregation.
5. Test a reproducible sample and verify representation of important groups.
6. Inspect missingness and document the handling strategy.
7. Standardize category order, palettes, labels, and axis scales.
8. Export a final figure set in raster and vector formats.
9. Record package versions, data filters, seeds, and plot settings.
10. Write a performance and visual-quality audit explaining trade-offs.

**Deliverables:** Reproducible notebook or script, benchmark table, six or more figures, environment record, and a short audit report.

## 16. Summary

- Performance depends on data preparation, statistical estimation, artist creation, rendering, and export.
- Plot choice should reflect data size and analytical purpose.
- Transparency and density aggregation help address overplotting.
- Sampling accelerates exploration but must be checked against the full dataset.
- Aggregation can hide extremes and must preserve information relevant to the question.
- Missingness, dependence, and sampling structure affect statistical interpretation.
- Consistent palettes, category order, scales, labels, and units improve comparison.
- Benchmark locally and record the environment rather than relying on universal timing claims.
- Professional visualization balances speed, statistical integrity, accessibility, and clarity.

## Further Reading

- [Seaborn documentation](https://seaborn.pydata.org/)
- [Seaborn function overview](https://seaborn.pydata.org/tutorial/function_overview.html)
- [Seaborn color palettes](https://seaborn.pydata.org/tutorial/color_palettes.html)
- [Matplotlib performance guide](https://matplotlib.org/stable/users/explain/artists/performance.html)
- [Matplotlib `savefig` API](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html)
- [Pandas performance guide](https://pandas.pydata.org/docs/user_guide/enhancingperf.html)

