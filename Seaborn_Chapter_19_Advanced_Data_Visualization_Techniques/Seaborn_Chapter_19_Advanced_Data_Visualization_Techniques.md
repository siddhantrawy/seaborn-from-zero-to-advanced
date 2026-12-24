# Chapter 19: Advanced Data Visualization Techniques

## Chapter promise

Combine Seaborn's statistical plots with thoughtful layering, density-aware displays, multivariate encodings, small multiples, annotations, and normalized comparisons to communicate complex analytical findings clearly and responsibly.

## Learning Objectives

By the end of this chapter, you will be able to:
1. Build layered visualizations combining distributions, observations, and reference values.
2. Select density-aware plots when scatter plots suffer from overplotting.
3. Encode multiple variables using hue, size, style, facets, and annotations.
4. Design small multiples for comparisons across groups and time.
5. Use focused heatmaps and normalized categorical comparisons.
6. Add analytical annotations and reference guides.
7. Choose visual forms based on data type, analytical question, and audience.
8. Evaluate visualizations for misleading encodings, clutter, and accessibility.

## 1. From Individual Plots to Analytical Visual Systems

Advanced visualization is not simply the use of more colors, layers, or plot types. It is the deliberate combination of visual elements to answer a well-defined analytical question.

A useful advanced figure often combines:
- **Observations:** raw points, rugs, or counts.
- **Summaries:** means, medians, quantiles, or rolling statistics.
- **Models:** fitted trends, density estimates, or reference predictions.
- **Context:** thresholds, annotations, units, and comparison groups.

Every additional layer should have a clear analytical purpose. If removing a layer does not reduce understanding, that layer may be unnecessary.

## 2. Layered Distribution Visualization

A histogram or KDE communicates distribution shape. Raw observations and reference lines can add information that a smooth summary may hide.

```python
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(
    data=df, x="response", hue="segment",
    stat="density", common_norm=False,
    element="step", fill=False, bins=30, ax=ax
)
sns.rugplot(data=df, x="response", color="black", alpha=.12, height=.04, ax=ax)
ax.axvline(df["response"].median(), color="crimson", linestyle="--", label="Overall median")
ax.set_title("Distribution with observations and reference value")
ax.legend()
plt.show()
```

![Layered distribution with rug and threshold](Seaborn_Chapter_19_Assets/layered_distribution_rug_threshold.png)

| Layer | Information |
|---|---|
| Histogram | Binned frequency or density |
| KDE | Smoothed density estimate |
| Rug plot | Approximate locations of individual observations |
| Reference line | Threshold, median, target, or benchmark |
| Hue | Group-wise distribution comparison |

Avoid layering several filled density estimates with high opacity. Outline histograms, transparency, separate panels, or ECDFs may be clearer.

## 3. Overplotting and Density-Aware Scatter Displays

Overplotting occurs when many observations occupy the same or nearby screen locations. Dense regions can become visually indistinguishable from sparse regions.

Common solutions include reducing marker size, using transparency, applying appropriate jitter, sampling for display, or using hexagonal bins and two-dimensional histograms.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.scatterplot(x=x, y=y, alpha=.18, s=12, ax=axes[0])
hb = axes[1].hexbin(x, y, gridsize=28, mincnt=1, cmap="mako")
fig.colorbar(hb, ax=axes[1], label="Observations per hexagon")
plt.show()
```

![Raw scatter compared with hexbin](Seaborn_Chapter_19_Assets/overplotting_vs_hexbin.png)

A hexbin plot partitions the plane into hexagonal cells and encodes the number of observations in each cell. Bin size and color normalization influence the visual result. If counts vary widely, logarithmic color normalization may reveal both sparse and dense regions; label it clearly.

## 4. Multivariate Encoding

A multivariate plot can encode several variables through independent visual channels.

| Visual channel | Common data type | Example |
|---|---|---|
| Horizontal position | Numeric | Age |
| Vertical position | Numeric | Income |
| Hue | Categorical or numeric | Customer segment |
| Marker size | Numeric | Transaction value |
| Marker style | Categorical | Product type |
| Facet | Categorical | Region |
| Annotation | Selected cases or events | Outlier identifier |

```python
fig, ax = plt.subplots(figsize=(8, 5.5))
sns.scatterplot(
    data=plot_df, x="x", y="y", hue="segment",
    size="order_value", sizes=(20, 260), alpha=.65, ax=ax
)
for _, row in plot_df.nlargest(3, "order_value").iterrows():
    ax.annotate(
        f"Large order: {row['order_value']:.0f}",
        (row["x"], row["y"]), xytext=(7, 8),
        textcoords="offset points"
    )
plt.show()
```

![Multivariate bubble plot with annotations](Seaborn_Chapter_19_Assets/multivariate_bubble_annotations.png)

Design constraints:
1. Do not encode too many variables in one panel.
2. Keep marker-size ranges moderate; viewers perceive marker area, not radius.
3. Use marker shapes only when categories remain distinguishable.
4. Avoid rainbow palettes for continuous variables.
5. Annotate only important points.
6. Use facets when visual channels become overloaded.

## 5. Small Multiples for Structured Comparisons

Small multiples repeat a consistent chart design across subsets of data. They support comparisons when panels use comparable scales and encodings.

```python
g = sns.relplot(
    data=ts_df, x="month", y="sales", col="region",
    kind="line", marker="o", height=3.5,
    facet_kws={"sharey": True}
)
g.set_axis_labels("Month", "Sales")
g.set_titles("{col_name}")
for ax in g.axes.flat:
    ax.tick_params(axis="x", rotation=45)
plt.show()
```

![Small multiples with smoothed time series](Seaborn_Chapter_19_Assets/small_multiples_smoothed_time_series.png)

A rolling mean can reduce short-term variation:

```python
ts_df = ts_df.sort_values(["region", "month"])
ts_df["rolling_mean"] = (
    ts_df.groupby("region")["sales"]
         .transform(lambda s: s.rolling(3, min_periods=1).mean())
)
```

A rolling mean is a descriptive smoother, not a forecast. It can lag turning points and depends on window size and alignment. State whether the window is centered or trailing.

**Shared scales** preserve direct comparison. **Independent scales** reveal local patterns in groups with very different ranges, but can make absolute magnitudes incomparable. State the choice explicitly.

## 6. Focused Heatmaps and Matrix Displays

A full matrix can become difficult to read when many variables are present. A focused matrix shows only relationships relevant to the question.

```python
corr = data.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    corr, mask=mask, cmap="vlag", center=0,
    annot=True, fmt=".2f", square=True,
    cbar_kws={"label": "Correlation"}, ax=ax
)
plt.show()
```

![Focused annotated correlation heatmap](Seaborn_Chapter_19_Assets/focused_annotated_correlation.png)

A correlation heatmap is descriptive. It does not establish causation, control for confounding, or reveal every nonlinear relationship.

## 7. Normalized Categorical Comparisons

Raw counts can be misleading when groups have different sample sizes. A normalized table expresses each outcome as a proportion within a defined denominator.

For category \(j\) within group \(i\):

$$
p_{ij} = \frac{n_{ij}}{\sum_j n_{ij}}
$$

The denominator must be stated. Row normalization, column normalization, and global normalization answer different questions.

```python
counts = pd.crosstab(data["channel"], data["outcome"])
row_share = counts.div(counts.sum(axis=1), axis=0)
ax = row_share.plot(kind="bar", stacked=True, colormap="Set2")
ax.set_ylabel("Share within channel")
plt.show()
```

![Normalized categorical composition](Seaborn_Chapter_19_Assets/normalized_categorical_composition.png)

- Row normalization: composition within each row group.
- Column normalization: composition within each outcome category.
- Global normalization: share of the entire dataset.

A 100% stacked bar chart hides differences in group sample sizes. Pair it with counts or sample-size labels when group size matters.

## 8. Advanced Annotation and Reference Guides

Annotations should clarify an analytical point, not decorate the chart. Useful targets include thresholds, medians, benchmarks, outliers, launch dates, or operational changes.

```python
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=data, x="feature", y="response", ax=ax)
ax.axhline(50, color="crimson", linestyle="--", label="Target")
ax.annotate(
    "Target level",
    xy=(data["feature"].median(), 50),
    xytext=(15, 12), textcoords="offset points",
    arrowprops={"arrowstyle": "->"}
)
ax.legend()
plt.show()
```

For dense figures, prefer a few direct labels, a separate annotation table, or interactive exploration outside the static figure.

## 9. Choosing a Visualization for the Question

| Analytical question | Recommended starting point |
|---|---|
| How is one numeric variable distributed? | Histogram, KDE, ECDF |
| Where are dense pairs of observations? | Hexbin or 2D histogram |
| How do two numeric variables relate? | Scatter or line plot |
| How does a relationship differ by group? | Hue or small multiples |
| How does composition vary across groups? | Normalized stacked bars |
| How do many numeric variables relate? | PairGrid, heatmap, selected pair plots |
| How does a metric evolve over time? | Line plot with raw and smoothed series |
| Which observations are unusual? | Scatter with selective annotation, box or violin plot |
| How do group distributions differ? | ECDF, box, violin, strip or swarm plot |

The best plot is the simplest one that accurately answers the analytical question.

## 10. Accessibility and Visual Integrity

- Do not rely on color alone; combine hue with marker style, labels, or facets.
- Use sufficient contrast between marks and backgrounds.
- Avoid tiny text and overly thin lines.
- Label units and define abbreviations.
- Use perceptually appropriate palettes.
- Keep category colors consistent across the report.
- Do not truncate axes in ways that exaggerate small differences without clear communication.
- Show denominators and sample sizes when proportions are compared.
- Include uncertainty when it is relevant to the claim.

## 11. Common Advanced Visualization Mistakes

| Mistake | Why it is problematic | Better approach |
|---|---|---|
| Too many visual encodings | Increases cognitive load | Use facets or separate figures |
| Excessive annotations | Creates clutter | Label only important observations |
| Inconsistent hue mapping | Makes panels hard to compare | Fix category order and palette |
| Hidden sample-size differences | Distorts group comparisons | Show counts with normalized shares |
| Unexplained rolling averages | Can conceal short-term variation | State window and alignment |
| Overinterpreted KDE | Smooth estimate may imply unsupported structure | Check raw data and ECDF |
| Unexplained log color scale | Color differences become ambiguous | Label normalization clearly |
| Independent facet scales without notice | Makes absolute magnitudes incomparable | Use shared scales or explicit labels |

## 12. Practical Exercises

1. Combine an outline histogram with a rug plot and median reference line.
2. Compare KDE and ECDF for a skewed distribution.
3. Create a dense scatter plot and diagnose overplotting.
4. Compare raw scatter, hexbin, and 2D histogram displays.
5. Test two hexbin grid sizes and explain the effect.
6. Add logarithmic count normalization and label it.
7. Build a bubble plot with hue and size encodings.
8. Annotate the three highest-value observations.
9. Redesign an overloaded plot using small multiples.
10. Build a faceted time-series plot with shared y-axis limits.
11. Add a rolling mean and document its window.
12. Compare shared and independent facet scales.
13. Create a lower-triangle correlation heatmap.
14. Mask weak correlations using a stated threshold.
15. Build row-normalized and column-normalized crosstabs.
16. Compare raw count bars with 100% stacked bars.
17. Add sample-size labels to a normalized composition chart.
18. Add a domain-specific threshold annotation.
19. Rebuild a figure using an accessible palette and redundant encoding.
20. Audit a complex chart for misleading axes, unclear denominators, and excessive visual channels.

## 13. Mini-Project: Advanced Analytical Visualization Portfolio

**Goal:** Build a compact visualization portfolio that communicates a real dataset's most important patterns.

Tasks:
1. Select a dataset with at least three numeric and two categorical variables.
2. Define three analytical questions before choosing plots.
3. Build one layered distribution visualization.
4. Build one density-aware bivariate plot.
5. Build one multivariate plot or small-multiple grid.
6. Build one normalized categorical comparison.
7. Build one focused heatmap or matrix display.
8. Add meaningful reference guides and annotations.
9. Ensure group colors, scales, labels, and units remain consistent.
10. Write an interpretation for each figure, including limitations.

**Deliverables:** Reproducible notebook, five or more exported figures, interpretation notes, and visualization design rationale.

## 14. Summary

- Advanced visualization combines observations, summaries, models, and context purposefully.
- Layered plots can communicate distribution shape and individual observations together.
- Hexbin and 2D histograms address overplotting in dense data.
- Multivariate encodings require careful control of visual complexity.
- Small multiples support structured comparisons across groups and time.
- Normalization requires an explicit denominator.
- Annotations and reference lines should communicate analytical meaning.
- Accessibility, sample size, scale selection, and uncertainty are essential to visual integrity.

## Further Reading

- [Seaborn: Distribution tutorial](https://seaborn.pydata.org/tutorial/distributions.html)
- [Seaborn: Relational tutorial](https://seaborn.pydata.org/tutorial/relational.html)
- [Seaborn: Multi-plot grids](https://seaborn.pydata.org/tutorial/axis_grids.html)
- [Seaborn: Color palettes](https://seaborn.pydata.org/tutorial/color_palettes.html)
- [Matplotlib: Choosing a plotting method](https://matplotlib.org/stable/plot_types/index.html)
- [Data Visualization Catalogue](https://datavizcatalogue.com/)

