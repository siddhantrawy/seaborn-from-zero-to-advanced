# Chapter 10: Statistical Estimation and Error Visualization

## Chapter Promise

By the end of this chapter, you will understand how Seaborn estimates group-level statistics and communicates uncertainty and variability through standard deviations, standard errors, confidence intervals, prediction intervals, bootstrap procedures, and error bars.

## Learning Objectives

After completing this chapter, you will be able to:

1. Distinguish population parameters, sample statistics, estimators, and estimates.
2. Explain sampling distributions and the standard error of an estimator.
3. Differentiate standard deviation (SD), standard error (SE), confidence interval (CI), and prediction interval (PI).
4. Use `sns.barplot()`, `sns.pointplot()`, and `sns.lineplot()` for statistical estimation.
5. Configure `estimator`, `errorbar`, `n_boot`, `seed`, and `units`.
6. Explain bootstrap resampling and its limitations.
7. Select an uncertainty interval that matches the analytical question.
8. Interpret error bars without making invalid significance or causality claims.
9. Handle grouped, repeated-measures, and clustered data more responsibly.
10. Build reproducible estimation plots for EDA and reporting.

## 1. Introduction: Why Statistical Estimation Matters

A dataset contains observed values from a sample. In many analytical tasks, the goal is to learn about a larger population or data-generating process. A sample mean, median, or proportion is an estimate of an unknown population quantity.

A point estimate alone can hide important information. Two groups may have different sample means, but one estimate may be much less precise because its sample is small or highly variable. Error visualization adds context—but only if the error bars are correctly defined.

**An error bar is not self-explanatory.** It may represent standard deviation, standard error, a confidence interval, a prediction interval, or a custom range. Always state which one is being shown.

## 2. Population, Sample, Parameters, Statistics and Estimators

### 2.1 Population and sample

A population is the full set of units or outcomes of interest. A sample is the subset observed and analyzed.

Let the population mean be:

$$
\mu = E[X]
$$

Given observations \(X_1, X_2, \ldots, X_n\), the sample mean is:

$$
\bar X = \frac{1}{n}\sum_{i=1}^{n}X_i
$$

The population mean \(\mu\) is usually unknown. The sample mean \(\bar X\) is used to estimate it.

### 2.2 Estimator versus estimate

- **Parameter:** A population quantity, such as the population mean \(\mu\).
- **Statistic:** A quantity calculated from sample data, such as \(\bar X\).
- **Estimator:** A rule or statistic used to estimate a parameter.
- **Estimate:** The numerical value produced by applying the estimator to a particular sample.

For example, the sample mean is an estimator of the population mean. If a particular sample produces \(\bar X=58.4\), then 58.4 is the estimate.

### 2.3 Common estimators

| Target | Common estimator |
|---|---|
| Population mean | Sample mean |
| Population median | Sample median |
| Population proportion | Sample proportion |
| Difference in means | Difference between sample means |
| Group trend | Estimated mean or median at each x-value |

Seaborn's statistical plotting functions can calculate an estimator for each category or x-value and display an uncertainty interval around it.

## 3. Sampling Distributions and Standard Error

### 3.1 Why estimates vary

Imagine repeatedly drawing independent samples from the same population and calculating the mean of each sample. The sample means will differ. Their distribution is called the *sampling distribution of the sample mean*.

The standard deviation of this sampling distribution is the standard error (SE) of the mean.

For independent observations with population standard deviation \(\sigma\):

$$
SE(\bar X)=\frac{\sigma}{\sqrt{n}}
$$

Since \(\sigma\) is usually unknown, it is estimated using the sample standard deviation \(s\):

$$
\widehat{SE}(\bar X)=\frac{s}{\sqrt{n}}
$$

As the sample size increases, the standard error generally decreases at the rate \(1/\sqrt{n}\), assuming comparable sampling and variance.

### 3.2 Standard deviation versus standard error

| Quantity | What it describes | Main question |
|---|---|---|
| Standard deviation (SD) | Spread of individual observations | How variable are the measurements? |
| Standard error (SE) | Estimated sampling variability of a statistic | How precisely is the statistic estimated? |
| Confidence interval (CI) | Interval from a procedure with a stated long-run coverage property | What uncertainty does the estimation procedure communicate? |
| Prediction interval (PI) | Range for a future individual observation under a model | Where might a new observation fall? |

SD and SE are not interchangeable. A dataset can have a large SD but a small SE when its sample size is large.

### 3.3 Numerical example

Suppose a sample has standard deviation \(s=12\) and sample size \(n=36\):

$$
SE=\frac{12}{\sqrt{36}}=2
$$

The observed values have a standard deviation of 12, while the estimated standard error of the sample mean is 2.

## 4. Confidence Intervals

### 4.1 Concept

A confidence interval is generated by a statistical procedure designed to cover the true population parameter at a stated long-run rate, assuming the procedure's assumptions hold.

A common large-sample approximate interval for a mean is:

$$
\bar X \pm z_{1-\alpha/2}\frac{s}{\sqrt{n}}
$$

For a 95% interval, the standard normal critical value is approximately 1.96. For smaller samples under normal-model assumptions with unknown variance, a Student's \(t\) critical value is generally used.

A 95% confidence procedure means that if the sampling process and interval construction were repeated many times under the assumptions, approximately 95% of the resulting intervals would contain the fixed population parameter.

It is not strictly correct in frequentist statistics to say that a particular computed 95% interval has a 95% probability of containing the fixed parameter.

### 4.2 Confidence interval is not the data range

A confidence interval for a mean describes uncertainty about the estimated mean. It does not describe the range containing most individual observations.

A prediction interval is intended to describe uncertainty for a future individual observation and is generally wider than a confidence interval for the mean.

### 4.3 Reading an estimation plot

When a plot shows a point estimate and a 95% confidence interval:

- The point represents the estimated statistic.
- The interval represents uncertainty from the specified estimation procedure.
- Its width depends on sample size, variability, estimator, and method.
- Its interpretation depends on assumptions and sampling design.

Do not infer significance merely from visual overlap or non-overlap of two separate confidence intervals. If the target is a group difference, estimate the difference directly and construct an interval for that difference.

## 5. Bootstrap Resampling

### 5.1 Why bootstrap?

The sampling distribution of a statistic can be difficult to derive analytically. Bootstrap resampling approximates it by repeatedly drawing samples with replacement from the observed data.

Given a sample of size \(n\):

1. Draw a bootstrap sample of size \(n\) with replacement.
2. Calculate the statistic of interest.
3. Repeat the process many times.
4. Use the bootstrap statistic distribution to estimate uncertainty.

The bootstrap replicates are:

$$
\hat\theta^{*(1)},\hat\theta^{*(2)},\ldots,\hat\theta^{*(B)}
$$

where \(B\) is the number of resamples.

A simple percentile interval is:

$$
CI_{1-\alpha}=
\left[
Q_{\alpha/2}(\hat\theta^*),
Q_{1-\alpha/2}(\hat\theta^*)
\right]
$$

This is one bootstrap interval construction. Other methods, such as bias-corrected and accelerated (BCa) intervals, make additional adjustments.

### 5.2 Bootstrap assumptions and limitations

- The observed sample must be informative about the population sampling process.
- Resampling individual rows may be inappropriate for paired, clustered, longitudinal, or time-dependent data.
- The number of resamples affects Monte Carlo stability.
- Increasing the number of resamples can reduce simulation noise but increases computation.
- Bootstrap does not fix biased sampling, confounding, data leakage, or poor measurement.

### 5.3 Bootstrap in Seaborn

Seaborn's categorical and relational estimators can use bootstrap resampling to calculate confidence intervals.

```python
import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

sns.barplot(
    data=tips,
    x="day",
    y="total_bill",
    errorbar=("ci", 95),
    n_boot=2000,
    seed=42
)

plt.title("Mean total bill with 95% bootstrap confidence intervals")
plt.show()
```

The `seed` parameter makes the bootstrap simulation reproducible for a given environment and implementation.

## 6. Statistical Estimation with `sns.barplot()`

### 6.1 What does a bar plot estimate?

`sns.barplot()` calculates an aggregate statistic for each category and displays the estimate as a bar. By default, the estimator is the mean. The bar height represents the estimated statistic—not the number of observations.

```python
sns.barplot(
    data=tips,
    x="day",
    y="total_bill",
    errorbar=("ci", 95),
    n_boot=2000
)

plt.title("Mean total bill by day")
plt.ylabel("Mean total bill")
plt.show()
```

### 6.2 Choosing an estimator

The `estimator` parameter controls the statistic calculated for each category.

```python
import numpy as np

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.barplot(
    data=tips, x="day", y="total_bill",
    estimator="mean", errorbar=None, ax=axes[0]
)
axes[0].set_title("Mean total bill")

sns.barplot(
    data=tips, x="day", y="total_bill",
    estimator="median", errorbar=None, ax=axes[1]
)
axes[1].set_title("Median total bill")

plt.tight_layout()
plt.show()
```

Depending on the Seaborn version, a compatible callable such as `np.mean` or `np.median` may also be passed as the estimator.

### 6.3 Important `barplot()` parameters

| Parameter | Purpose |
|---|---|
| `estimator` | Statistic calculated for each category |
| `errorbar` | Uncertainty or variability interval |
| `n_boot` | Number of bootstrap resamples |
| `seed` | Random seed for reproducibility |
| `units` | Sampling-unit identifier for multilevel bootstrap |
| `capsize` | Width of error-bar caps |
| `order` | Category order |
| `hue` | Additional grouping |
| `dodge` | Separate hue groups |
| `orient` | Plot orientation |

### 6.4 Bar plot versus count plot

| Function | Bar height represents |
|---|---|
| `sns.barplot()` | An estimated statistic of a numerical variable |
| `sns.countplot()` | Number of observations in a category |

If the question is “How many customers are in each plan?”, use `countplot()`. If the question is “What is the average spend in each plan?”, use `barplot()`.

## 7. The `errorbar` Parameter

Modern Seaborn versions use `errorbar` to select an uncertainty or variability summary. Older versions used parameters such as `ci` and `errwidth`; do not mix examples across versions without checking the installed API.

### 7.1 Common settings

| Setting | Meaning |
|---|---|
| `errorbar=("ci", 95)` | 95% confidence interval |
| `errorbar=("pi", 95)` | 95% prediction interval |
| `errorbar=("se", 1)` | One standard error |
| `errorbar=("sd", 1)` | One standard deviation |
| `errorbar=None` | No error interval |

The numeric value controls the interval level or multiplier, depending on the selected method.

### 7.2 Confidence interval

```python
sns.barplot(
    data=tips,
    x="day",
    y="total_bill",
    errorbar=("ci", 95),
    n_boot=2000
)
plt.show()
```

### 7.3 Standard deviation

```python
sns.barplot(
    data=tips,
    x="day",
    y="total_bill",
    errorbar=("sd", 1)
)
plt.show()
```

This communicates the spread of observed values, rather than the precision of the estimated mean.

### 7.4 Standard error

```python
sns.barplot(
    data=tips,
    x="day",
    y="total_bill",
    errorbar=("se", 1)
)
plt.show()
```

This communicates estimated standard error. It is not automatically a 95% confidence interval.

### 7.5 Custom error interval

A callable can calculate a custom interval from observed values, subject to the installed Seaborn API.

```python
def percentile_interval(values):
    return np.percentile(values, [10, 90])

sns.barplot(
    data=tips,
    x="day",
    y="total_bill",
    errorbar=percentile_interval
)
plt.show()
```

This describes the selected empirical percentiles. Do not label it as a confidence interval unless it was constructed as one.

## 8. Point Plots with `sns.pointplot()`

### 8.1 Concept

A point plot displays estimates as points, often connected across categories. It is useful for comparing group estimates while emphasizing differences between category positions.

```python
sns.pointplot(
    data=tips,
    x="day",
    y="total_bill",
    errorbar=("ci", 95),
    capsize=0.15
)

plt.title("Estimated mean total bill by day")
plt.show()
```

### 8.2 Group comparisons with hue

```python
sns.pointplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex",
    errorbar=("ci", 95),
    dodge=0.25,
    capsize=0.1
)
plt.show()
```

The `dodge` parameter separates estimates for different hue groups to reduce overlap.

### 8.3 Point plot versus bar plot

| Property | Bar plot | Point plot |
|---|---|---|
| Main visual mark | Bar | Point |
| Estimate | Mean by default | Mean by default |
| Error intervals | Supported | Supported |
| Comparing patterns | Bar heights | Point positions and connected trends |
| Baseline emphasis | Stronger | Lower |

Point plots can make differences between estimates easier to compare because the viewer focuses on point positions rather than bar areas.

### 8.4 Connected categories require care

The line connecting category estimates is a visual guide. If categories are nominal and unordered, the line must not imply a continuous progression. Define a meaningful category order or use an unconnected representation.

## 9. Estimation in `sns.lineplot()`

Line plots can estimate a summary at each x-value when multiple observations share that x-value.

```python
flights = sns.load_dataset("flights")

sns.lineplot(
    data=flights,
    x="year",
    y="passengers",
    estimator="mean",
    errorbar=("ci", 95),
    n_boot=1000
)

plt.title("Estimated passenger trend by year")
plt.show()
```

The plot aggregates repeated observations at each x-value. The interval describes uncertainty in the estimated summary according to the selected procedure.

### 9.1 Disable aggregation

When you want to draw raw observations without aggregation:

```python
sns.lineplot(
    data=flights,
    x="year",
    y="passengers",
    estimator=None,
    errorbar=None
)
plt.show()
```

This is sensible only when the observations form a meaningful sequence. Multiple observations at each x-value can create a confusing connected path.

### 9.2 Grouped estimation over time

```python
sns.lineplot(
    data=longitudinal,
    x="week",
    y="score",
    hue="group",
    estimator="mean",
    errorbar=("ci", 95),
    n_boot=1000,
    marker="o"
)

plt.title("Mean score over time by group")
plt.show()
```

For repeated measurements from the same participants, observations are usually correlated. A simple row-level bootstrap may not preserve participant-level dependence. Consider participant-level or cluster-aware resampling, or an appropriate longitudinal model, when inferential conclusions are required.

## 10. Repeated Measures, Clustering, and `units`

### 10.1 Why dependence matters

Suppose each participant is measured at eight time points. Those measurements from one participant are usually correlated. Treating all participant-time rows as independent can underestimate uncertainty.

The data have a hierarchical structure:

- Level 1: repeated measurements.
- Level 2: participants or sampling units.

### 10.2 Multilevel bootstrap support

Some Seaborn estimation functions accept `units`, which can be used in multilevel bootstrap procedures.

```python
sns.lineplot(
    data=longitudinal,
    x="week",
    y="score",
    hue="group",
    units="subject",
    estimator="mean",
    errorbar=("ci", 95),
    n_boot=1000
)
plt.show()
```

This example assumes `subject` identifies sampling units in the data. Verify the exact behavior for the installed Seaborn version and data layout.

`units` does not turn a plot into a full repeated-measures model. For formal inference with complex dependence, use a suitable statistical model.

## 11. Interpreting Error Bars Correctly

### 11.1 Error-bar overlap

Overlapping 95% confidence intervals do not necessarily imply that the difference between two estimates is statistically insignificant. Non-overlapping intervals are also not a substitute for a direct test of the difference.

For a two-group comparison, the target may be:

$$
\Delta = \mu_1 - \mu_2
$$

The most relevant uncertainty display is often a confidence interval for \(\Delta\), not two separate intervals for \(\mu_1\) and \(\mu_2\).

### 11.2 Bootstrap the difference directly

For independent groups, resample each group and calculate the difference in means.

```python
def bootstrap_mean_difference(a, b, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(a)
    b = np.asarray(b)
    differences = np.empty(n_boot)

    for i in range(n_boot):
        a_star = rng.choice(a, size=len(a), replace=True)
        b_star = rng.choice(b, size=len(b), replace=True)
        differences[i] = a_star.mean() - b_star.mean()

    estimate = a.mean() - b.mean()
    interval = np.quantile(differences, [0.025, 0.975])
    return estimate, interval
```

This is a simple percentile bootstrap for independent samples. Paired or clustered data require a resampling strategy that preserves pairing or cluster structure.

### 11.3 Statistical precision versus practical importance

A small difference can be estimated precisely in a very large sample. A large difference can have a wide interval in a small or highly variable sample. Statistical precision and practical importance are different questions.

## 12. Practical Workflow: Selecting an Error Summary

1. Identify the target: individual values, a group mean, a median, a proportion, or a difference.
2. Decide whether you want to show spread or estimation uncertainty.
3. If showing individual variability, consider SD or a distribution plot.
4. If showing uncertainty in a mean, consider a confidence interval or SE.
5. If predicting a future individual value, use a prediction interval from an appropriate model.
6. Check whether observations are independent, paired, clustered, or repeated.
7. Select a resampling or analytical method consistent with the sampling design.
8. Label the interval in the plot or caption.
9. Report sample sizes.
10. Avoid using interval overlap as a substitute for a direct comparison.

## 13. Visual Reference Gallery

The following plots were generated with Seaborn from deterministic synthetic data. All six PNG files are included in the ZIP archive.

### 13.1 Bar plot with bootstrap confidence intervals

![Bar plot with confidence intervals](Seaborn_Chapter_10_Assets/barplot_bootstrap_ci.png)

### 13.2 Comparison of errorbar methods

![Errorbar method comparison](Seaborn_Chapter_10_Assets/errorbar_method_comparison.png)

### 13.3 Point estimates with confidence intervals

![Point plot estimates](Seaborn_Chapter_10_Assets/pointplot_estimates.png)

### 13.4 Estimated trend over time

![Line plot confidence intervals](Seaborn_Chapter_10_Assets/lineplot_ci_over_time.png)

### 13.5 Standard deviation versus confidence interval

![Standard deviation versus confidence interval](Seaborn_Chapter_10_Assets/sd_vs_confidence_interval.png)

### 13.6 Confidence interval precision and sample size

![Sample size and confidence interval width](Seaborn_Chapter_10_Assets/sample_size_ci_width.png)

## 14. Common Mistakes and Best Practices

| Mistake | Why it is problematic | Better practice |
|---|---|---|
| Calling every error bar a confidence interval | Error bars can represent SD, SE, PI, or custom ranges | Label the interval definition |
| Confusing SD and SE | They describe different sources of variation | State whether the goal is spread or precision |
| Interpreting a 95% CI as a range for 95% of observations | A CI for a mean is not an individual data range | Use a prediction interval or distribution plot |
| Assuming CI overlap is a formal significance test | Separate intervals do not directly estimate the difference | Plot or test the difference itself |
| Ignoring sample size | Precision depends partly on sample size | Show group counts |
| Ignoring repeated-measures dependence | Can understate uncertainty | Use cluster-aware methods or appropriate models |
| Using too few bootstrap resamples | Adds Monte Carlo noise | Increase `n_boot` and set a seed |
| Using a bar plot for raw distributions | Hides shape and individual values | Add a distribution plot or use point/box/violin plots |
| Connecting nominal categories as if continuous | Implies an artificial order | Use a meaningful order or unconnected points |
| Treating a narrow interval as practical importance | Precision does not equal effect size importance | Report effect size and context |

## 15. Code Reference: Estimation Functions

| Function | Typical use | Important parameters |
|---|---|---|
| `sns.barplot()` | Category-level estimate | `estimator`, `errorbar`, `n_boot`, `seed` |
| `sns.pointplot()` | Point estimates across categories | `estimator`, `errorbar`, `dodge`, `capsize` |
| `sns.lineplot()` | Estimated trend across ordered x-values | `estimator`, `errorbar`, `units`, `n_boot` |
| `sns.catplot()` | Figure-level categorical estimates | `kind`, `col`, `row`, `hue` |
| `sns.relplot()` | Figure-level relational estimates | `kind`, `hue`, `col`, `row` |

### 15.1 Reusable estimation plot function

```python
def plot_group_estimates(
    data,
    category,
    value,
    estimator="mean",
    errorbar=("ci", 95),
    kind="point"
):
    fig, ax = plt.subplots(figsize=(9, 6))

    if kind == "bar":
        sns.barplot(
            data=data,
            x=category,
            y=value,
            estimator=estimator,
            errorbar=errorbar,
            n_boot=2000,
            seed=42,
            ax=ax
        )
    elif kind == "point":
        sns.pointplot(
            data=data,
            x=category,
            y=value,
            estimator=estimator,
            errorbar=errorbar,
            n_boot=2000,
            capsize=0.12,
            ax=ax
        )
    else:
        raise ValueError("kind must be 'bar' or 'point'")

    ax.set(
        title=f"{estimator} of {value} by {category}",
        xlabel=category,
        ylabel=value
    )
    fig.tight_layout()
    return fig, ax
```

Usage:

```python
fig, ax = plot_group_estimates(
    experiment,
    category="treatment",
    value="outcome",
    estimator="mean",
    errorbar=("ci", 95),
    kind="point"
)
plt.show()
```

## 16. Exercises

### Conceptual Questions

1. Define population, sample, parameter, statistic, estimator, and estimate.
2. What is a sampling distribution?
3. Derive the standard error of the sample mean under independent observations.
4. Explain the difference between standard deviation and standard error.
5. What does a 95% confidence procedure mean in repeated sampling?
6. Why is a confidence interval for a mean not a range containing 95% of observations?
7. Explain bootstrap resampling.
8. What is the difference between a confidence interval and a prediction interval?
9. Why does confidence-interval overlap not provide a definitive test of a difference?
10. Why can repeated measurements require cluster-aware resampling?

### Coding Exercises

11. Use `sns.barplot()` to compare mean values across categories with 95% confidence intervals.
12. Change the estimator from mean to median and compare the estimates.
13. Compare `errorbar=("ci", 95)`, `("sd", 1)`, and `("se", 1)`.
14. Create a point plot with hue groups and dodge.
15. Plot a time trend using `lineplot()` with a confidence interval.
16. Disable aggregation using `estimator=None` and explain the result.
17. Change `n_boot` and observe computational cost and interval stability.
18. Set a fixed seed and verify reproducibility.
19. Calculate a bootstrap confidence interval for the difference in two independent means.
20. Create a faceted estimation plot for multiple groups.

### Analytical Exercises

21. Find a dataset with three or more groups and compare mean and median estimates.
22. Explain whether the plotted intervals represent variability or uncertainty.
23. Compare interval widths for groups with different sample sizes.
24. Identify a repeated-measures dataset and explain why row-level independence is questionable.
25. Write a short report that clearly labels every point estimate and error interval.

## 17. Mini-Project: Experimental Results and Uncertainty Report

### Objective

Analyze an experimental or observational dataset and communicate group estimates with appropriate uncertainty summaries.

### Dataset

Use a dataset with:
- A categorical group or treatment variable.
- A numerical outcome variable.
- Preferably a sample identifier or repeated-measures identifier.

### Requirements

1. Inspect sample sizes and missing observations by group.
2. Summarize mean, median, SD, and sample size.
3. Create a bar plot with a confidence interval.
4. Create a point plot with the same estimator and interval.
5. Compare SD, SE, and CI displays.
6. If the data are repeated or clustered, explain the dependence structure.
7. Estimate at least one group difference directly.
8. Report effect size, interval definition, and sample size.
9. Explain limitations and assumptions.
10. Avoid claiming causality unless the study design supports it.

### Deliverables

- Reproducible notebook or Python script.
- At least four labeled estimation visualizations.
- A group summary table.
- A written interpretation of uncertainty and effect size.
- A methods note describing the interval procedure.

### Evaluation Rubric

| Criterion | Weight |
|---|---:|
| Data validation and sample-size reporting | 15% |
| Correct estimator selection | 15% |
| Correct uncertainty interval interpretation | 25% |
| Appropriate comparison of groups | 20% |
| Statistical reasoning and limitations | 15% |
| Code quality and reproducibility | 10% |
| **Total** | **100%** |

## 18. Chapter Summary

Statistical estimation converts sample data into estimates of population quantities. Because estimates vary across samples, visualizing a point estimate without uncertainty can provide an incomplete picture.

Standard deviation describes variability among observations. Standard error describes estimated sampling variability of a statistic. Confidence intervals describe uncertainty using a procedure with a stated long-run coverage property, while prediction intervals address future individual observations.

Seaborn's `barplot()`, `pointplot()`, and `lineplot()` can calculate estimators and display uncertainty intervals. Their interpretation depends on the estimator, `errorbar` method, bootstrap settings, sample design, and whether observations are independent or clustered.

Always state what an error bar represents, report sample sizes, and estimate group differences directly when comparisons are the target.

## 19. Further Reading

- Seaborn tutorial — Statistical estimation and error bars: https://seaborn.pydata.org/tutorial/error_bars.html
- Seaborn documentation — `barplot`: https://seaborn.pydata.org/generated/seaborn.barplot.html
- Seaborn documentation — `pointplot`: https://seaborn.pydata.org/generated/seaborn.pointplot.html
- Seaborn documentation — `lineplot`: https://seaborn.pydata.org/generated/seaborn.lineplot.html
- Seaborn documentation — `catplot`: https://seaborn.pydata.org/generated/seaborn.catplot.html

