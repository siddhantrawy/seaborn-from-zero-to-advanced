# Chapter 18: Statistical Concepts Behind Seaborn

## Chapter promise

Understand the statistical ideas that Seaborn visualizations estimate or display—including distributions, sampling uncertainty, estimation, confidence intervals, regression, dependence, and categorical comparisons—so that plots are interpreted correctly rather than merely styled attractively.

## Learning Objectives

By the end of this chapter, you will be able to:

1. Distinguish descriptive statistics, population parameters, sample statistics, and statistical estimates.
2. Interpret histograms, KDE curves, ECDFs, and bivariate distributions.
3. Explain sampling distributions, standard deviation, standard error, confidence intervals, and bootstrap uncertainty.
4. Interpret Seaborn's estimators and error bars in categorical and relational plots.
5. Understand regression fits, residuals, uncertainty bands, and diagnostic plots.
6. Distinguish association, correlation, confounding, and causation.
7. Interpret categorical comparisons without confusing sample size, spread, and uncertainty.
8. Recognize common statistical assumptions and limitations behind Seaborn plots.

## 1. Why Statistical Foundations Matter

Seaborn is not only a plotting library. Many of its functions summarize data, estimate smooth distributions, fit models, or calculate uncertainty intervals. A chart may therefore display an estimate rather than a direct observation.

For example:

- `histplot()` groups observations into bins.
- `kdeplot()` estimates a smooth probability density.
- `ecdfplot()` displays the empirical cumulative distribution.
- `barplot()` estimates a summary statistic for each category.
- `lineplot()` may aggregate repeated observations at each x value.
- `regplot()` and `lmplot()` fit regression models.

A correct interpretation requires knowing what quantity is being displayed, how it was estimated, and which assumptions affect it.

## 2. Population, Sample, Parameter, and Statistic

A **population** is the complete set of units relevant to a research question. A **sample** is the subset actually observed.

| Term | Meaning | Example |
|---|---|---|
| Population | Complete target group | All customers in a defined market |
| Sample | Observed subset | 800 sampled customers |
| Parameter | Numerical population property | Population mean response, $\mu$ |
| Statistic | Numerical sample property | Sample mean, $\bar{x}$ |
| Estimator | Rule used to estimate a parameter | Sample mean as an estimator of $\mu$ |
| Estimate | Realized numerical result | Observed sample mean of 52.4 |

The sample mean is:

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n}x_i
$$

It is a statistic calculated from the observed sample. It estimates the population mean, but it is not guaranteed to equal that population parameter.

### 2.1 Descriptive Statistics

Common descriptive statistics include:

- Mean and median: measures of central tendency.
- Variance and standard deviation: measures of dispersion.
- Quantiles and IQR: measures of distribution position and spread.
- Minimum and maximum: observed extremes.
- Counts and proportions: summaries of categorical outcomes.

```python
summary = df.groupby("group")["y"].agg(
    count="count",
    mean="mean",
    median="median",
    std="std",
    minimum="min",
    maximum="max"
)
print(summary)
```

Use descriptive statistics to understand the sample before choosing a visualization or statistical model.

## 3. Distribution Concepts

A distribution describes how values occur across the range of a variable.

### 3.1 Probability Mass and Density

For a discrete random variable, a probability mass function assigns probability to each possible value:

$$
P(X=x)
$$

For a continuous random variable, a probability density function $f(x)$ describes probability density. Probabilities are areas:

$$
P(a \le X \le b) = \int_a^b f(x)\,dx
$$

A density value is not itself the probability of one exact continuous value. The total area under a valid density curve is 1.

### 3.2 Histogram

A histogram partitions the data range into bins and counts or normalizes observations within those bins.

```python
sns.histplot(data=df, x="y", bins=25, stat="count")
```

Changing the bin width changes the visual representation. Too few bins can hide structure; too many can emphasize random variation.

### 3.3 Kernel Density Estimation

KDE estimates a smooth density by placing a kernel around each observation and combining the contributions:

$$
\hat f_h(x) = \frac{1}{nh}\sum_{i=1}^{n}K\left(\frac{x-x_i}{h}\right)
$$

Here, $K$ is the kernel function and $h$ is the bandwidth.

- A smaller bandwidth produces a more variable, detailed curve.
- A larger bandwidth produces a smoother curve and can hide local structure.

```python
sns.kdeplot(data=df, x="y", hue="group", common_norm=False)
```

KDE is an estimate, not a direct display of observed values. It can behave poorly near boundaries, for discrete variables, or with very small samples.

### 3.4 Empirical Cumulative Distribution Function

The ECDF gives the fraction of observations less than or equal to a value:

$$
\hat F_n(x) = \frac{1}{n}\sum_{i=1}^{n}I(X_i\le x)
$$

```python
sns.ecdfplot(data=df, x="y", hue="group")
```

An ECDF is useful for comparing medians, quantiles, tails, and the proportion below a threshold without selecting histogram bins.

## 4. Sampling Distributions and the Central Limit Theorem

A sampling distribution is the distribution of a statistic across repeated samples drawn under the same sampling process.

If independent observations have population mean $\mu$ and finite variance $\sigma^2$, the sample mean has:

$$
E[\bar X] = \mu
$$

$$
\operatorname{Var}(\bar X) = \frac{\sigma^2}{n}
$$

Its standard error is:

$$
SE(\bar X) = \frac{\sigma}{\sqrt{n}}
$$

The Central Limit Theorem explains why, under appropriate conditions, the sampling distribution of a sample mean becomes approximately normal as sample size increases. It does not say that the original data themselves become normally distributed.

![Sampling distribution of the sample mean](Seaborn_Chapter_18_Assets/sampling_distribution_mean.png)

### 4.1 Standard Deviation vs Standard Error

| Quantity | What it measures | Typical interpretation |
|---|---|---|
| Standard deviation (SD) | Spread of individual observations | How variable are the data? |
| Standard error (SE) | Sampling variability of an estimator | How variable would the estimate be across repeated samples? |
| Confidence interval (CI) | Uncertainty interval for a parameter under a procedure | Which parameter values are compatible with the data and method? |

For independent observations with sample standard deviation $s$:

$$
SE(\bar X) = \frac{s}{\sqrt{n}}
$$

As sample size increases, the standard error usually decreases even when the underlying population spread remains unchanged.

## 5. Confidence Intervals and Error Bars

A confidence interval is produced by a procedure designed to cover the fixed population parameter at a specified long-run rate under its assumptions.

A 95% confidence procedure does not mean there is a 95% probability that the fixed parameter lies in this particular interval after the interval has been calculated. The 95% refers to the long-run coverage of the procedure under repeated sampling.

For a sample mean under a normal model with unknown variance, a conventional interval is:

$$
\bar{x} \pm t_{1-\alpha/2,n-1}\frac{s}{\sqrt{n}}
$$

### 5.1 What Error Bars Might Represent

Error bars are ambiguous unless their definition is stated.

| Error bar | Represents | Does not automatically represent |
|---|---|---|
| SD | Variation among observations | Uncertainty in the mean |
| SE | Estimated sampling variability of an estimator | Full data spread |
| CI | Interval from a confidence procedure | Range containing most observations |
| PI | Prediction uncertainty for a future observation | Confidence interval for the mean |

Seaborn's modern `errorbar` parameter supports several summaries, including `"sd"`, `"se"`, `"ci"`, `"pi"`, and custom functions or tuples depending on the plotting function and version.

```python
sns.pointplot(
    data=df,
    x="group",
    y="y",
    estimator="mean",
    errorbar=("ci", 95),
    capsize=.15
)
```

![Data spread and confidence intervals](Seaborn_Chapter_18_Assets/data_spread_vs_mean_ci.png)

The points show group means and the intervals show uncertainty in those estimates. The overlaid observations make it easier to see that uncertainty in a mean is not the same as the spread of individual values.

## 6. Bootstrap Estimation

The bootstrap estimates sampling uncertainty by repeatedly resampling observed units with replacement and recalculating a statistic.

For bootstrap replication $b$:

1. Draw a resample of size $n$ with replacement.
2. Calculate the statistic $\hat\theta^{*(b)}$.
3. Repeat many times.
4. Use the bootstrap distribution to estimate standard errors or interval endpoints.

A percentile interval uses bootstrap quantiles:

$$
CI_{1-\alpha} =
\left[
Q_{\alpha/2}(\hat\theta^*),
Q_{1-\alpha/2}(\hat\theta^*)
\right]
$$

This is one bootstrap interval method; other methods include basic, studentized, and bias-corrected and accelerated intervals.

### 6.1 Bootstrap Difference Between Two Means

```python
rng = np.random.default_rng(42)

a = df.loc[df["group"] == "A", "y"].to_numpy()
b = df.loc[df["group"] == "B", "y"].to_numpy()

boot_diff = []
for _ in range(3000):
    a_star = rng.choice(a, size=len(a), replace=True)
    b_star = rng.choice(b, size=len(b), replace=True)
    boot_diff.append(b_star.mean() - a_star.mean())

ci_low, ci_high = np.quantile(boot_diff, [0.025, 0.975])
```

![Bootstrap distribution of difference in means](Seaborn_Chapter_18_Assets/bootstrap_difference_means.png)

Bootstrap validity depends on the sampling design. Resampling individual rows is not appropriate for every dataset. Clustered, paired, time-series, and stratified data may require a resampling scheme that preserves the dependence or design structure.

## 7. Statistical Estimation in Seaborn

Several Seaborn functions estimate a summary rather than showing every observation.

### 7.1 Barplot

`barplot()` typically estimates a statistic for each category and displays uncertainty intervals.

```python
sns.barplot(
    data=df,
    x="group",
    y="y",
    estimator="mean",
    errorbar=("ci", 95),
    capsize=.12
)
```

A bar height is not necessarily a count. State whether it represents a mean, median, sum, or another estimator.

### 7.2 Pointplot

`pointplot()` emphasizes point estimates and comparisons between categories.

```python
sns.pointplot(
    data=df,
    x="group",
    y="y",
    estimator="mean",
    errorbar=("ci", 95),
    dodge=.25
)
```

### 7.3 Lineplot Aggregation

If multiple observations share an x value, `lineplot()` may aggregate them using an estimator and display uncertainty.

```python
sns.lineplot(
    data=df,
    x="x",
    y="y",
    hue="group",
    estimator="mean",
    errorbar=("ci", 95)
)
```

Use `estimator=None` when you intend to draw individual trajectories rather than an aggregate estimate. For repeated measures, consider the role of subject identifiers and the `units` parameter.

## 8. Regression: Model, Fit, and Residuals

A simple linear regression model is:

$$
Y_i = \beta_0 + \beta_1X_i + \varepsilon_i
$$

where $\beta_0$ is the intercept, $\beta_1$ is the slope, and $\varepsilon_i$ is the error term.

The fitted value is:

$$
\hat Y_i = \hat\beta_0 + \hat\beta_1X_i
$$

The residual is:

$$
e_i = Y_i - \hat Y_i
$$

A regression line summarizes a model-based relationship. It does not prove that changing $X$ causes a change in $Y$.

```python
sns.regplot(data=df, x="x", y="y", ci=95)
```

### 8.1 Confidence Band vs Prediction Interval

A confidence band concerns uncertainty in the estimated conditional mean response. A prediction interval concerns the range for a future individual response and is generally wider because it includes both uncertainty in the mean estimate and individual residual variation.

Do not interpret the default regression confidence band as a prediction interval.

### 8.2 Residual Diagnostics

Residual plots help reveal violations or weaknesses in a model:

- Curvature can indicate nonlinearity.
- A funnel shape can indicate non-constant variance.
- Clusters can indicate omitted groups or structure.
- Extreme residuals can identify unusual observations.

![Residual plot with changing variance](Seaborn_Chapter_18_Assets/residual_heteroscedasticity.png)

A residual plot is a diagnostic aid, not a complete validation procedure. Also inspect model assumptions, influential observations, data collection, and out-of-sample performance.

## 9. Correlation, Association, and Confounding

Correlation measures the strength and direction of a particular form of association. Pearson's correlation coefficient measures linear association:

$$
r_{XY} =
\frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}
$$

A correlation near zero does not rule out nonlinear dependence. A large correlation does not establish causation.

### 9.1 Confounding

A confounder is a variable related to both the exposure and outcome that can distort an observed association if not handled appropriately.

![Marginal relationship and stratified confounding view](Seaborn_Chapter_18_Assets/correlation_confounding.png)

The left panel shows a marginal association. The right panel separates observations by a third variable. Stratification can reveal structure hidden by aggregation, but it does not by itself establish a causal effect.

### 9.2 Simpson's Paradox

An association observed within several groups can differ from, or even reverse in, the aggregated data because group sizes and group-specific distributions differ. Always inspect important subgroups when a pooled visualization may conceal heterogeneous structure.

## 10. Binary Outcomes and Probability Calibration

A binary outcome takes values such as 0 and 1. A logistic regression model represents conditional event probability as:

$$
P(Y=1\mid X=x) =
\frac{1}{1+\exp[-(\beta_0+\beta_1x)]}
$$

A calibration plot compares predicted probabilities with observed event frequencies. If predictions are well calibrated, groups assigned an average probability near 0.7 should experience the event at approximately 70% frequency over an adequate evaluation sample.

![Probability calibration plot](Seaborn_Chapter_18_Assets/probability_calibration.png)

Calibration is different from discrimination. A model can rank cases well but produce probabilities that are systematically too high or too low. Evaluate both when probabilities inform decisions.

## 11. Categorical Comparisons and Distribution Shape

Different categorical plot types answer different questions:

| Plot | Statistical information emphasized |
|---|---|
| `countplot()` | Number of observations in each category |
| `barplot()` | Estimated summary statistic and uncertainty |
| `pointplot()` | Category estimates and comparisons |
| `boxplot()` | Median, quartiles, IQR, and potential outliers |
| `violinplot()` | Smoothed distribution shape |
| `stripplot()` | Individual observations |
| `swarmplot()` | Individual observations with collision-aware placement |

A boxplot's whiskers are not necessarily the minimum and maximum. In the conventional Tukey rule, whiskers extend to the most extreme observations within 1.5 IQR of the quartiles; points beyond are plotted individually.

A violin plot depends on KDE estimation. Its shape is affected by bandwidth, support, normalization, and sample size.

## 12. Missing Data, Dependence, and Sampling Design

Statistical interpretation can fail when data structure is ignored.

### 12.1 Missingness

Common missing-data mechanisms are:

- MCAR: missing completely at random.
- MAR: missing at random conditional on observed variables.
- MNAR: missingness depends on unobserved values or mechanisms.

A plot of complete cases describes the observed subset. It may not represent the intended population if missingness is informative.

### 12.2 Independent vs Dependent Observations

Many conventional standard errors assume independent sampling units. Repeated measurements from the same person, household, device, or site are not generally independent.

When observations are clustered or repeated, consider:

- Aggregating at the correct unit when appropriate.
- Cluster-aware uncertainty estimation.
- Paired or repeated-measures methods.
- Mixed-effects or hierarchical models.
- Resampling whole clusters rather than individual rows.

### 12.3 Sampling Bias

A very large sample can still give a misleading picture if it is selected in a biased way. Sample size does not repair systematic coverage or nonresponse problems.

## 13. Statistical Interpretation Checklist

Before interpreting a Seaborn plot, ask:

1. What population or process is the analysis intended to describe?
2. What is the observational unit?
3. Are observations independent, paired, repeated, or clustered?
4. Does the plot show raw observations, an estimate, or a model fit?
5. What estimator is used?
6. What do the error bars represent?
7. How are missing observations handled?
8. Are groups comparable in size and composition?
9. Could confounding or selection bias explain the pattern?
10. Are the assumptions appropriate for the data and question?

## 14. Practical Exercises

1. Calculate sample mean, median, variance, and standard deviation for a numeric feature.
2. Explain the difference between a sample statistic and a population parameter.
3. Plot a histogram using count, probability, and density normalization.
4. Compare a KDE with multiple bandwidth settings.
5. Use an ECDF to estimate the fraction of values below a threshold.
6. Simulate sampling distributions for several sample sizes.
7. Explain why the standard error decreases as sample size increases.
8. Overlay observations and confidence intervals for group means.
9. Compare SD, SE, CI, and PI in a written interpretation.
10. Implement a percentile bootstrap interval for one mean.
11. Bootstrap the difference between two group means.
12. Compare a bootstrap interval with a parametric interval.
13. Explain when row-wise bootstrap resampling is inappropriate.
14. Compare `barplot()` and `pointplot()` for the same estimator.
15. Turn off aggregation in a line plot and explain the difference.
16. Fit a regression line and inspect its residuals.
17. Construct a residual plot that reveals heteroscedasticity.
18. Explain why a confidence band is not a prediction interval.
19. Compare Pearson and Spearman correlation on a nonlinear relationship.
20. Create an example where a confounder changes the interpretation of a marginal association.
21. Explain Simpson's paradox with a grouped dataset.
22. Plot observed event rates against predicted probabilities.
23. Compare calibration and discrimination conceptually.
24. Simulate clustered observations and compare naive with cluster-aware uncertainty.
25. Write a statistical interpretation checklist for a real dataset.

## 15. Mini-Project: Statistical Audit of an Exploratory Analysis

**Goal:** Produce an EDA report that distinguishes observed data from statistical estimates and avoids unsupported conclusions.

**Tasks:**

1. Choose a dataset with numeric, categorical, and—if available—binary variables.
2. Define the observational unit and target population.
3. Document missingness and sampling limitations.
4. Plot distributions using histograms, KDEs, and ECDFs.
5. Compare groups using raw observations and estimated summaries.
6. Explicitly define every error bar.
7. Bootstrap at least one statistic, respecting the data's sampling structure.
8. Fit a simple regression and inspect residual diagnostics.
9. Check for possible confounding by a third variable.
10. If a probability model is available, assess calibration.
11. Write conclusions that distinguish descriptive association from causal claims.

**Deliverables:** Reproducible notebook, figures, statistical methods note, limitations section, and concise findings report.

## 16. Summary

- A visualization may show observations, estimates, or model-based quantities; identify which one it represents.
- Histograms, KDEs, and ECDFs describe distributions using different constructions.
- Sampling distributions explain standard errors and confidence intervals.
- SD measures data spread; SE measures estimator variability; CI and PI answer different uncertainty questions.
- Bootstrap methods estimate uncertainty by resampling, but the resampling design must respect dependence and sampling structure.
- Seaborn's statistical plots may aggregate observations or fit models.
- Regression and correlation describe relationships, not automatically causal effects.
- Confounding, missingness, dependence, and sampling bias can materially change interpretation.

## Further Reading

- [Seaborn: Statistical estimation and error bars](https://seaborn.pydata.org/tutorial/error_bars.html)
- [Seaborn: Distribution plots](https://seaborn.pydata.org/tutorial/distributions.html)
- [Seaborn: Regression plots](https://seaborn.pydata.org/tutorial/regression.html)
- [NIST/SEMATECH e-Handbook of Statistical Methods](https://www.itl.nist.gov/div898/handbook/)
- [SciPy statistical functions](https://docs.scipy.org/doc/scipy/reference/stats.html)
- [Matplotlib plotting API](https://matplotlib.org/stable/plot_types/index.html)
