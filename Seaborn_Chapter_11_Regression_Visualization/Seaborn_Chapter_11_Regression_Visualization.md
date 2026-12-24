# Chapter 11: Regression Visualization

## Chapter Promise

By the end of this chapter, you will be able to visualize relationships between numerical variables, fit and compare regression curves, inspect residual patterns, and communicate what a regression visualization can—and cannot—tell you.

## Learning Objectives

After completing this chapter, you will be able to:

1. Explain the purpose of regression visualization in exploratory data analysis.
2. Distinguish correlation, regression, prediction, and causation.
3. Use `sns.regplot()` and `sns.lmplot()` for linear regression visualization.
4. Interpret fitted regression lines and confidence bands correctly.
5. Fit polynomial, robust, and LOWESS-smoothed relationships.
6. Visualize binary outcomes using logistic regression.
7. Use residual plots to identify model misspecification and diagnostic patterns.
8. Understand regression-related parameters such as `order`, `robust`, `lowess`, `logistic`, `ci`, `n_boot`, `truncate`, and `x_bins`.
9. Select an appropriate regression visualization for a dataset.
10. Build a reproducible regression EDA workflow without overclaiming model validity.

## 1. Introduction to Regression Visualization

Regression visualization is used to explore and communicate how an outcome variable changes in relation to one or more predictor variables. It combines observed data points with a fitted curve or line that summarizes a modeled relationship.

For example, consider the relationship between study hours and assessment score. A scatter plot shows individual observations. A regression line summarizes the average linear trend, while a confidence band communicates uncertainty around the estimated regression function.

Regression visualization is useful for:

- Detecting linear and nonlinear patterns.
- Identifying outliers and influential observations.
- Comparing relationships across groups.
- Exploring whether variance changes across predictor values.
- Checking whether a simple model is plausible before formal modeling.
- Communicating fitted trends to technical and non-technical audiences.

**Important:** A visually strong regression relationship does not establish causality. Confounding, selection bias, measurement error, reverse causation, and study design all matter.

## 2. Regression Foundations

### 2.1 Predictor and response variables

A regression problem commonly distinguishes:

- **Predictor / independent variable:** The variable used to explain or predict another variable.
- **Response / dependent variable:** The outcome being modeled.

For a simple linear relationship:

$$
Y_i = \beta_0 + \beta_1 X_i + \epsilon_i
$$

where:

| Symbol | Meaning |
|---|---|
| \(Y_i\) | Observed response for observation \(i\) |
| \(X_i\) | Predictor value |
| \(\beta_0\) | Intercept |
| \(\beta_1\) | Slope |
| \(\epsilon_i\) | Error term |

The fitted value is:

$$
\hat Y_i = \hat\beta_0 + \hat\beta_1 X_i
$$

The residual is the difference between the observed response and fitted response:

$$
e_i = Y_i - \hat Y_i
$$

### 2.2 Interpreting slope and intercept

In a simple linear model:

- The slope describes the expected change in the response for a one-unit increase in the predictor.
- The intercept is the fitted response when the predictor equals zero.
- The intercept may have no practical meaning if zero is outside the observed or meaningful predictor range.

A slope is expressed in response units per predictor unit. Always include units and context when interpreting it.

### 2.3 Regression versus correlation

| Concept | Correlation | Regression |
|---|---|---|
| Main purpose | Quantify strength and direction of association | Model response as a function of predictors |
| Variable roles | Symmetric | Predictor and response roles are defined |
| Output | Correlation coefficient | Fitted parameters and predictions |
| Units | Unitless for Pearson correlation | Coefficients have units |
| Causality | Does not establish causality | Does not establish causality by itself |

Correlation and regression are related, but they answer different questions.

## 3. `sns.regplot()`: The Core Regression Plot

### 3.1 Basic syntax

`regplot()` draws a scatter plot and fits a regression model to the plotted data.

```python
import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

sns.regplot(
    data=tips,
    x="total_bill",
    y="tip",
    ci=95,
    scatter_kws={"alpha": 0.5},
    line_kws={"linewidth": 2}
)

plt.title("Regression relationship between bill and tip")
plt.xlabel("Total bill")
plt.ylabel("Tip")
plt.show()
```

The scatter points show observed data. The fitted line summarizes the estimated relationship. The shaded band is a confidence interval for the estimated regression relationship under the method used by Seaborn.

### 3.2 Important `regplot()` parameters

| Parameter | Purpose |
|---|---|
| `data` | DataFrame or compatible data source |
| `x`, `y` | Predictor and response variables |
| `ci` | Confidence interval level; `None` disables the band |
| `n_boot` | Number of bootstrap resamples for uncertainty estimation |
| `seed` | Random seed for reproducibility |
| `order` | Polynomial degree |
| `logistic` | Fit a logistic regression curve |
| `lowess` | Fit a LOWESS smoother |
| `robust` | Use robust regression |
| `truncate` | Restrict the fit line to the data range |
| `x_bins` | Bin x-values for visual aggregation |
| `x_estimator` | Summarize y-values within x bins |
| `scatter` | Show or hide scatter points |
| `fit_reg` | Show or hide the fitted regression |
| `scatter_kws` | Matplotlib scatter keyword arguments |
| `line_kws` | Matplotlib line keyword arguments |

The exact supported arguments can vary across Seaborn versions. Check the installed version and API documentation before relying on version-specific behavior.

### 3.3 Confidence band is not a prediction interval

The default regression confidence band describes uncertainty in the estimated regression function. It is not a prediction interval for individual future observations.

A prediction interval must account for both uncertainty in the estimated mean relationship and residual variation for a new observation. It is generally wider.

Do not label the default `regplot()` band as a prediction interval.

## 4. `sns.lmplot()`: Figure-Level Regression Visualization

### 4.1 Axes-level versus figure-level functions

`regplot()` is an axes-level function: it draws on one Matplotlib `Axes`.

`lmplot()` is a figure-level function: it creates and manages a `FacetGrid`, allowing regression plots to be split by categories or arranged in panels.

```python
sns.lmplot(
    data=tips,
    x="total_bill",
    y="tip",
    hue="sex",
    height=5,
    aspect=1.3,
    ci=95,
    scatter_kws={"alpha": 0.4}
)

plt.show()
```

The `hue` semantic fits and distinguishes regression relationships for different groups.

### 4.2 Faceting with `col` and `row`

```python
sns.lmplot(
    data=tips,
    x="total_bill",
    y="tip",
    col="time",
    row="sex",
    height=3.5,
    aspect=1.15,
    ci=95,
    scatter_kws={"alpha": 0.35}
)

plt.show()
```

Faceting helps compare relationships without placing every group into one crowded axes.

### 4.3 Choosing between `regplot()` and `lmplot()`

| Requirement | Recommended function |
|---|---|
| Add a regression fit to an existing axes | `sns.regplot()` |
| Use a Matplotlib axes layout you control | `sns.regplot()` |
| Fit separate lines by hue | `sns.lmplot()` |
| Create row/column regression facets | `sns.lmplot()` |
| Integrate with a custom Matplotlib figure | `sns.regplot()` |

`lmplot()` returns a `FacetGrid`, not a Matplotlib `Axes`.

## 5. Linear Regression Visualization

### 5.1 Ordinary least squares intuition

For simple linear regression, ordinary least squares (OLS) selects coefficients that minimize the sum of squared residuals:

$$
SSE = \sum_{i=1}^{n}(Y_i-\hat Y_i)^2
$$

The fitted line is the line that minimizes this objective for the observed training data.

### 5.2 Interpreting a fitted line

A fitted line summarizes the average linear trend. It does not imply:

- Every observation lies near the line.
- The relationship is causal.
- The model is valid outside the observed predictor range.
- The residuals satisfy model assumptions.
- The model will predict accurately on unseen data.

Always inspect the scatter distribution and diagnostics, not only the line.

### 5.3 `truncate` and extrapolation

By default, Seaborn generally limits the regression line to the range of observed predictor values. The `truncate` option controls this behavior.

Extrapolating a fitted line far beyond the observed data range is risky because the relationship may change outside the sampled region.

## 6. Polynomial Regression Visualization

### 6.1 When a straight line is inadequate

Some relationships are curved. Polynomial regression adds powers of the predictor:

$$
Y = \beta_0 + \beta_1X + \beta_2X^2 + \cdots + \beta_dX^d + \epsilon
$$

The `order` parameter in `regplot()` specifies the polynomial degree.

### 6.2 Quadratic fit

```python
sns.regplot(
    data=df,
    x="x",
    y="y",
    order=2,
    ci=95,
    scatter_kws={"alpha": 0.4}
)
plt.show()
```

### 6.3 Compare degrees

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for degree, ax in zip([1, 2, 5], axes):
    sns.regplot(
        data=df,
        x="x",
        y="y",
        order=degree,
        ci=None,
        scatter_kws={"alpha": 0.3, "s": 18},
        ax=ax
    )
    ax.set_title(f"Polynomial degree = {degree}")

plt.tight_layout()
plt.show()
```

Higher polynomial degrees can fit complex curves but may overfit and behave erratically near boundaries. Compare model performance on held-out data rather than choosing a degree based only on visual fit.

## 7. Robust Regression Visualization

### 7.1 Why robust regression?

Ordinary least squares squares residuals. Large residuals can therefore have substantial influence on the fitted line.

Robust regression methods reduce sensitivity to some outliers by using alternative fitting procedures or loss functions.

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.regplot(
    data=df,
    x="x",
    y="y",
    robust=False,
    ci=None,
    ax=axes[0]
)
axes[0].set_title("Ordinary regression")

sns.regplot(
    data=df,
    x="x",
    y="y",
    robust=True,
    ci=None,
    ax=axes[1]
)
axes[1].set_title("Robust regression")

plt.tight_layout()
plt.show()
```

### 7.2 Important cautions

- An unusual observation is not automatically an error.
- Outliers may represent important real cases, data quality problems, or a different population.
- Robust regression does not make all outliers harmless.
- Investigate influential observations and domain context before removing data.
- Robust regression is not a replacement for checking model assumptions.

## 8. LOWESS: Locally Weighted Regression

### 8.1 Concept

LOWESS (locally weighted scatterplot smoothing) fits local relationships around points along the predictor axis. Nearby observations receive greater weight when estimating each local fit.

It is useful for exploring nonlinear patterns when a single global polynomial may be inappropriate.

```python
sns.regplot(
    data=df,
    x="x",
    y="y",
    lowess=True,
    scatter_kws={"alpha": 0.35},
    line_kws={"linewidth": 2}
)
plt.show()
```

### 8.2 LOWESS versus polynomial regression

| Feature | Polynomial regression | LOWESS |
|---|---|---|
| Model form | Global polynomial | Local weighted fits |
| Main control | Polynomial degree | Smoothing span in LOWESS implementation |
| Extrapolation | Polynomial may extend mathematically | Usually intended for interpolation over observed range |
| Interpretability | Coefficients can be interpreted, with care | Primarily exploratory |
| Main risk | High-degree overfitting | Over/under-smoothing |

LOWESS is often useful for exploratory analysis, but its curve should not automatically be treated as a deployable predictive model.

## 9. Logistic Regression Visualization

### 9.1 Binary response

When the response is binary, ordinary linear regression can produce fitted values outside the interval from 0 to 1. Logistic regression models the probability of a positive outcome.

The logistic function is:

$$
P(Y=1\mid X)=\frac{1}{1+e^{-(\beta_0+\beta_1X)}}
$$

The output is constrained to the interval \([0,1]\).

### 9.2 Seaborn logistic fit

```python
sns.regplot(
    data=df,
    x="feature",
    y="binary_target",
    logistic=True,
    ci=95,
    scatter_kws={"alpha": 0.25}
)
plt.ylabel("Observed outcome / fitted probability")
plt.show()
```

For logistic regression visualization, Seaborn relies on statistical functionality from optional dependencies such as `statsmodels`. Install the required dependency if the call reports that it is unavailable.

### 9.3 Interpretation

- Points at 0 and 1 are observed binary outcomes.
- The fitted curve estimates the conditional probability of outcome 1.
- The curve is not a classification threshold.
- A threshold such as 0.5 is a separate decision rule and depends on the application.
- Evaluate predictive performance using suitable validation data and metrics.

## 10. Residual Visualization with `sns.residplot()`

### 10.1 What is a residual?

A residual is the difference between an observed value and its fitted value:

$$
e_i=Y_i-\hat Y_i
$$

Residual plots help identify patterns that the fitted model has not captured.

```python
sns.residplot(
    data=df,
    x="predictor",
    y="response",
    lowess=True,
    scatter_kws={"alpha": 0.4}
)

plt.axhline(0, linestyle="--")
plt.title("Residuals versus predictor")
plt.show()
```

### 10.2 What to look for

| Residual pattern | Possible interpretation |
|---|---|
| Random cloud around zero | No obvious systematic pattern |
| Curved pattern | Nonlinearity or missing functional form |
| Funnel-shaped spread | Heteroscedasticity |
| Clusters or bands | Missing groups, discrete structure, or omitted variables |
| Extreme isolated residuals | Potential outliers or data issues |
| Time-ordered pattern | Autocorrelation or temporal structure |

A residual plot is a diagnostic aid, not a complete model validation procedure.

### 10.3 Residuals and assumptions

For classical linear-model inference, assumptions may include linearity in parameters, independent errors, appropriate error variance, and distributional assumptions for certain inferential procedures. The exact assumptions depend on the model and inferential goal.

A visually random residual plot does not prove that every assumption is satisfied.

## 11. Binned Regression and Aggregated Relationships

When many observations overlap, a scatter plot can become difficult to read. `regplot()` offers `x_bins` and `x_estimator` for visual summaries of y-values across x regions.

```python
sns.regplot(
    data=df,
    x="x",
    y="y",
    x_bins=12,
    x_estimator=np.mean,
    fit_reg=False
)
plt.show()
```

This can reduce overplotting, but binning discards within-bin detail. It is a visualization strategy, not a replacement for modeling the original observations.

## 12. Regression Visualization with Groups

### 12.1 Separate regression lines

Use `lmplot()` when you want separate regression fits by a categorical variable.

```python
sns.lmplot(
    data=df,
    x="feature",
    y="target",
    hue="segment",
    ci=95,
    height=5,
    aspect=1.3
)
plt.show()
```

### 12.2 Faceted regression

```python
sns.lmplot(
    data=df,
    x="feature",
    y="target",
    col="region",
    row="segment",
    height=3.5,
    aspect=1.1,
    ci=95
)
plt.show()
```

### 12.3 Compare slopes carefully

Different-looking fitted lines do not automatically establish a statistically meaningful interaction. To formally test whether slopes differ, fit a model with an interaction term and examine its estimate and uncertainty.

For example:

$$
Y=\beta_0+\beta_1X+\beta_2G+\beta_3(XG)+\epsilon
$$

The interaction coefficient \(\beta_3\) represents the change in slope associated with group \(G\), under the model's coding and assumptions.

## 13. Visual Reference Gallery

The following six plots were generated with Seaborn using reproducible synthetic datasets. They are included in the ZIP archive under `Seaborn_Chapter_11_Assets/`.

### 13.1 Linear regression fit and confidence band

![Linear regression fit](Seaborn_Chapter_11_Assets/regplot_linear_fit.png)

### 13.2 Separate regression fits by group

![Grouped regression](Seaborn_Chapter_11_Assets/lmplot_group_regression.png)

### 13.3 Polynomial regression comparison

![Polynomial regression comparison](Seaborn_Chapter_11_Assets/polynomial_regression_comparison.png)

### 13.4 Ordinary versus robust regression

![Robust regression comparison](Seaborn_Chapter_11_Assets/robust_regression_outliers.png)

### 13.5 Residual diagnostic plot

![Residual diagnostic plot](Seaborn_Chapter_11_Assets/residual_diagnostic.png)

### 13.6 Logistic regression fit

![Logistic regression fit](Seaborn_Chapter_11_Assets/logistic_regression_fit.png)

## 14. Common Mistakes and Best Practices

| Mistake | Why it is problematic | Better practice |
|---|---|---|
| Treating association as causation | A regression line does not remove confounding | Use a defensible causal design and assumptions |
| Calling a confidence band a prediction interval | They represent different uncertainties | Label the band accurately |
| Extrapolating far beyond observed x-values | The relationship may change outside the data range | Restrict interpretation to supported regions |
| Ignoring residual patterns | The model may be misspecified | Inspect residual diagnostics |
| Using high-degree polynomials automatically | Can overfit and oscillate | Compare simpler models and validate out of sample |
| Removing every outlier | May discard valid and important observations | Investigate before changing the data |
| Comparing slopes by eye only | Visual differences are not a formal interaction test | Fit and evaluate an interaction model |
| Using linear regression for a binary target | Predictions can fall outside 0–1 | Consider logistic regression |
| Ignoring overplotting | Dense points hide the data distribution | Use transparency, binning, or faceting |
| Interpreting LOWESS as a predictive model | It is primarily a flexible smoother | Validate a separate predictive model |

## 15. Practical Regression EDA Workflow

1. Identify the response and predictor variables.
2. Check data types, missing values, duplicates, and invalid values.
3. Draw a scatter plot before fitting a model.
4. Inspect range, clusters, outliers, and possible nonlinear structure.
5. Fit a simple linear regression as a baseline.
6. Inspect the confidence band and remember it is not a prediction interval.
7. Compare group-specific relationships if a meaningful category exists.
8. Try a polynomial or LOWESS smoother only when the scatter suggests curvature.
9. Inspect residuals and variance patterns.
10. Investigate influential observations instead of deleting them automatically.
11. Validate predictive models on held-out data.
12. Report the model form, sample size, uncertainty method, and limitations.

## 16. Reusable Regression Plot Function

```python
def regression_plot(
    data,
    x,
    y,
    order=1,
    robust=False,
    lowess=False,
    ci=95
):
    fig, ax = plt.subplots(figsize=(9, 6))

    sns.regplot(
        data=data,
        x=x,
        y=y,
        order=order,
        robust=robust,
        lowess=lowess,
        ci=ci,
        scatter_kws={"alpha": 0.45, "s": 24},
        line_kws={"linewidth": 2},
        ax=ax
    )

    ax.set(
        title=f"Regression visualization: {y} versus {x}",
        xlabel=x,
        ylabel=y
    )
    fig.tight_layout()
    return fig, ax
```

Usage:

```python
fig, ax = regression_plot(
    data=tips,
    x="total_bill",
    y="tip",
    order=1,
    ci=95
)
plt.show()
```

Do not combine mutually incompatible fit modes such as polynomial `order`, `robust`, `lowess`, and `logistic` without checking the function's documented constraints. Choose the fit method that matches the question.

## 17. Exercises

### Conceptual Questions

1. Define predictor, response, fitted value, residual, intercept, and slope.
2. Explain the difference between correlation and regression.
3. Why does a regression relationship not establish causation?
4. What does the slope represent in simple linear regression?
5. Explain the difference between a confidence band and a prediction interval.
6. What objective does ordinary least squares minimize?
7. Why can polynomial regression overfit?
8. What is robust regression and when might it be useful?
9. Explain the purpose of LOWESS.
10. Why is logistic regression suitable for binary outcomes?
11. What does a residual represent?
12. Describe three patterns that can appear in a residual plot.

### Coding Exercises

13. Use `sns.regplot()` to visualize a numerical relationship.
14. Change the confidence interval from 95 to 90 and compare the band.
15. Use `sns.lmplot()` to fit separate lines for a categorical hue variable.
16. Create a 2 × 2 faceted regression plot using `row` and `col`.
17. Compare polynomial degrees 1, 2, and 3.
18. Compare ordinary and robust regression after inspecting outliers.
19. Fit a LOWESS curve and explain the shape.
20. Use logistic regression visualization for a binary target.
21. Create a residual plot with a LOWESS diagnostic curve.
22. Use `x_bins` to reduce overplotting and compare with the raw scatter.
23. Create a regression plot with `scatter=False` or `fit_reg=False` as appropriate.
24. Build a reusable plotting function with configurable fit settings.

### Analytical Exercises

25. Find a dataset where a linear fit is visibly inadequate and explain why.
26. Identify whether a dataset exhibits heteroscedasticity.
27. Compare group-specific slopes and explain why a formal interaction model may be needed.
28. Identify an influential observation and describe how it affects the fitted line.
29. Write a concise regression EDA report that separates observations, model estimates, and causal claims.

## 18. Mini-Project: Regression Relationship and Diagnostic Report

### Objective

Produce a reproducible regression visualization report for a real or realistic dataset.

### Dataset Requirements

Choose a dataset with:
- One numerical response variable.
- At least one numerical predictor.
- Preferably one categorical grouping variable.
- Enough observations to inspect the relationship meaningfully.

### Tasks

1. Validate data types, missing values, and sample size.
2. Visualize the raw predictor-response relationship.
3. Fit a simple linear regression visualization.
4. Add a confidence band and explain its meaning.
5. Compare the linear fit with a polynomial or LOWESS smoother if justified.
6. Compare group-specific relationships where relevant.
7. Generate a residual diagnostic plot.
8. Identify possible outliers, influential points, or changing variance.
9. If the response is binary, use logistic regression visualization instead of ordinary linear regression.
10. Write limitations and avoid unsupported causal claims.

### Deliverables

- Reproducible Python script or notebook.
- At least five labeled regression visualizations.
- Short data-quality summary.
- Interpretation of fitted trends and residual patterns.
- A limitations section distinguishing association, prediction, and causation.

### Evaluation Rubric

| Criterion | Weight |
|---|---:|
| Data validation and problem framing | 15% |
| Appropriate regression visualization | 20% |
| Correct interpretation of fitted relationships | 20% |
| Residual analysis and diagnostics | 20% |
| Reproducibility and code quality | 10% |
| Limitations and communication | 15% |
| **Total** | **100%** |

## 19. Chapter Summary

Regression visualization combines observed data with a fitted relationship to explore how a response changes with one or more predictors. Seaborn provides `regplot()` for axes-level regression plots and `lmplot()` for figure-level grouped and faceted regression plots.

The available fit options include linear, polynomial, robust, LOWESS, and logistic regression visualization. Each option has different assumptions and use cases. Residual plots help reveal patterns that the fitted model may not capture.

A regression confidence band is not a prediction interval. A fitted relationship is not proof of causation. Sound analysis requires data validation, appropriate model choice, residual inspection, uncertainty interpretation, and out-of-sample validation when prediction is the goal.

## 20. Further Reading

- Seaborn documentation — `regplot`: https://seaborn.pydata.org/generated/seaborn.regplot.html
- Seaborn documentation — `lmplot`: https://seaborn.pydata.org/generated/seaborn.lmplot.html
- Seaborn documentation — `residplot`: https://seaborn.pydata.org/generated/seaborn.residplot.html
- Seaborn tutorial — Visualizing linear relationships: https://seaborn.pydata.org/tutorial/regression.html
- Statsmodels documentation: https://www.statsmodels.org/

