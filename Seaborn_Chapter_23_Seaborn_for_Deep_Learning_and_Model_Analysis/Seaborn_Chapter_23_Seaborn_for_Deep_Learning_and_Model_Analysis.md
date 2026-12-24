# Chapter 23: Seaborn for Deep Learning and Model Analysis

## Chapter promise

Apply Seaborn to inspect deep-learning training dynamics, internal representations, optimization behavior, prediction errors, and model reliability—while keeping visualization separate from the numerical computation performed by PyTorch.

## Learning Objectives

By the end of this chapter, you will be able to:
- Design a diagnostic visualization workflow for neural-network training and evaluation.
- Plot training/validation loss and metrics to identify underfitting, overfitting, instability, and convergence problems.
- Inspect activation distributions, gradient norms, parameter statistics, and layer-wise behavior.
- Visualize classification errors, calibration, embeddings, and attention-like matrices.
- Connect PyTorch tensors and training logs to tidy Pandas DataFrames that Seaborn can visualize.
- Avoid misleading conclusions from sampled batches, dimensionality reduction, attention maps, and aggregate metrics.

## 1. Seaborn's Role in Deep Learning

PyTorch performs tensor computation, automatic differentiation, optimization, and model execution. Seaborn provides statistical graphics for examining the measurements produced by that workflow. The usual path is:

1. Run the model and collect scalar metrics or selected tensor summaries.
2. Detach tensors from the computation graph and move them to CPU memory.
3. Convert summaries into Pandas DataFrames.
4. Use Seaborn and Matplotlib to inspect distributions, trends, and relationships.
5. Use the diagnosis to formulate a training or architecture change.
6. Re-run controlled experiments and compare results on valid evaluation data.

Seaborn is not a substitute for experiment tracking, numerical validation, or a proper evaluation protocol. It is a diagnostic and communication layer.

| Deep-learning question | Useful visualization |
|---|---|
| Is optimization converging? | Loss and metric curves |
| Is the model overfitting? | Train/validation curves |
| Are activations saturated or collapsing? | Layer-wise activation distributions |
| Are gradients vanishing or exploding? | Gradient norm curves and distributions |
| Which classes are confused? | Confusion matrix heatmap |
| Are learned representations structured? | Embedding projection |
| What weights are assigned in attention? | Attention heatmap, with caveats |
| Are errors concentrated in a subgroup? | Faceted metrics and error distributions |

## 2. Instrumenting a PyTorch Training Loop

A plot is only as reliable as the measurements behind it. Log metrics consistently:
- Use the same loss definition and aggregation convention across epochs.
- Compute validation metrics with the model in evaluation mode.
- Do not include validation samples in gradient updates.
- Record learning rate, epoch, step, and experiment configuration.
- Keep training and validation splits fixed when comparing controlled experiments.

A minimal training log can be a list of dictionaries:

```python
history = []

for epoch in range(num_epochs):
    model.train()
    train_loss_sum = 0.0
    train_correct = 0
    train_count = 0

    for x, y in train_loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = y.size(0)
        train_loss_sum += loss.item() * batch_size
        train_correct += (logits.argmax(dim=1) == y).sum().item()
        train_count += batch_size

    train_loss = train_loss_sum / train_count
    train_accuracy = train_correct / train_count

    model.eval()
    val_loss_sum = 0.0
    val_correct = 0
    val_count = 0
    with torch.no_grad():
        for x, y in val_loader:
            logits = model(x)
            loss = criterion(logits, y)
            batch_size = y.size(0)
            val_loss_sum += loss.item() * batch_size
            val_correct += (logits.argmax(dim=1) == y).sum().item()
            val_count += batch_size

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss_sum / val_count,
        "train_accuracy": train_accuracy,
        "val_accuracy": val_correct / val_count,
    })

history_df = pd.DataFrame(history)
```

The example assumes a multiclass classifier whose model returns logits and whose target contains integer class indices. Adapt it for binary classification, multilabel learning, regression, sequence tasks, or custom loss functions.

### 2.1 Convert logs into a long-form DataFrame

Seaborn works naturally with tidy data: one row per observation and columns describing the measurement.

```python
loss_long = history_df.melt(
    id_vars="epoch",
    value_vars=["train_loss", "val_loss"],
    var_name="split",
    value_name="loss"
)
loss_long["split"] = loss_long["split"].str.replace("_loss", "", regex=False)

sns.lineplot(data=loss_long, x="epoch", y="loss", hue="split", marker="o")
plt.title("Training and validation loss")
plt.tight_layout()
```

![Training curves](Seaborn_Chapter_23_Assets/dl_training_curves.png)

## 3. Reading Training and Validation Curves

Training curves are diagnostic signals, not automatic diagnoses.

| Pattern | Possible interpretation | Investigation |
|---|---|---|
| Both losses decrease | Optimization is making progress | Check held-out generalization |
| Training loss decreases; validation loss rises | Overfitting or validation shift | Regularization, data, split, augmentation |
| Both losses remain high | Underfitting, optimization failure, or data issue | Capacity, learning rate, labels, preprocessing |
| Loss oscillates strongly | Learning rate or batch instability | LR, batch size, gradient scale |
| Validation metric changes erratically | Small validation set or noisy metric | Confidence intervals, larger representative set |
| Training metric is unexpectedly perfect early | Leakage, duplicate data, or trivial target signal | Audit pipeline and split |

A widening train/validation gap is consistent with overfitting, but it can also arise from distribution mismatch, inconsistent preprocessing, or a validation procedure that differs from training. Inspect the data and measurement protocol before changing the architecture.

### 3.1 Early stopping and best checkpoint

The lowest validation loss epoch may differ from the epoch with the best task-specific metric. Define the selection criterion before looking at final test results. Keep the test set outside checkpoint selection and hyperparameter tuning.

## 4. Layer-Wise Activation Analysis

Activation distributions can reveal:
- Saturation in sigmoid or tanh units.
- Dead or rarely active ReLU units.
- Unexpectedly large activation magnitudes.
- Distribution shifts between layers or training stages.
- Collapsed representations with very low variance.

A forward hook can collect a limited sample of activations:

```python
activation_batches = {}

def save_activation(name):
    def hook(module, inputs, output):
        if isinstance(output, torch.Tensor):
            values = output.detach().float().flatten()
            # Keep a bounded sample to avoid unbounded memory growth.
            activation_batches.setdefault(name, []).append(values[:2048].cpu())
    return hook

handles = []
handles.append(model.block1.register_forward_hook(save_activation("block1")))
handles.append(model.block2.register_forward_hook(save_activation("block2")))

model.eval()
with torch.no_grad():
    for batch in diagnostic_loader:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        _ = model(x)
        if len(activation_batches.get("block1", [])) >= 5:
            break

for handle in handles:
    handle.remove()
```

Combine samples into a DataFrame:

```python
activation_frames = []
for layer, batches in activation_batches.items():
    values = torch.cat(batches).numpy()
    activation_frames.append(pd.DataFrame({
        "layer": layer,
        "activation": values
    }))
activation_df = pd.concat(activation_frames, ignore_index=True)

sns.violinplot(data=activation_df, x="layer", y="activation", inner="quart")
plt.title("Activation distributions by layer")
plt.tight_layout()
```

![Activation distributions](Seaborn_Chapter_23_Assets/dl_activation_distributions.png)

The hook output depends on the module and architecture. For convolutional tensors, flattening mixes spatial positions and channels; for sequence tensors, it mixes tokens. Prefer channel-wise, token-wise, or unit-wise summaries when those distinctions matter. Do not retain full activation tensors from every batch in a large model.

## 5. Gradient and Parameter Diagnostics

Gradient norms help detect optimization pathologies. A common per-parameter tensor norm is:

$$
\lVert g \rVert_2 = \sqrt{\sum_i g_i^2}
$$

A global norm combines gradients across parameters. Per-layer norms are more informative when diagnosing where gradients shrink or grow.

```python
gradient_rows = []

for name, parameter in model.named_parameters():
    if parameter.grad is not None:
        gradient_rows.append({
            "parameter": name,
            "grad_norm": parameter.grad.detach().float().norm().item(),
            "weight_norm": parameter.detach().float().norm().item()
        })

gradient_df = pd.DataFrame(gradient_rows)
```

For step-wise logging, collect these values after `loss.backward()` and before `optimizer.step()`. Store the step or epoch and aggregate by layer or module family.

```python
sns.barplot(data=gradient_df, x="grad_norm", y="parameter")
plt.xscale("log")
plt.title("Gradient norm by parameter")
plt.tight_layout()
```

![Gradient norms](Seaborn_Chapter_23_Assets/dl_gradient_norms.png)

Interpretation cautions:
- A small gradient is not automatically a problem; it depends on architecture, parameterization, normalization, and training stage.
- A large gradient may be expected for some layers or loss scales.
- Compare like-for-like runs and log the global gradient norm as well as selected layer norms.
- Gradient clipping changes the gradients used by the optimizer; log pre-clipping and post-clipping norms if diagnosing clipping behavior.

### 5.1 Weight distributions

Parameter histograms can help inspect scale, concentration, and unusual values:

```python
weight_frames = []
for name, parameter in model.named_parameters():
    if parameter.requires_grad and parameter.ndim >= 2:
        values = parameter.detach().float().flatten().cpu().numpy()
        weight_frames.append(pd.DataFrame({
            "parameter": name,
            "weight": values
        }))
weights_df = pd.concat(weight_frames, ignore_index=True)

sns.histplot(data=weights_df, x="weight", hue="parameter", element="step",
             stat="density", common_norm=False, fill=False)
```

Sample large tensors before plotting. A giant histogram can consume memory and hide structure.

## 6. Classification Error Analysis

For classification, aggregate metrics should be complemented by class-wise error analysis.

```python
from sklearn.metrics import confusion_matrix, classification_report

model.eval()
all_logits, all_targets = [], []
with torch.no_grad():
    for x, y in test_loader:
        logits = model(x.to(device))
        all_logits.append(logits.cpu())
        all_targets.append(y.cpu())

logits = torch.cat(all_logits)
targets = torch.cat(all_targets)
predictions = logits.argmax(dim=1)

cm = confusion_matrix(targets.numpy(), predictions.numpy())
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted class")
plt.ylabel("True class")
plt.title("Confusion matrix")
plt.tight_layout()
print(classification_report(targets.numpy(), predictions.numpy()))
```

![Confusion matrix](Seaborn_Chapter_23_Assets/dl_confusion_matrix.png)

Normalize the confusion matrix when comparing class recall across groups with different support. Keep raw counts available because normalization hides sample size.

For imbalanced classification, inspect precision, recall, F1, PR curves, calibration, and class support. Select metrics based on the operational cost of errors.

## 7. Embedding and Representation Visualization

Neural networks often map inputs into a learned feature space. Embeddings can be inspected to understand whether examples with related labels or semantics occupy related regions.

Collect embeddings from a named layer:

```python
embedding_batches, label_batches = [], []

def capture_embedding(module, inputs, output):
    embedding_batches.append(output.detach().flatten(start_dim=1).cpu())

handle = model.embedding_layer.register_forward_hook(capture_embedding)
model.eval()
with torch.no_grad():
    for x, y in embedding_loader:
        _ = model(x.to(device))
        label_batches.append(y.cpu())
handle.remove()

embeddings = torch.cat(embedding_batches).numpy()
labels = torch.cat(label_batches).numpy()
```

For high-dimensional embeddings, use PCA, UMAP, or t-SNE to create a two-dimensional projection. Then plot the coordinates:

```python
from sklearn.decomposition import PCA

coordinates = PCA(n_components=2, random_state=42).fit_transform(embeddings)
embedding_df = pd.DataFrame({
    "component_1": coordinates[:, 0],
    "component_2": coordinates[:, 1],
    "label": labels.astype(str)
})
sns.scatterplot(data=embedding_df, x="component_1", y="component_2",
                hue="label", alpha=.7, s=25)
plt.title("PCA projection of learned embeddings")
plt.tight_layout()
```

![Embedding projection](Seaborn_Chapter_23_Assets/dl_embedding_projection.png)

Important limitations:
- A 2D projection distorts distances and neighborhoods.
- Different random seeds or hyperparameters can produce different layouts.
- Visible clusters do not prove that the representation generalizes.
- Evaluate embeddings quantitatively with downstream validation, retrieval metrics, or neighborhood tests appropriate to the task.
- Fit projection transforms using the correct data boundary when comparing train and test representations.

## 8. Attention Visualization

Attention weights can be displayed as a matrix when the model exposes them:

```python
# Example only: attention_weights has shape [heads, query_tokens, key_tokens].
head = 0
attention_matrix = attention_weights[0, head].detach().cpu().numpy()

sns.heatmap(
    attention_matrix,
    xticklabels=tokens,
    yticklabels=tokens,
    cmap="mako",
    vmin=0,
    vmax=1
)
plt.xlabel("Key token")
plt.ylabel("Query token")
plt.title("Attention weights for one head")
plt.tight_layout()
```

![Attention heatmap](Seaborn_Chapter_23_Assets/dl_attention_heatmap.png)

Attention visualizations require care:
- Specify the layer, head, example, tokenization, and normalization.
- Mask padding and distinguish special tokens.
- Attention weights are not automatically explanations of model decisions.
- A high attention weight does not prove causal importance.
- Different heads may encode different patterns; averaging heads can hide them.
- Compare attention with perturbation, ablation, gradient-based attribution, or other tests if interpretability is the objective.

## 9. Regression and Continuous-Output Diagnostics

For regression models, inspect residuals:

$$
e_i = y_i - \hat{y}_i
$$

A useful residual analysis includes residual versus prediction, residual distribution, residual versus important features, and error by subgroup.

```python
residual_df = pd.DataFrame({
    "prediction": y_pred,
    "residual": y_true - y_pred,
    "group": group_labels
})

sns.scatterplot(data=residual_df, x="prediction", y="residual", hue="group", alpha=.6)
plt.axhline(0, color="black", linestyle="--")
plt.title("Residuals versus predictions")
plt.tight_layout()

sns.histplot(data=residual_df, x="residual", hue="group",
             stat="density", common_norm=False, element="step", fill=False)
```

Look for bias, changing variance, heavy tails, subgroup-specific errors, and systematic failure at extreme targets. The variable names above must be populated from your evaluation pipeline.

## 10. Compare Experiments Correctly

A comparison DataFrame should record the experiment configuration and evaluation result:

```python
experiments = pd.DataFrame([
    {"run": "baseline", "seed": 11, "learning_rate": 1e-3, "val_f1": 0.81},
    {"run": "weight_decay", "seed": 11, "learning_rate": 1e-3, "val_f1": 0.83},
    {"run": "dropout", "seed": 11, "learning_rate": 1e-3, "val_f1": 0.82},
])

sns.barplot(data=experiments, x="run", y="val_f1", color="#4C78A8")
plt.ylim(0, 1)
plt.ylabel("Validation F1")
plt.title("Validation metric by experiment")
plt.xticks(rotation=15)
plt.tight_layout()
```

One seed and one split provide limited evidence. For robust comparisons, use multiple seeds or cross-validation where appropriate, report variability, and avoid selecting configurations based on repeated peeking at the test set.

## 11. A Practical Diagnostic Dashboard

A compact training dashboard often includes:
1. Training and validation loss.
2. Primary validation metric.
3. Learning-rate schedule.
4. Gradient norm summary.
5. Activation distribution by selected layer.
6. Confusion matrix or residual plot.
7. Error breakdown by meaningful subgroup.

Do not place every diagnostic on one crowded figure. Separate optimization, representation, and evaluation views so that each has a clear question.

## 12. Common Mistakes in Deep-Learning Visualization

| Mistake | Why it is misleading | Better practice |
|---|---|---|
| Plotting batch loss without aggregation context | Batch sizes and noise vary | Log weighted epoch means and batch distributions separately |
| Comparing train and validation in different modes | Dropout and batch normalization behave differently | Use `model.train()` and `model.eval()` appropriately |
| Keeping tensors attached to autograd | Memory grows and graphs are retained | Use `detach()`, `no_grad()`, and bounded sampling |
| Flattening all activations indiscriminately | Channel/token structure is lost | Preserve dimensions relevant to the question |
| Interpreting 2D embeddings literally | Projection distorts geometry | Treat as exploratory; validate quantitatively |
| Treating attention as a causal explanation | Attention is not a guaranteed attribution method | Use complementary interpretability tests |
| Reading only overall accuracy | Class-specific failures are hidden | Inspect confusion matrix and per-class metrics |
| Tuning on the test set | Evaluation becomes biased | Use validation data for model selection |
| Comparing runs with different data splits | Differences are confounded | Fix splits or use repeated evaluation |
| Ignoring sample counts | Small groups produce unstable estimates | Show support and uncertainty |

## 13. Practical Exercises

1. Build an epoch-level training history DataFrame from a PyTorch loop.
2. Plot train and validation loss on the same axes.
3. Identify an overfitting pattern and propose three competing explanations.
4. Plot learning rate against epoch for a scheduler.
5. Capture activations from two hidden layers using forward hooks.
6. Compare activation distributions before and after a normalization layer.
7. Estimate the fraction of inactive ReLU outputs for each layer.
8. Log per-layer gradient norms during training.
9. Compare gradient norms before and after gradient clipping.
10. Plot parameter distributions for selected layers.
11. Create a confusion matrix for a multiclass model.
12. Normalize a confusion matrix by true class and interpret class recall.
13. Compare precision and recall across class labels.
14. Extract embeddings and create a PCA projection.
15. Compare PCA and t-SNE projections and explain their limitations.
16. Plot an attention matrix for one example and one head.
17. Test whether attention patterns change when the input is perturbed.
18. Plot residuals versus predictions for a neural regression model.
19. Compare model errors across meaningful subgroups.
20. Build a compact diagnostic report for three experimental runs.
21. Repeat an experiment across multiple seeds and visualize metric variability.
22. Audit a training loop for accidental graph retention or test-set leakage.
23. Write a short diagnosis with evidence, alternative explanations, and the next controlled experiment.

## 14. Mini-Project: Deep-Learning Training and Representation Audit

**Objective:** Train a small PyTorch classifier and produce a diagnostic report that covers optimization, internal representations, and generalization.

### Tasks
1. Select a labeled dataset and document its unit, classes, split, and preprocessing.
2. Build a reproducible PyTorch training loop with epoch-level metrics.
3. Record training/validation loss, accuracy, learning rate, and selected gradient norms.
4. Capture activations from at least two layers on a bounded diagnostic sample.
5. Create class-wise confusion and error analysis.
6. Extract a hidden representation and visualize a PCA or UMAP projection.
7. If the model uses attention, inspect a clearly specified layer/head/example and state interpretability limitations.
8. Compare at least two controlled training configurations.
9. Evaluate the selected model on a held-out test set only after selection.
10. Write a report distinguishing observed evidence, possible explanations, and follow-up experiments.

### Deliverables
- Reproducible training script or notebook.
- Structured training history.
- At least six diagnostic plots.
- Model evaluation report with class-wise metrics.
- Activation/gradient analysis.
- Embedding or attention visualization where applicable.
- Experiment comparison and limitations.

### Evaluation Rubric

| Criterion | Weight |
|---|---:|
| Reproducible training and metric logging | 20% |
| Optimization and internal-state diagnostics | 20% |
| Correct evaluation and error analysis | 25% |
| Representation analysis and interpretation | 15% |
| Communication, limitations, and reproducibility | 20% |

## 15. Summary

Seaborn helps make deep-learning behavior inspectable. Training curves expose optimization and generalization patterns; activation and gradient distributions reveal internal numerical behavior; confusion matrices and residual plots characterize errors; embedding projections and attention maps offer exploratory views of learned representations. Every visualization has limitations. Preserve tensor semantics, sample carefully, separate validation from test evaluation, and use plots to generate hypotheses that are checked with controlled experiments and quantitative metrics.

## 16. Further Reading

- [Seaborn User Guide](https://seaborn.pydata.org/tutorial.html)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [Scikit-learn dimensionality reduction](https://scikit-learn.org/stable/modules/decomposition.html)
- [Distill: Feature Visualization](https://distill.pub/2017/feature-visualization/)
- [Attention Is Not Explanation](https://aclanthology.org/N19-1357/)

