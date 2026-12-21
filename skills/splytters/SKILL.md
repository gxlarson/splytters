---
name: splytters
description: Create embedding-based adversarial, overlap, balanced, grouped, or curriculum train/test splits in Python using splytters (v0.4.0). Use when evaluating model generalization under distribution shift, preventing near-duplicate or group train/test leakage, building difficulty-sorted curriculum splits across text, image, audio, or tabular data, or quantifying train/test shift with split_report.
---

# splytters

Use `splytters` (`pip install splytters`) when a project needs non-random train/test splits, out-of-distribution robustness evaluation, near-duplicate or group leakage prevention, difficulty-sorted curriculum splits, or distribution-shift diagnostics on embedded data.

- Complete agent reference: https://splytters.com/llms-full.txt
- Structured JSON catalog: https://splytters.com/api.json
- Interactive lab: https://splytters.com/
- Repository: https://github.com/gxlarson/splytters
- Paper: https://arxiv.org/abs/2611.40376

## Installation

```bash
pip install splytters                 # Core: numpy, scipy, scikit-learn (all 31 splitters + 6 embedding sorters)
pip install "splytters[text]"         # Text difficulty sorters
pip install "splytters[image]"        # Image difficulty sorters (Pillow)
pip install "splytters[audio]"        # Audio difficulty sorters (librosa, soundfile)
pip install "splytters[tabular]"      # Tabular difficulty sorters (pandas)
pip install "splytters[embedders]"    # TextEmbedder, CLIPTextEmbedder, CLIPImageEmbedder, OpenAIEmbedder
pip install "splytters[ann]"          # Approximate nearest neighbors for large datasets (pynndescent)
```

## Runtime Discovery

Inspect the installed package directly without importing optional extras:

```python
import splytters

splytters.list_splitters(by_family=True)
splytters.list_sorters(by_modality=True)
splytters.list_embedders()
```

## Decision Table

| Goal | Function(s) | Key Arguments |
| --- | --- | --- |
| Hard OOD split (unsupervised) | `min_cut_split`, `distance_adversarial_split`, `cluster_split` | `(embeddings, train_size=0.7, random_state=42)` |
| Hard OOD split (label-aware) | `minority_grow_split`, `decision_boundary_split`, `class_boundary_split` | `(embeddings, y, train_size=0.7, ...)` |
| Stratified adversarial split | `per_class_split(distance_adversarial_split, embeddings, y)` | Keeps class proportions balanced across splits |
| Prevent user/document/source leakage | `group_split(embeddings, groups, train_size=0.7)` | Keeps all rows with the same group ID on one side |
| Prevent near-duplicate leakage | `deduplicated_split(embeddings, train_size=0.7)` | Keeps near-duplicate components on one side |
| Sanity check / optimistic upper bound | `cluster_leak_split`, `central_split` | Maximizes train/test similarity |
| Fair distribution-matched split | `distribution_matched_split`, `moment_matched_split`, `mmd_minimized_split` | Minimizes train/test distribution shift |
| Curriculum split (easy to hard) | `splytters.sorters.<metric>(data)` + `sorted_stratified_split(ranking, y)` | Set `largest_first=True` for hard to easy |
| Drop-in `sklearn` split | `splytter_train_test_split(X, y, splitter=cluster_split, embeddings=X)` | Returns `[X_tr, X_te, y_tr, y_te]` |
| `sklearn` cross-validator | `SplytterSplit(cluster_split, embeddings=X, n_clusters=10)` | Pass as `cv=` to `cross_validate` or `GridSearchCV` |
| Framework adapters | `split_dataframe`, `to_torch_subsets`, `split_dataset` | pandas, PyTorch `Subset`, Hugging Face `DatasetDict` |
| Quantify split shift | `split_report(embeddings, train_idx, test_idx, y=y)` | Or `compare_splitters(embeddings, {...}, y=y)` |

## Core Patterns

### 1. Robustness Evaluation Alongside a Random Baseline

```python
from splytters import (
    random_split,
    cluster_split,
    distance_adversarial_split,
    min_cut_split,
    split_report,
)

for name, splitter in [
    ("random", random_split),
    ("cluster", cluster_split),
    ("distance_adversarial", distance_adversarial_split),
    ("min_cut", min_cut_split),
]:
    train_idx, test_idx = splitter(embeddings, train_size=0.7, random_state=42)
    report = split_report(embeddings, train_idx, test_idx, y=y)
    # Train and evaluate the model on train_idx / test_idx and log report['c2st_auc'], report['mmd_rbf']
```

### 2. Drop-In scikit-learn Replacement

```python
from splytters import splytter_train_test_split, cluster_split

X_train, X_test, y_train, y_test = splytter_train_test_split(
    X, y, splitter=cluster_split, embeddings=embeddings, train_size=0.7, random_state=42
)
```

For supervised splitters (`minority_grow_split`, `decision_boundary_split`, `class_boundary_split`), pass `y=y` as a keyword argument:

```python
from splytters import splytter_train_test_split, minority_grow_split

X_train, X_test, y_train, y_test = splytter_train_test_split(
    X, y,
    splitter=minority_grow_split,
    embeddings=embeddings,
    y=y,
    n_clusters=len(set(y)),
    train_size=0.7,
    random_state=42,
)
```

### 3. Difficulty Sorter + Curriculum Split

```python
from splytters.sorters import vocabulary_rarity
from splytters import sorted_stratified_split

ranking = vocabulary_rarity(texts)  # [(index, score), ...] ascending
train_idx, test_idx = sorted_stratified_split(ranking, y, train_size=0.7)
```

For regression targets `y_reg`, sort by target and pass one dummy class:

```python
import numpy as np
from splytters import sorted_stratified_split

train_idx, test_idx = sorted_stratified_split(
    np.argsort(y_reg, kind="stable"),
    np.zeros(len(y_reg), dtype=int),
    train_size=0.7,
)
```

## Pitfalls to Avoid

1. **High distribution shift does not guarantee a harder split.** Evaluate model performance, not just `split_report`. On SST-2 in arXiv:2611.40376, `min_cut_split` yields `c2st_auc = 0.995` (separating 7.2-word training sentences from 15.3-word test sentences) with a `0.0` point drop in balanced accuracy.
2. **Deterministic splitters ignore `random_state`.** `distance_adversarial_split` and `min_cut_split` are deterministic; repeating them across seeds does not produce variation.
3. **Set `n_clusters` near `n_classes` for `minority_grow_split`.** With few clusters and many classes, almost every example is a per-cluster minority and the split approaches random (the library warns when the seed exceeds 1.5x the test size).
4. **Use exact `split_report` key names.** Valid keys include `centroid_distance`, `mean_cross_distance`, `coverage`, `cluster_leakage_ratio`, `mmd_rbf`, `energy_distance`, `wasserstein_mean`, `sliced_wasserstein`, `ks_mean`, `frechet_distance`, `c2st_auc`, `manifold_precision`, `manifold_recall`, `train_diversity`, `test_diversity`, and `label_distribution_shift` (when `y` is passed).
5. **Preserve class coverage when needed.** Wrap unsupervised splitters in `per_class_split(splitter, embeddings, y, train_size=0.7)` so every class appears in both train and test.
