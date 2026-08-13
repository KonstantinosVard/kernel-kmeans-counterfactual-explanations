# Kernel Counterfactual Explanations for Kernel K-Means

This repository provides the implementation of our proposed framework for generating counterfactual explanations in Kernel K-Means clustering. Given a factual observation $y$ and a target cluster $C_t$, the proposed method generates a counterfactual that is assigned to the target cluster while remaining close to the original observation.

Feasibility is controlled through the parameter $\varepsilon$, which adjusts the counterfactual constraint relative to the separation between the source and target clusters. Actionability constraints can be introduced through an optional feature `mask`, allowing selected features to remain fixed during counterfactual generation.

For problems with more than two clusters, the method follows a multi-cluster procedure in which the counterfactual is iteratively moved through intermediate clusters until the desired target cluster is reached.

The current implementation supports five kernels: Linear, Cosine, RBF, Laplacian, and Polynomial.

## Repository Structure

```text
.
├── cfe.py
├── demonstration.ipynb
├── requirements.txt
└── kmeans/
```

* **`cfe.py`** — implementation of the proposed counterfactual explanation method.
* **`demonstration.ipynb`** — synthetic demonstrations for the supported kernels.
* **`requirements.txt`** - requirements to run the demonstration.ipynb
* **`kmeans/`** — Kernel K-Means implementation used in the experiments, cloned from [global-kernel-k-means-pp](https://github.com/gvardakas/global-kernel-k-means-pp).


## Usage

```python
from cfe import KernelCFE

explainer = KernelCFE(
    X,
    labels,
    kernel="rbf",
    gamma=1.0
)

result = explainer.generate(
    y,
    target=1,
    eps=0.0,
    mask=[1, 1, 0]
)
```

Counterfactuals can also be generated for all observations belonging to a source cluster:

```python
results = explainer.generate_cluster(
    source=0,
    target=1,
    eps=0.0
)
```

An optional `mask` can be provided to restrict which features are allowed to change.

## Demonstration

`demonstration.ipynb` illustrates the method on synthetic two-dimensional datasets using the RBF, Laplacian, Polynomial, Cosine, and Linear kernels.

Each example:

1. performs Kernel K-Means clustering,
2. constructs a `KernelCFE` explainer using the same kernel,
3. generates counterfactuals between clusters, and
4. visualizes the factual and counterfactual observations.