# The AI / ML Research Engineering Book

### From Statistics and Scikit-Learn to Transformers, Alignment, and Distributed Training

*Self-contained companion to `Roadmap.md`, `module0001-0001.md`, `module0002-0001.md`, and `module0002-0002.md`.*

---

## How to Use This Book

This book turns four separate source files into one coherent curriculum:

| Source file | What it contained | Where it is expanded |
|-------------|-------------------|----------------------|
| `Roadmap.md` | OpenAI/Anthropic first-principles 12-month path: math, Transformers from scratch, distributed training, FlashAttention, RLHF, interpretability, research | Parts 1, 7, 9, 10, 11 |
| `module0001-0001.md` | ML course list, 40-mark exam pattern, hands-on topics, MCQs, Azure ML, prep advice | Parts 2, 3, 4, 5, 8, 13 |
| `module0002-0001.md` | Cricket betting XGBoost case with odds/EV | Part 12 |
| `module0002-0002.md` | Basic ML Q&A with pandas/sklearn code | Parts 2, 4, 13 |

Every chapter contains:

1. **First-principles explanation** — the *why*, not just the API.
2. **Worked math** — derivations you can reproduce on paper.
3. **Runnable Python** — NumPy, pandas, scikit-learn, PyTorch.
4. **Exam/interview framing** — the exact questions this material answers.
5. **Pitfalls** — the mistakes that cost marks or cause production bugs.
6. **Exercises** — practice before moving on.

> **Companion volume:** For RAG, agents, MCP, LangGraph, LLMOps, and GenAI system design, use `GenAI-Engineering-Learning-Book.md`. This volume covers the data-science, classical ML, deep-learning, research-engineering, and exam foundations that sit underneath it.

### The Two Tracks

This book serves two audiences that share the same foundations:

```
TRACK A — Data Science / ML Engineer (exam + job)
  Statistics → Python data stack → Classical ML → NLP → DL → MLOps → portfolio

TRACK B — AI Research Engineer (OpenAI/Anthropic-style labs)
  Math → Transformer from scratch → distributed training → alignment
  → interpretability → paper reproduction → open source → writing
```

Both tracks share Parts 1–8. Track B goes deeper in Parts 9–11.

### 12-Month Plan (from `Roadmap.md`, expanded)

| Month | Theme | Study | Build |
|-------|-------|-------|-------|
| 1 | Math foundations | Part 1: linear algebra, calculus | Implement PCA with SVD; derive backprop for a 2-layer net |
| 2 | Probability & statistics | Part 1.4–1.5, Part 3 | A/B test analysis; MLE for a distribution |
| 3 | Python data stack + classical ML | Parts 2, 4 | End-to-end tabular ML pipeline with scikit-learn |
| 4 | Deep learning + PyTorch | Part 6 | Train an MLP and CNN from scratch |
| 5 | Transformers from scratch | Part 7 | Build and train a small GPT on Tiny Shakespeare |
| 6 | NLP + LLM fine-tuning | Part 5, 7.9 | Fine-tune a small model with LoRA |
| 7 | Distributed training & efficiency | Part 9 | DDP training on 2 GPUs; benchmark FlashAttention/quantization |
| 8 | MLOps, cloud, Kubernetes | Part 8 | Deploy a model with Docker + K8s + monitoring |
| 9 | RLHF & alignment | Part 10 | Train a tiny reward model; implement DPO loss |
| 10 | Mechanistic interpretability | Part 10 | Use TransformerLens to find induction heads |
| 11 | Paper reproduction | Part 11 | Reproduce a small paper's core result |
| 12 | Open source + writing + portfolio | Part 11 | Contribute to vLLM; publish 2 technical posts |

### The 40-Mark Exam Plan (from `module0001-0001.md`)

The source notes describe a 40-mark assessment split roughly as:

```
ML      : 20 marks
NLP/DL  : 10 marks (or 15/5, 5/15 split)
Other   : 10 marks (analysis, visualization, MCQs)
```

**Preparation order (recommended):**

1. **NumPy + pandas manipulation** — every hands-on starts here.
2. **Matplotlib + Seaborn** — EDA and plots are guaranteed marks.
3. **Preprocessing** — nulls, encoding, scaling, train/test split.
4. **Model building** — logistic regression, random forest, gradient boosting.
5. **Evaluation** — confusion matrix, precision, recall, F1, regression metrics.
6. **NLP basics** — tokenization, stemming, TF-IDF, Rasa.
7. **MCQ theory** — regularization, bias-variance, metrics, distributions.

### Study Method

```
Layer 1: CONCEPT    → explain it in plain language
Layer 2: MATH       → write the formula and derive it
Layer 3: CODE       → implement it in <30 lines
Layer 4: DECISION   → when to use it, when not, and what it costs
```

Do not skip Layer 2 for research roles, or Layer 3 for engineering roles.

---

## Table of Contents

**Part 0 — Orientation**
- 0.1 The landscape: DS vs ML engineer vs research engineer
- 0.2 How to read a paper
- 0.3 How to practice deliberately

**Part 1 — Mathematics for Machine Learning**
- 1.1 Linear algebra: vectors, matrices, operations
- 1.2 Norms, dot products, projections
- 1.3 Rank, eigenvalues, eigenvectors, SVD
- 1.4 PCA from first principles
- 1.5 Calculus: derivatives, gradients, chain rule
- 1.6 Backpropagation by hand
- 1.7 Convexity and optimization
- 1.8 Probability: axioms, conditional, Bayes
- 1.9 Random variables, expectation, variance
- 1.10 Distributions you must know
- 1.11 MLE, MAP, and entropy
- 1.12 Statistics: sampling, CLT, hypothesis testing
- 1.13 Regression math and assumptions
- 1.14 Exercises

**Part 2 — The Python Data Stack**
- 2.1 NumPy fundamentals
- 2.2 Broadcasting, views, and vectorization
- 2.3 Pandas Series and DataFrame
- 2.4 Selection, filtering, missing data
- 2.5 GroupBy, merge, reshape
- 2.6 Matplotlib
- 2.7 Seaborn
- 2.8 EDA workflow
- 2.9 Feature engineering and preprocessing
- 2.10 Data scraping and cleaning
- 2.11 Performance and memory
- 2.12 Exercises

**Part 3 — Statistics and Data Analysis**
- 3.1 Descriptive statistics
- 3.2 Sampling and the CLT
- 3.3 Hypothesis testing step by step
- 3.4 t-tests, chi-square, ANOVA
- 3.5 Confidence intervals and power
- 3.6 Correlation, causation, regression
- 3.7 A/B testing
- 3.8 Apriori and association rules
- 3.9 Exam-style statistics problems
- 3.10 Exercises

**Part 4 — Classical Machine Learning**
- 4.1 Taxonomy and workflow
- 4.2 Linear regression
- 4.3 Logistic regression
- 4.4 Regularization: ridge, lasso, elastic net
- 4.5 k-Nearest Neighbours
- 4.6 Naive Bayes
- 4.7 Support Vector Machines
- 4.8 Decision trees
- 4.9 Ensembles: bagging, random forest, boosting
- 4.10 XGBoost, LightGBM, CatBoost
- 4.11 Clustering
- 4.12 Dimensionality reduction
- 4.13 Model evaluation
- 4.14 Cross-validation and tuning
- 4.15 Pipelines and leakage
- 4.16 The 11-question exam walkthrough
- 4.17 Car evaluation dataset case
- 4.18 Exercises

**Part 5 — Natural Language Processing**
- 5.1 Text preprocessing
- 5.2 Tokenization with NLTK
- 5.3 Stemming vs lemmatization
- 5.4 POS tagging and NER
- 5.5 Bag of words, n-grams, TF-IDF
- 5.6 Word embeddings
- 5.7 Text classification
- 5.8 Sentiment analysis
- 5.9 Rasa chatbots
- 5.10 Evaluation
- 5.11 Exam MCQ topics
- 5.12 Exercises

**Part 6 — Deep Learning**
- 6.1 Perceptron and MLP
- 6.2 Activations and losses
- 6.3 Backpropagation and autograd
- 6.4 Training dynamics
- 6.5 PyTorch fundamentals
- 6.6 Convolutional networks
- 6.7 Sequence models: RNN, LSTM, GRU
- 6.8 Regularization and normalization
- 6.9 Debugging deep networks
- 6.10 Full training project
- 6.11 Exercises

**Part 7 — Transformers and LLMs from Scratch**
- 7.1 Tokenization and embeddings
- 7.2 Scaled dot-product attention
- 7.3 Multi-head attention
- 7.4 Positional encoding and RoPE
- 7.5 The Transformer block
- 7.6 Encoder, decoder, and causal masks
- 7.7 Build a GPT in PyTorch
- 7.8 Training a small language model
- 7.9 Fine-tuning and LoRA
- 7.10 Inference optimization
- 7.11 Evaluation and safety
- 7.12 Exercises

**Part 8 — MLOps, Cloud, and Azure**
- 8.1 ML lifecycle
- 8.2 Experiment tracking
- 8.3 Data and model versioning
- 8.4 Serving patterns
- 8.5 Monitoring and drift
- 8.6 Azure Machine Learning
- 8.7 Docker
- 8.8 Kubernetes and GPUs
- 8.9 CI/CD for ML
- 8.10 Cost management
- 8.11 Exercises

**Part 9 — Distributed Training and Efficiency**
- 9.1 Why distribute
- 9.2 Data parallelism and DDP
- 9.3 Tensor parallelism
- 9.4 Pipeline parallelism
- 9.5 Sequence and context parallelism
- 9.6 ZeRO and FSDP
- 9.7 Communication and NCCL
- 9.8 Mixed precision
- 9.9 Gradient accumulation and checkpointing
- 9.10 FlashAttention
- 9.11 Quantization: FP8, INT8, INT4
- 9.12 GPU clusters on Kubernetes
- 9.13 Throughput math
- 9.14 Exercises

**Part 10 — Alignment and Interpretability**
- 10.1 The alignment problem
- 10.2 RLHF pipeline
- 10.3 Reward modeling
- 10.4 PPO
- 10.5 DPO
- 10.6 Constitutional AI and RLAIF
- 10.7 Red-teaming and evaluation
- 10.8 Mechanistic interpretability
- 10.9 TransformerLens
- 10.10 Features, circuits, superposition, SAEs
- 10.11 Safety engineering
- 10.12 Exercises

**Part 11 — Research Engineering Practice**
- 11.1 Reading papers
- 11.2 Reproduction methodology
- 11.3 Experimental design and ablations
- 11.4 Compute budgeting
- 11.5 Reproducibility
- 11.6 Contributing to vLLM
- 11.7 Technical writing
- 11.8 Portfolio projects
- 11.9 Career paths
- 11.10 The 12-month execution plan
- 11.11 Exercises

**Part 12 — Case Study: Cricket Betting with XGBoost**
- 12.1 Problem framing
- 12.2 Data and features
- 12.3 Odds, implied probability, and EV
- 12.4 The model
- 12.5 Code review: what the source implementation gets wrong
- 12.6 Corrected Python implementation
- 12.7 Backtesting and bankroll
- 12.8 Kelly criterion and risk
- 12.9 JavaScript implementation
- 12.10 Lessons and ethics
- 12.11 Exercises

**Part 13 — Exam and Interview Preparation**
- 13.1 Exam structure and weightage
- 13.2 MCQ strategy
- 13.3 Hands-on patterns
- 13.4 100 rapid-fire Q&A
- 13.5 Mock exam
- 13.6 Last-week plan

**Appendices**
- A. Glossary
- B. Formula sheet
- C. NumPy/Pandas/Scikit-learn cheat sheets
- D. Project ideas
- E. Source resource list

---

## Part 0 — Orientation

### 0.1 The landscape

| Role | Core skill | Typical work | Interview focus |
|------|------------|--------------|-----------------|
| Data Analyst | SQL, stats, visualization | dashboards, experiments | SQL, stats, business sense |
| Data Scientist | statistics + ML | models, experiments | stats, ML, product |
| ML Engineer | software + ML | training/serving pipelines | coding, ML, system design |
| Research Engineer | ML + systems + math | scale training, reproduce papers | math, PyTorch, distributed systems |
| Research Scientist | novel research | propose and validate ideas | publications, math, experiments |
| AI Infra / SRE | systems | GPU clusters, reliability | distributed systems, K8s, networking |

The `Roadmap.md` action item is correct: **identify the role first**, because Research Engineer and SRE value different strengths. This book covers the shared core and then branches.

### 0.2 How to read a paper

Use the **three-pass method**:

**Pass 1 (5–10 min):** title, abstract, intro, section headings, figures, conclusion. Answer: *what problem, what claim, is it relevant?*

**Pass 2 (30–60 min):** read the method and experiments, skip proofs. Identify assumptions, datasets, baselines, metrics, and the main result. Write a 5-line summary.

**Pass 3 (2–4 h):** reproduce the key equation or experiment on a small scale. Question every choice: why this baseline, this metric, this ablation?

**For every paper, record:**

```
Problem:
Key idea:
Method (3 bullets):
Data + compute:
Results vs baselines:
Limitations:
What I would test next:
```

### 0.3 Deliberate practice

- **Code every algorithm once from scratch**, then use the library.
- **Derive every formula once** on paper.
- **Reproduce one small result** per month.
- **Explain concepts aloud**; if you cannot, you do not understand them yet.
- **Keep an experiment log** with hypotheses, configs, and results.

---

## Part 1 — Mathematics for Machine Learning

> **Why this part matters:** `Roadmap.md` starts with "master Linear Algebra (SVD, Eigenvalues) and Calculus (Chain Rule for Backprop)" for a reason. Every architecture, loss function, and optimizer is applied linear algebra plus calculus. Research interviews probe whether you can derive, not just call `.fit()`.

---

### 1.1 Linear algebra: the language of models

#### Scalars, vectors, matrices, tensors

| Object | Rank | Example | ML use |
|--------|------|---------|--------|
| Scalar | 0 | `3.14` | learning rate, loss |
| Vector | 1 | `[1.2, -0.3, 4.0]` | embedding, feature vector |
| Matrix | 2 | `[[1,2],[3,4]]` | weights, dataset |
| Tensor | ≥3 | `[batch, heads, seq, dim]` | activations |

A dataset with `n` samples and `d` features is an `n × d` matrix. A batch of token embeddings is `[batch, seq_len, d_model]`.

#### Basic operations

```
Addition:        C = A + B          (same shape)
Scalar multiply: C = αA
Transpose:       C = Aᵀ,  C_ij = A_ji
Matrix multiply: C = AB,  C_ij = Σ_k A_ik B_kj
Identity:        AI = IA = A
Inverse:         A A⁻¹ = I          (square, full rank)
Trace:           tr(A) = Σ_i A_ii
Determinant:     det(A)             (volume scaling, invertibility)
```

**Shape rules:**

```
(m × n) @ (n × p) → (m × p)
```

This is the single most useful debugging rule. Most shape errors violate it.

```python
import numpy as np

A = np.array([[1., 2.], [3., 4.]])
B = np.array([[5., 6.], [7., 8.]])

print(A @ B)          # matrix product
print(A.T)            # transpose
print(np.linalg.inv(A))
print(np.linalg.det(A))
print(np.trace(A))
print(np.linalg.matrix_rank(np.array([[1., 2.], [2., 4.]])))  # rank 1
```

#### Why matrix multiplication matters

A linear layer is:

```
y = Wx + b
```

For a batch `X` of shape `(n, d_in)`:

```
Y = X Wᵀ + b        # W is (d_out, d_in), so Wᵀ is (d_in, d_out)
```

This is why PyTorch's `nn.Linear(in_features, out_features)` stores weight as `(out_features, in_features)`.

#### Special matrices

- **Diagonal:** non-zero only on the diagonal; fast multiplication.
- **Symmetric:** `A = Aᵀ`; real eigenvalues; orthogonal eigenvectors.
- **Orthogonal:** `QᵀQ = I`; preserves lengths and angles.
- **Positive definite:** `xᵀAx > 0` for all `x ≠ 0`; all eigenvalues positive; common for covariance/Hessian.
- **Sparse:** mostly zeros; store indices/values (SciPy sparse).
- **Permutation:** reorders rows/columns.

#### Rank

The rank is the number of linearly independent rows/columns — the dimension of the space spanned by the columns.

- Full rank: `rank(A) = min(m, n)`.
- Low rank: rows/columns are redundant; common in embeddings and LoRA.
- `rank(A) = rank(Aᵀ) = rank(AᵀA)`.
- A square matrix is invertible iff full rank iff `det(A) ≠ 0`.

---

### 1.2 Norms, dot products, projections

#### Norms

```
L1:    ‖x‖₁ = Σ |x_i|
L2:    ‖x‖₂ = √(Σ x_i²)
L∞:    ‖x‖∞ = max |x_i|
Frobenius (matrices): ‖A‖_F = √(Σ_ij A_ij²)
```

- **L2** is Euclidean distance and the default for embeddings.
- **L1** encourages sparsity (Lasso).
- **L∞** bounds the maximum coordinate (adversarial robustness).
- **Frobenius** is the matrix L2 norm.

#### Dot product and cosine

```
x · y = Σ x_i y_i = ‖x‖₂ ‖y‖₂ cos θ
cos θ = (x · y) / (‖x‖₂ ‖y‖₂)
```

If vectors are normalised (`‖x‖ = 1`), dot product equals cosine similarity. This is why embedding pipelines normalise.

```python
def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print(cosine(np.array([1., 0.]), np.array([0., 1.])))   # 0
print(cosine(np.array([1., 0.]), np.array([2., 0.])))   # 1
```

#### Orthogonality and projection

`x` and `y` are orthogonal if `x · y = 0`. The projection of `x` onto the direction `u` (unit vector):

```
proj_u(x) = (x · u) u
```

Projection onto a subspace spanned by orthonormal columns of `U`:

```
proj_U(x) = U Uᵀ x
```

PCA is a projection onto the top principal directions.

#### Cauchy–Schwarz

```
|x · y| ≤ ‖x‖₂ ‖y‖₂
```

Used to bound losses, attention scores, and gradient norms.

---

### 1.3 Eigenvalues, eigenvectors, SVD

#### Eigen-decomposition

For a square matrix `A`:

```
A v = λ v
```

- `v` is an eigenvector (direction unchanged by `A`).
- `λ` is the eigenvalue (scaling factor).

Rewrite:

```
(A − λI) v = 0   ⇒   det(A − λI) = 0
```

Solve the characteristic polynomial for `λ`, then solve for `v`.

**Properties:**

- `Σ λ_i = tr(A)`, `Π λ_i = det(A)`.
- Symmetric real matrices have real eigenvalues and orthogonal eigenvectors.
- Positive definite ⇔ all `λ_i > 0`.
- `A = Q Λ Qᵀ` for symmetric `A` with orthonormal `Q`.

```python
A = np.array([[2., 1.], [1., 2.]])
vals, vecs = np.linalg.eigh(A)    # eigh for symmetric matrices
print(vals)                        # [1., 3.]
print(vecs)
```

#### Why eigenvalues matter in ML

- **PCA:** directions of maximum variance are top eigenvectors of the covariance matrix.
- **Stability:** Hessian eigenvalues determine whether a critical point is a minimum (all positive), maximum (all negative), or saddle.
- **Spectral norm:** largest singular value bounds how much a layer can amplify inputs.
- **Graph methods:** eigenvectors of adjacency/Laplacian matrices give communities and embeddings.
- **Convergence:** condition number `λ_max / λ_min` controls gradient-descent conditioning.

#### SVD (Singular Value Decomposition)

For any real `m × n` matrix `A`:

```
A = U Σ Vᵀ
```

- `U`: `m × m` orthogonal (left singular vectors).
- `Σ`: `m × n` diagonal, non-negative singular values `σ_i`.
- `V`: `n × n` orthogonal (right singular vectors).

Relation to eigenvalues:

```
AᵀA = V Σ² Vᵀ
AAᵀ = U Σ² Uᵀ
σ_i = √λ_i(AᵀA)
```

**Low-rank approximation (Eckart–Young):**

```
A_k = Σ_{i=1..k} σ_i u_i v_iᵀ
```

`A_k` is the best rank-`k` approximation in Frobenius and spectral norm.

**Uses:** PCA, compression, denoising, recommendation (latent factors), LoRA (low-rank weight updates), pseudoinverse.

```python
A = np.random.randn(5, 3)
U, S, Vt = np.linalg.svd(A, full_matrices=False)
print(U.shape, S.shape, Vt.shape)
A_k = U[:, :2] @ np.diag(S[:2]) @ Vt[:2, :]
print(np.linalg.norm(A - A_k))     # approximation error
```

#### Pseudoinverse

For non-square or singular matrices:

```
A⁺ = V Σ⁺ Uᵀ
```

Used to solve least squares when `AᵀA` is not invertible.

---

### 1.4 PCA from first principles

**Goal:** find orthogonal directions that maximise projected variance.

#### Derivation

1. Centre the data: `X ← X − mean(X)`.
2. Covariance: `C = (1/(n−1)) XᵀX` (shape `d × d`).
3. Eigen-decompose: `C = Q Λ Qᵀ`.
4. Sort eigenvalues descending. The top `k` eigenvectors are the principal components.
5. Project: `Z = X Q_k`.

**Explained variance ratio:**

```
ratio_i = λ_i / Σ_j λ_j
```

#### Relationship to SVD

If `X = U Σ Vᵀ`, then:

```
C = XᵀX / (n−1) = V Σ² Vᵀ / (n−1)
```

So the right singular vectors `V` are the principal directions, and `σ_i²/(n−1)` are the eigenvalues.

```python
from sklearn.decomposition import PCA
import numpy as np

X = np.random.randn(100, 5)
pca = PCA(n_components=2)
Z = pca.fit_transform(X)
print(pca.explained_variance_ratio_)
print(pca.components_.shape)   # (2, 5)

# Equivalent via SVD
Xc = X - X.mean(axis=0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
Z_svd = Xc @ Vt[:2].T
print(np.allclose(np.abs(Z), np.abs(Z_svd), atol=1e-8))
```

#### Whitening

Scale components to unit variance:

```
Z_white = Z / √λ
```

Used before some models (e.g., k-NN, GMM) and in decorrelation.

#### Kernel PCA

Replace the dot product with a kernel `K(x, y)` to capture non-linear structure. The kernel trick lets you operate in a high-dimensional feature space without explicit mapping.

#### PCA pitfalls

- **Scale features first** if units differ; otherwise variance is dominated by large-scale features.
- PCA is **linear**; it will not separate concentric circles (use kernel PCA/UMAP).
- Components are **not** original features; interpretability suffers.
- Fitting PCA on the full dataset before splitting leaks information. Fit on train only.
- `n_components` must be `< min(n_samples, n_features)`.

---

### 1.5 Calculus for backpropagation

#### Derivative

```
f'(x) = lim_{h→0} [f(x+h) − f(x)] / h
```

#### Rules

```
Power:       d/dx xⁿ = n xⁿ⁻¹
Exponential: d/dx eˣ = eˣ
Log:         d/dx ln x = 1/x
Product:     (fg)' = f'g + fg'
Quotient:    (f/g)' = (f'g − fg') / g²
Chain:       d/dx f(g(x)) = f'(g(x)) · g'(x)
```

#### Partial derivatives and gradient

For `f(x₁, ..., x_n)`, the gradient is the vector of partials:

```
∇f = [∂f/∂x₁, ..., ∂f/∂x_n]ᵀ
```

The gradient points in the direction of steepest ascent; `−∇f` is steepest descent.

#### Jacobian and Hessian

```
Jacobian J_ij = ∂f_i/∂x_j        (for vector-valued f)
Hessian  H_ij = ∂²f/∂x_i∂x_j     (second derivatives)
```

- Jacobian: shape of output × input; used in change-of-variables and vector backprop.
- Hessian: curvature; eigenvalues classify critical points.

#### Chain rule, scalar example

```
z = (2x + 3)²
Let u = 2x + 3, z = u²
dz/dx = dz/du · du/dx = 2u · 2 = 4(2x + 3)
```

#### Chain rule, vector example

```
y = Wx + b
L = ‖y‖²
∂L/∂y = 2y
∂y/∂x = W
∂L/∂x = Wᵀ (2y)
∂L/∂W = 2y xᵀ
```

These three identities (matrix transpose, outer product) appear everywhere in backprop.

#### Useful matrix calculus identities

```
∂(aᵀx)/∂x = a
∂(xᵀAx)/∂x = (A + Aᵀ)x   (= 2Ax if A symmetric)
∂‖x‖²/∂x = 2x
∂(Ax)/∂x = A
∂ log softmax / ∂z has a simple Jacobian: diag(p) − ppᵀ
```

---

### 1.6 Backpropagation by hand

Consider a 2-layer network for regression:

```
z1 = W1 x + b1
h  = σ(z1)
z2 = W2 h + b2
ŷ  = z2
L  = ½ (ŷ − y)²
```

Forward pass stores `z1, h, z2, ŷ`.

Backward pass:

```
dL/dŷ = ŷ − y
dL/dz2 = dL/dŷ                 (since ŷ = z2)
dL/dW2 = dL/dz2 · hᵀ
dL/db2 = dL/dz2
dL/dh  = W2ᵀ · dL/dz2
dL/dz1 = dL/dh ⊙ σ'(z1)        (elementwise)
dL/dW1 = dL/dz1 · xᵀ
dL/db1 = dL/dz1
```

**Key insight:** each layer's gradient depends on the upstream gradient and local derivatives. Autograd automates this but the logic is identical.

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = np.array([1.0, -2.0])
y = np.array([0.5])
W1 = np.random.randn(3, 2) * 0.1
b1 = np.zeros(3)
W2 = np.random.randn(1, 3) * 0.1
b2 = np.zeros(1)

# forward
z1 = W1 @ x + b1
h = sigmoid(z1)
z2 = W2 @ h + b2
y_hat = z2
loss = 0.5 * np.sum((y_hat - y) ** 2)

# backward
d_yhat = y_hat - y
d_W2 = np.outer(d_yhat, h)
d_b2 = d_yhat
d_h = W2.T @ d_yhat
d_z1 = d_h * h * (1 - h)
d_W1 = np.outer(d_z1, x)
d_b1 = d_z1

print(loss, d_W1.shape, d_W2.shape)
```

**Interview exercise:** derive the same for cross-entropy + softmax and show that `∂L/∂z = p − y_onehot`.

---

### 1.7 Convexity and optimization

#### Convex sets and functions

A set is convex if the line segment between any two points stays inside. A function is convex if:

```
f(θx + (1−θ)y) ≤ θf(x) + (1−θ)f(y),   θ ∈ [0,1]
```

For differentiable `f`, convexity ⇔ `f(y) ≥ f(x) + ∇f(x)ᵀ(y−x)`.

**Why care:** convex losses have a single global minimum, so gradient descent converges to it. Neural network losses are non-convex (many local minima and saddles), yet over-parameterised models train well in practice.

#### Gradient descent

```
θ_{t+1} = θ_t − η ∇L(θ_t)
```

- `η` too small: slow.
- `η` too large: divergence/oscillation.
- Convergence rate depends on the condition number.

#### Stochastic gradient descent

Use a mini-batch estimate:

```
θ_{t+1} = θ_t − η ∇L_batch(θ_t)
```

Noise helps escape sharp minima and makes each step cheap.

#### Momentum

```
v_{t+1} = β v_t + (1−β) ∇L
θ_{t+1} = θ_t − η v_{t+1}
```

Accumulates velocity, dampens oscillation, accelerates along consistent directions.

#### RMSProp / Adam

```
m_t = β₁ m_{t−1} + (1−β₁) g_t              (first moment)
v_t = β₂ v_{t−1} + (1−β₂) g_t²             (second moment)
m̂ = m_t / (1−β₁ᵗ),  v̂ = v_t / (1−β₂ᵗ)    (bias correction)
θ_{t+1} = θ_t − η m̂ / (√v̂ + ε)
```

Adam adapts per-parameter step sizes; AdamW decouples weight decay.

#### Constrained optimization and Lagrange multipliers

Minimise `f(x)` subject to `g(x) = 0`:

```
L(x, λ) = f(x) + λ g(x)
∇_x L = 0,  ∂L/∂λ = 0
```

For inequalities, KKT conditions add complementary slackness. This underlies SVMs and constrained RL.

#### Convexity in practice

- Linear regression with MSE is convex.
- Logistic regression with log loss is convex.
- SVMs with hinge loss are convex.
- Neural networks are not; initialization, normalization, and architecture matter.

---

### 1.8 Probability foundations

#### Axioms

For sample space `Ω` and events `A, B`:

```
P(Ω) = 1
0 ≤ P(A) ≤ 1
P(A ∪ B) = P(A) + P(B) − P(A ∩ B)
```

#### Conditional probability and Bayes

```
P(A | B) = P(A ∩ B) / P(B)

Bayes:
P(A | B) = P(B | A) P(A) / P(B)
```

**Medical test example:** disease prevalence 1%, sensitivity 99%, false positive 5%.

```
P(disease | positive) = (0.99 × 0.01) / (0.99 × 0.01 + 0.05 × 0.99)
                      = 0.0099 / (0.0099 + 0.0495)
                      ≈ 0.167
```

Only ~17% — the base rate dominates. This is the canonical interview question on Bayes and the reason precision matters for rare events.

#### Independence

```
P(A ∩ B) = P(A) P(B)
P(A | B) = P(A)
```

Conditional independence: `P(A ∩ B | C) = P(A | C) P(B | C)`.

#### Law of total probability

```
P(B) = Σ_i P(B | A_i) P(A_i)     for a partition {A_i}
```

---

### 1.9 Random variables, expectation, variance

#### Discrete vs continuous

- Discrete: probability mass function `P(X = x)`, `Σ p(x) = 1`.
- Continuous: probability density `f(x)`, `∫ f(x) dx = 1`; `P(X = x) = 0`.

#### Expectation

```
E[X] = Σ x P(X = x)          discrete
E[X] = ∫ x f(x) dx           continuous
E[aX + b] = aE[X] + b
E[X + Y] = E[X] + E[Y]
E[XY] = E[X]E[Y]             if independent
```

#### Variance and covariance

```
Var(X) = E[(X − E[X])²] = E[X²] − E[X]²
Var(aX + b) = a² Var(X)
Cov(X, Y) = E[(X − E[X])(Y − E[Y])] = E[XY] − E[X]E[Y]
Corr(X, Y) = Cov(X, Y) / (σ_X σ_Y) ∈ [−1, 1]
Var(X + Y) = Var(X) + Var(Y) + 2Cov(X, Y)
```

#### Conditional expectation

```
E[X | Y] = Σ x P(X = x | Y)
Law of total expectation: E[X] = E[E[X | Y]]
Law of total variance: Var(X) = E[Var(X|Y)] + Var(E[X|Y])
```

#### Sample statistics

```
mean:     x̄ = (1/n) Σ x_i
variance: s² = (1/(n−1)) Σ (x_i − x̄)²
std:      s = √s²
```

Use `n−1` (Bessel's correction) for an unbiased sample variance.

---

### 1.10 Distributions you must know

| Distribution | Parameters | Mean | Variance | Use |
|--------------|------------|------|----------|-----|
| Bernoulli | `p` | `p` | `p(1−p)` | binary outcome |
| Binomial | `n, p` | `np` | `np(1−p)` | successes in n trials |
| Categorical | `p_1..p_k` | — | — | multi-class labels |
| Poisson | `λ` | `λ` | `λ` | counts per interval |
| Uniform | `a, b` | `(a+b)/2` | `(b−a)²/12` | priors, sampling |
| Normal | `μ, σ²` | `μ` | `σ²` | noise, CLT limit |
| Exponential | `λ` | `1/λ` | `1/λ²` | waiting times |
| Beta | `α, β` | `α/(α+β)` | `αβ/((α+β)²(α+β+1))` | probability prior |
| Dirichlet | `α` | `α_i/Σα` | — | categorical prior |
| Student-t | `ν` | `0` (ν>1) | `ν/(ν−2)` (ν>2) | small-sample tests |

#### Normal distribution

```
f(x) = (1/(σ√(2π))) exp(−(x−μ)²/(2σ²))
```

68–95–99.7 rule: ~68% within 1σ, ~95% within 2σ, ~99.7% within 3σ.

#### Why the normal distribution is everywhere

- **CLT:** sums of independent variables approach normal.
- **MLE with Gaussian noise** gives least squares.
- **Maximum entropy** for a given mean/variance.
- Convenient math (closed forms).

---

### 1.11 MLE, MAP, entropy

#### Maximum likelihood estimation

```
θ̂_MLE = argmax_θ Σ log p(x_i | θ)
```

**Bernoulli:** `p̂ = (# successes)/n`.

**Gaussian mean:** `μ̂ = x̄`; **variance:** `σ̂² = (1/n) Σ (x_i − μ̂)²` (biased MLE).

**Linear regression with Gaussian noise:** maximising likelihood is minimising squared error.

#### Maximum a posteriori

```
θ̂_MAP = argmax_θ [log p(x | θ) + log p(θ)]
```

- Gaussian prior → L2 regularization.
- Laplace prior → L1 regularization.

This is the probabilistic justification for weight decay and Lasso.

#### Entropy

```
H(X) = −Σ p(x) log p(x)
```

Measures uncertainty. Uniform distribution over `k` outcomes has `log k` bits (base 2) or nats (base e).

#### Cross-entropy and KL divergence

```
H(p, q) = −Σ p(x) log q(x)
KL(p ‖ q) = Σ p(x) log(p(x)/q(x)) = H(p, q) − H(p)
```

- Cross-entropy is the standard classification loss.
- KL is non-negative, asymmetric, and zero iff `p = q`.
- Minimising cross-entropy = minimising KL when `H(p)` is fixed.

#### Mutual information

```
I(X; Y) = H(X) − H(X | Y) = KL(p(x,y) ‖ p(x)p(y))
```

Used for feature selection and representation learning.

---

### 1.12 Statistics: sampling, CLT, hypothesis testing

#### Sampling methods

- **Simple random:** every unit equally likely.
- **Stratified:** sample within groups; reduces variance.
- **Cluster:** sample entire groups; cheaper, higher variance.
- **Systematic:** every k-th unit; risk of periodicity.
- **Convenience:** easy but biased.

#### Sampling bias

- **Selection bias:** non-random inclusion.
- **Survivorship bias:** only successes observed.
- **Non-response bias:** responders differ from non-responders.
- **Simpson's paradox:** a trend reverses when groups are combined.

#### Standard error and CLT

```
SE = σ / √n          (known σ)
SE = s / √n          (estimated)
```

**Central Limit Theorem:** for i.i.d. variables with finite variance, the sample mean is approximately `N(μ, σ²/n)` for large `n` (rule of thumb `n ≥ 30`).

This is why confidence intervals and t-tests work even for non-normal data at moderate sample sizes.

#### Confidence intervals

For a mean with known/estimated σ:

```
CI = x̄ ± z_{1−α/2} · SE        (large n)
CI = x̄ ± t_{1−α/2, n−1} · SE   (small n)
```

Interpretation: if we repeated the experiment many times, 95% of intervals would contain the true mean. It is **not** "95% probability the parameter is in this interval" under frequentist statistics.

#### Hypothesis testing

1. State `H₀` (null) and `H₁` (alternative).
2. Choose significance level `α` (usually 0.05).
3. Compute a test statistic.
4. Compute the p-value.
5. Reject `H₀` if `p < α`.

**p-value:** probability of observing data at least as extreme as ours, assuming `H₀` is true. It is **not** the probability that `H₀` is true.

**Type I error:** reject a true null (false positive), rate `α`.
**Type II error:** fail to reject a false null (false negative), rate `β`.
**Power:** `1 − β`, probability of detecting a true effect.

#### Multiple comparisons

Testing many hypotheses inflates false positives. Correct with Bonferroni (`α/m`) or Benjamini–Hochberg (controls false discovery rate).

---

### 1.13 Regression math and assumptions

#### Simple linear regression

```
y = β₀ + β₁x + ε
β̂₁ = Cov(x, y) / Var(x)
β̂₀ = ȳ − β̂₁ x̄
```

#### Multiple regression (matrix form)

```
y = Xβ + ε
β̂ = (XᵀX)⁻¹ Xᵀy
```

If `XᵀX` is singular (multicollinearity), use the pseudoinverse or regularization.

#### Assumptions (LINE)

1. **Linearity** in parameters.
2. **Independence** of errors.
3. **Normality** of errors (for inference).
4. **Equal variance** (homoscedasticity).
5. **No perfect multicollinearity**.

#### Diagnostics

- Residual plots for non-linearity/heteroscedasticity.
- Q–Q plot for normality.
- VIF for multicollinearity (`VIF > 10` is concerning).
- Durbin–Watson for autocorrelation.
- Cook's distance for influential points.

#### R² and adjusted R²

```
R² = 1 − SS_res / SS_tot
Adjusted R² = 1 − (1−R²)(n−1)/(n−p−1)
```

`R²` always increases with more features; adjusted `R²` penalises them.

#### Correlation vs causation

Correlation measures linear association. Causation requires:

- temporal order,
- plausible mechanism,
- ruling out confounders,
- ideally a randomized experiment or causal-inference method (DiD, IV, propensity scores).

"Correlation does not imply causation" is a favourite interview prompt; give an example (ice cream sales and drowning both rise in summer).

---

### 1.14 Exercises

1. Derive PCA via the covariance matrix and via SVD; show they give the same subspace.
2. Compute the SVD of a 3×2 matrix by hand and reconstruct the rank-1 approximation.
3. Derive `∂L/∂W` for a two-layer network with ReLU and MSE.
4. Prove that `Var(X+Y) = Var(X)+Var(Y)+2Cov(X,Y)`.
5. Use Bayes to compute the probability of fraud given a flagged transaction with a 2% false-positive rate.
6. Derive the MLE for the Bernoulli parameter and for the Gaussian mean.
7. Show that Gaussian priors lead to L2 regularization.
8. Run a t-test on two synthetic samples and interpret the p-value correctly.
9. Explain why `R²` can be negative on a test set.
10. Implement gradient descent for linear regression and compare to the closed-form solution.

---

## Part 2 — The Python Data Stack

> **Why this part matters:** `module0001-0001.md` says the exam focuses on "pandas numpy scikit matplotlib Seaborn" and that most hands-on questions begin with data manipulation. This part builds the fluency that makes every later model easy.

---

### 2.1 NumPy fundamentals

NumPy provides the `ndarray`: a fixed-type, contiguous block of memory with shape and strides.

```python
import numpy as np

a = np.array([1, 2, 3])                 # int64 on most platforms
b = np.array([[1., 2., 3.], [4., 5., 6.]])
print(a.dtype, a.shape, a.ndim, a.size, a.itemsize)
print(b.shape)                          # (2, 3)
```

#### Creating arrays

```python
np.zeros((2, 3))
np.ones((2, 3))
np.full((2, 3), 7)
np.eye(3)
np.arange(0, 10, 2)          # [0, 2, 4, 6, 8]
np.linspace(0, 1, 5)         # [0, .25, .5, .75, 1]
np.random.default_rng(42).normal(0, 1, size=(2, 3))
```

#### dtypes and casting

```python
x = np.array([1, 2, 3], dtype=np.float32)
y = x.astype(np.int64)
```

- Prefer `float32` for ML data to halve memory.
- `astype` copies; be mindful in loops.
- Mixing ints and floats promotes to float.

#### Indexing and slicing

```python
a = np.arange(10)

a[0], a[-1]
a[2:5]              # view
a[::2]              # step
a[a > 5]            # boolean mask → copy
a[[1, 3, 5]]        # fancy indexing → copy

b = np.arange(12).reshape(3, 4)
b[1, 2]             # scalar
b[1]                # row
b[:, 2]             # column
b[0:2, 1:3]         # submatrix view
b[[0, 2], [1, 3]]   # paired fancy indexing → [b[0,1], b[2,3]]
```

**Views vs copies:** basic slicing returns a view; modifying it modifies the original. Fancy/boolean indexing returns a copy.

```python
v = a[2:5]
v[0] = 999
print(a[2])         # 999 — view
```

#### Aggregations and axes

```python
b = np.array([[1., 2., 3.], [4., 5., 6.]])

b.sum()             # 21.0
b.sum(axis=0)       # [5., 7., 9.]   down columns
b.sum(axis=1)       # [6., 15.]      across rows
b.mean(axis=0)
b.std(axis=0)
b.min(), b.max()
b.argmax(), b.argmin()
np.median(b)
np.percentile(b, [25, 50, 75])
```

**Rule:** `axis=0` collapses rows (aggregates each column); `axis=1` collapses columns (aggregates each row).

#### Reshaping and transposing

```python
a = np.arange(12)
a.reshape(3, 4)          # view when possible
a.reshape(-1, 3)         # -1 infers dimension
b.T                      # transpose
np.expand_dims(a, 0)     # (1, 12)
np.squeeze(np.zeros((1, 3, 1)))  # (3,)
```

`reshape` returns a view if the memory layout allows; otherwise a copy. `-1` means "infer this dimension".

#### Stacking and splitting

```python
x = np.array([1, 2]); y = np.array([3, 4])
np.vstack([x, y])        # [[1,2],[3,4]]
np.hstack([x, y])        # [1,2,3,4]
np.column_stack([x, y])  # [[1,3],[2,4]]
np.concatenate([x, y], axis=0)
np.split(np.arange(6), 3)
np.stack([x, y], axis=1) # [[1,3],[2,4]]
```

#### Vectorization

```python
# Slow
total = 0
for v in np.arange(1_000_000):
    total += v

# Fast
total = np.arange(1_000_000).sum()
```

Avoid Python loops over arrays. NumPy operations run in C and release the GIL for many ufuncs.

#### Linear algebra

```python
A = np.array([[1., 2.], [3., 4.]])
b = np.array([5., 6.])

A @ b                    # matrix-vector
np.linalg.solve(A, b)    # solve Ax=b (prefer over inv)
np.linalg.inv(A)
np.linalg.det(A)
np.linalg.eig(A)
np.linalg.svd(A)
np.linalg.norm(b)
np.linalg.matrix_rank(A)
```

Never compute `inv(A) @ b`; use `solve` for stability and speed.

#### Random numbers

```python
rng = np.random.default_rng(42)
rng.random((2, 3))          # uniform [0,1)
rng.normal(0, 1, 100)
rng.integers(0, 10, 5)
rng.choice([1, 2, 3], size=5, replace=True, p=[0.2, 0.5, 0.3])
rng.shuffle(arr)
```

Use a seeded `Generator` for reproducibility.

---

### 2.2 Broadcasting, views, and vectorization

#### Broadcasting rules

Align shapes from the right; dimensions must be equal or one of them must be 1. Missing dimensions are treated as 1.

```python
A = np.ones((3, 4))
b = np.arange(4)          # shape (4,)
A + b                     # b broadcast to (3,4)

c = np.arange(3).reshape(3, 1)   # (3,1)
A + c                     # c broadcast to (3,4)

# Incompatible: (3,4) + (3,)
# np.ones((3,4)) + np.arange(3) → error
```

```
(3, 4) + (4,)   → (3, 4)   OK
(3, 4) + (3, 1) → (3, 4)   OK
(3, 4) + (3,)   → error
(2, 1, 4) + (3, 1) → (2, 3, 4)
```

#### Why broadcasting matters

It avoids materialising large intermediate arrays and is the basis of batched operations in deep learning.

```python
# Standardise features without a loop
X = np.random.randn(100, 5)
X_std = (X - X.mean(axis=0)) / X.std(axis=0)
```

#### Einsum

`np.einsum` expresses many tensor operations compactly:

```python
A = np.random.randn(3, 4)
B = np.random.randn(4, 5)

np.einsum("ij,jk->ik", A, B)     # matrix multiply
np.einsum("ii->", np.eye(3))     # trace
np.einsum("ij->ji", A)           # transpose
np.einsum("ij,ij->", A, A)       # Frobenius norm squared
```

Attention can be written as `np.einsum("bqd,bkd->bqk", Q, K)`.

#### Memory layout

- C-order (row-major) is NumPy's default.
- Fortran-order is column-major.
- Contiguity affects speed; `np.ascontiguousarray` can help.
- `arr.strides` shows bytes to step per dimension.

---

### 2.3 Pandas Series and DataFrame

Pandas adds labelled axes and heterogeneous columns on top of NumPy.

```python
import pandas as pd

s = pd.Series([10, 20, 30], index=["a", "b", "c"], name="score")

df = pd.DataFrame({
    "name": ["Asha", "Ben", "Chen", "Dana"],
    "age": [25, 32, 41, 29],
    "city": ["Pune", "Delhi", "Pune", "Mumbai"],
    "salary": [50_000, 80_000, 95_000, 62_000],
})
```

#### Inspecting

```python
df.head()
df.tail()
df.shape          # (rows, cols)
df.columns
df.dtypes
df.info()
df.describe()                 # numeric summary
df.describe(include="object") # categorical summary
df.isna().sum()
df.nunique()
df["city"].value_counts()
```

#### Creating columns

```python
df["salary_k"] = df["salary"] / 1000
df["senior"] = df["age"] > 30
df["label"] = np.where(df["salary"] > 70_000, "high", "low")
```

Vectorised operations are preferred over `apply` for speed.

#### Sorting and ranking

```python
df.sort_values("salary", ascending=False)
df.sort_values(["city", "salary"], ascending=[True, False])
df["rank"] = df["salary"].rank(ascending=False, method="dense")
```

---

### 2.4 Selection, filtering, missing data

#### `loc` vs `iloc`

- `loc` uses labels (inclusive of the endpoint).
- `iloc` uses integer positions (exclusive endpoint).

```python
df.loc[0, "name"]          # label
df.loc[df["age"] > 30, ["name", "salary"]]
df.iloc[0, 1]              # position
df.iloc[0:2, 0:3]
df.at[0, "name"]           # fast scalar label access
df.iat[0, 1]               # fast scalar positional access
```

#### Boolean filtering

```python
df[df["city"] == "Pune"]
df[(df["city"] == "Pune") & (df["age"] > 30)]
df[df["city"].isin(["Pune", "Delhi"])]
df[~df["name"].str.startswith("A")]
df.query("age > 30 and city == 'Pune'")
```

Use `&`, `|`, `~` with parentheses; Python `and/or/not` do not vectorise.

#### Missing data

```python
df.isna()                  # boolean frame
df.isna().sum()
df.dropna()                # drop rows with any NaN
df.dropna(subset=["age"])  # only require age
df.fillna(0)
df["age"].fillna(df["age"].median(), inplace=True)
df["city"].fillna("Unknown", inplace=True)
df.ffill()                 # forward fill
df.bfill()                 # backward fill
df.interpolate()
```

**Best practice:** understand *why* data is missing before imputing. Missingness can be informative (MNAR).

#### Duplicates

```python
df.duplicated().sum()
df.drop_duplicates()
df.drop_duplicates(subset=["name", "city"], keep="last")
```

#### Type conversion

```python
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["city"] = df["city"].astype("category")
df["salary"] = df["salary"].astype("float32")
```

`errors="coerce"` turns bad values into NaN — inspect them afterwards.

#### SettingWithCopyWarning

```python
# Risky
subset = df[df["age"] > 30]
subset["flag"] = 1          # may warn / not modify df

# Safe
subset = df[df["age"] > 30].copy()
subset["flag"] = 1
```

Always `.copy()` when you intend to modify a slice.

---

### 2.5 GroupBy, merge, reshape

#### GroupBy

```python
df.groupby("city")["salary"].mean()
df.groupby("city").agg(
    avg_salary=("salary", "mean"),
    headcount=("name", "count"),
    max_age=("age", "max"),
)
df.groupby(["city", "senior"])["salary"].sum()
df.groupby("city")["salary"].transform("mean")   # same length as df
df.groupby("city").filter(lambda g: len(g) > 1)
```

- `agg` reduces to one row per group.
- `transform` returns a value per original row (useful for feature engineering).
- `apply` is flexible but slower.

```python
# Feature: salary relative to city average
df["city_avg"] = df.groupby("city")["salary"].transform("mean")
df["salary_ratio"] = df["salary"] / df["city_avg"]
```

#### Merge and join

```python
orders.merge(customers, on="customer_id", how="left")
orders.merge(customers, left_on="cust_id", right_on="id", how="inner")
pd.merge(a, b, on="id", validate="one_to_many")
```

| `how` | Result |
|-------|--------|
| inner | matching keys only |
| left | all left rows, NaN where no match |
| right | all right rows |
| outer | all rows from both |

Check row counts before/after; unintended many-to-many joins explode data.

#### Concat

```python
pd.concat([df1, df2], axis=0, ignore_index=True)   # stack rows
pd.concat([df1, df2], axis=1)                      # side by side
```

`axis=0` is vertical; `axis=1` is horizontal. `ignore_index=True` resets the index.

#### Pivot and melt

```python
df.pivot_table(index="city", columns="senior", values="salary", aggfunc="mean")
df.pivot(index="date", columns="product", values="sales")
df.melt(id_vars=["name"], value_vars=["math", "science"], var_name="subject", value_name="score")
```

- `pivot_table` handles duplicates with an aggregation.
- `melt` goes wide → long.

#### Time series

```python
df["date"] = pd.to_datetime(df["date"])
df.set_index("date", inplace=True)
df.resample("M")["sales"].sum()
df.rolling(window=7)["sales"].mean()
df.shift(1)                     # previous value
df.pct_change()
```

---

### 2.6 Matplotlib

Use the object-oriented API (`fig, ax`) for anything beyond a quick plot.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, y, label="train", color="tab:blue", linewidth=2)
ax.plot(x, y_val, label="validation", color="tab:orange", linestyle="--")
ax.set_title("Training curve")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("curve.png", dpi=150)
plt.show()
```

#### Core plot types

```python
ax.plot(x, y)                  # line
ax.scatter(x, y, c=labels)     # scatter
ax.bar(categories, values)     # vertical bars
ax.barh(categories, values)    # horizontal bars
ax.hist(data, bins=30)         # histogram
ax.boxplot(data)               # box plot
ax.violinplot(data)            # violin
ax.imshow(matrix)              # heatmap/image
ax.pie(values, labels=labels)  # pie (use sparingly)
ax.errorbar(x, y, yerr=err)    # error bars
```

#### Subplots

```python
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].hist(df["age"])
axes[0, 1].scatter(df["age"], df["salary"])
axes[1, 0].bar(df["city"].value_counts().index, df["city"].value_counts().values)
axes[1, 1].boxplot(df["salary"])
fig.tight_layout()
```

#### Exam-style requirements

- Always label axes and add a title.
- Add a legend when multiple series.
- Use `figsize` for readability.
- Use `plt.tight_layout()` to avoid overlap.
- Save with `dpi=150` or higher.
- For categorical counts, `value_counts().plot(kind="bar")` is a quick win.

#### Common mistakes

- Calling `plt.show()` in scripts without a display (use `Agg` backend or savefig).
- Plotting raw categorical strings on a numeric axis.
- Forgetting to sort before a line plot.
- Misleading truncated axes.

---

### 2.7 Seaborn

Seaborn builds on Matplotlib for statistical plots.

```python
import seaborn as sns
sns.set_theme(style="whitegrid")

sns.scatterplot(data=df, x="age", y="salary", hue="city")
sns.lineplot(data=df, x="date", y="sales", hue="product")
sns.barplot(data=df, x="city", y="salary", estimator="mean", errorbar="sd")
sns.countplot(data=df, x="city", hue="senior")
sns.histplot(data=df, x="salary", bins=30, kde=True)
sns.kdeplot(data=df, x="salary", hue="senior", fill=True)
sns.boxplot(data=df, x="city", y="salary")
sns.violinplot(data=df, x="city", y="salary", split=True)
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
sns.pairplot(df, hue="senior")
sns.regplot(data=df, x="age", y="salary")
sns.jointplot(data=df, x="age", y="salary", kind="hex")
```

#### When to use what

| Question | Plot |
|----------|------|
| Distribution of one variable | histogram, KDE, box, violin |
| Relationship between two numerics | scatter, regplot, jointplot |
| Compare groups | box, violin, bar with error bars |
| Category counts | countplot, bar |
| Correlation matrix | heatmap |
| Many pairwise relationships | pairplot |
| Time trend | lineplot |

#### Styling

```python
sns.set_theme(style="whitegrid", palette="deep", context="notebook")
```

`style` controls background/grid; `palette` controls colors; `context` scales fonts for paper/talk.

---

### 2.8 EDA workflow

A repeatable checklist for any tabular dataset:

```python
def eda(df):
    print("shape:", df.shape)
    print(df.dtypes)
    print("\nmissing:\n", df.isna().sum().sort_values(ascending=False).head(20))
    print("\nduplicates:", df.duplicated().sum())
    print("\nnumeric summary:\n", df.describe().T)
    print("\ncategorical summary:\n", df.describe(include="object").T)
    for col in df.select_dtypes("object").columns[:10]:
        print(col, df[col].nunique(), df[col].value_counts().head(5).to_dict())
```

Then:

1. **Target analysis:** distribution, class balance, leakage risk.
2. **Univariate:** histograms/box plots for numerics; counts for categoricals.
3. **Bivariate:** scatter/box by target; correlation heatmap.
4. **Outliers:** IQR or z-score; investigate before removing.
5. **Missingness:** pattern and mechanism.
6. **Feature ideas:** ratios, dates, aggregations, interactions.
7. **Data quality:** duplicates, inconsistent categories, impossible values.

#### Outlier detection

```python
q1, q3 = df["salary"].quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
outliers = df[(df["salary"] < lower) | (df["salary"] > upper)]

z = (df["salary"] - df["salary"].mean()) / df["salary"].std()
flagged = df[z.abs() > 3]
```

Do not blindly drop outliers; they may be the signal (fraud, VIP customers).

---

### 2.9 Feature engineering and preprocessing

#### Encoding categorical variables

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, LabelEncoder

# One-hot for nominal categories
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_cat = ohe.fit_transform(df[["city"]])

# Ordinal for ordered categories
oe = OrdinalEncoder(categories=[["low", "medium", "high"]])
X_ord = oe.fit_transform(df[["priority"]])

# Label encoding for the target (not for features unless ordinal)
y = LabelEncoder().fit_transform(df["target"])
```

**Rules:**

- Nominal → one-hot (or target/frequency encoding for high cardinality).
- Ordinal → ordinal encoding.
- Never label-encode nominal features for linear models; it implies a false order.
- Fit encoders on train only; transform test.

#### Scaling

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

StandardScaler()      # (x − mean) / std; mean 0, std 1
MinMaxScaler()        # (x − min) / (max − min); [0, 1]
RobustScaler()        # (x − median) / IQR; robust to outliers
```

- Scale for distance-based models (k-NN, SVM, k-means, PCA) and regularized linear models.
- Tree-based models do not need scaling.
- Fit on train, transform test.

#### Discretization

```python
df["age_band"] = pd.cut(df["age"], bins=[0, 18, 35, 60, 100],
                        labels=["child", "young", "adult", "senior"])
pd.qcut(df["salary"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
```

Used in the exam question: assign `small` (<12), `medium` (12–15), `large` (>15).

#### Imputation

```python
from sklearn.impute import SimpleImputer, KNNImputer

SimpleImputer(strategy="median")
SimpleImputer(strategy="most_frequent")
KNNImputer(n_neighbors=5)
```

Always fit on train; imputation statistics are learned parameters.

#### Pipelines and ColumnTransformer

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

numeric = ["age", "salary"]
categorical = ["city", "senior"]

preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numeric),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical),
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", RandomForestClassifier(random_state=42)),
])

model.fit(X_train, y_train)
```

Pipelines prevent leakage and make deployment reproducible. This is the single most important scikit-learn pattern.

#### Data leakage

Leakage occurs when information from the test set (or the future) influences training.

Common causes:

- Scaling/imputing before train-test split.
- Target encoding computed on the full dataset.
- Using future rows in time series.
- Duplicate rows across train and test.
- Features that are proxies for the target (e.g., `loan_status` in a loan-default model).

**Rule:** split first, then fit every transformation on train only.

---

### 2.10 Data scraping and cleaning

```python
import requests
from bs4 import BeautifulSoup

resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
resp.raise_for_status()
soup = BeautifulSoup(resp.text, "html.parser")

rows = []
for tr in soup.select("table.results tr")[1:]:
    cells = [td.get_text(strip=True) for td in tr.find_all("td")]
    if cells:
        rows.append(cells)

df = pd.DataFrame(rows, columns=["name", "score", "date"])
```

**Ethics and legality:**

- Respect `robots.txt`, terms of service, and rate limits.
- Do not scrape personal data without a lawful basis.
- Identify your bot; use caching; back off on errors.
- Prefer official APIs.

#### Cleaning checklist

- Trim whitespace, normalise unicode, standardise case.
- Parse dates and numbers explicitly.
- Map inconsistent categories (`"USA"`, `"U.S."`, `"United States"`).
- Handle duplicates and conflicting records.
- Validate ranges (age 0–120, prices ≥ 0).
- Keep a data dictionary and a cleaning log.

---

### 2.11 Performance and memory

```python
df.memory_usage(deep=True)
df["city"] = df["city"].astype("category")
df["count"] = df["count"].astype("int32")
```

- Use `category` for low-cardinality strings.
- Downcast floats/ints when precision allows.
- Read only needed columns: `pd.read_csv(path, usecols=[...])`.
- Chunk large files: `pd.read_csv(path, chunksize=100_000)`.
- Prefer vectorised operations over `apply`.
- Use `query`/`eval` for large frames.
- Consider Polars/DuckDB for out-of-core analytics.

```python
# Chunked processing
totals = {}
for chunk in pd.read_csv("big.csv", chunksize=100_000):
    for city, n in chunk["city"].value_counts().items():
        totals[city] = totals.get(city, 0) + n
```

---

### 2.12 Exercises

1. Load a CSV, report shape, dtypes, missing values, and duplicates.
2. Create a column that bins a numeric feature into three bands.
3. Compute the mean salary per city and add it back as a feature with `transform`.
4. Merge two tables and verify no row explosion using `validate=`.
5. Plot a 2×2 dashboard: histogram, scatter, bar, box.
6. Build a `ColumnTransformer` + `Pipeline` for mixed numeric/categorical data.
7. Demonstrate data leakage by scaling before splitting; show the optimistic score.
8. Reshape a wide table to long with `melt` and back with `pivot_table`.
9. Optimise a DataFrame's memory by at least 50% using dtypes.
10. Scrape a public table responsibly and clean it into a tidy DataFrame.

---

## Part 3 — Statistics and Data Analysis

> **Why this part matters:** `module0001-0001.md` lists statistics as a foundation and the MCQs repeatedly test metrics, distributions, and inference. Statistics is also the difference between "I trained a model" and "I know whether the result is real."

---

### 3.1 Descriptive statistics

#### Measures of central tendency

```
Mean:    x̄ = (1/n) Σ x_i
Median: middle value when sorted (50th percentile)
Mode:   most frequent value
```

- Mean is sensitive to outliers; median is robust.
- For skewed data (income, latency), report the median.
- Mode is useful for categorical data.

#### Measures of spread

```
Range      = max − min
Variance   = s² = (1/(n−1)) Σ (x_i − x̄)²
Std dev    = s = √s²
IQR        = Q3 − Q1
CV         = s / x̄          (relative variability)
```

#### Percentiles and quartiles

- `Q1` = 25th percentile, `Q2` = median, `Q3` = 75th.
- IQR outlier rule: outside `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`.

#### Skewness and kurtosis

```
Skewness = E[((X−μ)/σ)³]      # asymmetry; 0 for symmetric
Kurtosis = E[((X−μ)/σ)⁴]      # tail heaviness; normal = 3 (excess = 0)
```

- Positive skew: long right tail (income).
- Negative skew: long left tail.
- High kurtosis: fat tails (financial returns, latency).

```python
import pandas as pd

s = pd.Series([1, 2, 2, 3, 9])
print(s.mean(), s.median(), s.mode().tolist())
print(s.var(), s.std())
print(s.quantile([0.25, 0.5, 0.75]))
print(s.skew(), s.kurt())
print(s.describe())
```

#### Covariance and correlation

```
Cov(X,Y) = (1/(n−1)) Σ (x_i − x̄)(y_i − ȳ)
r = Cov(X,Y) / (s_X s_Y)
```

- `r` ranges from −1 to 1; only measures **linear** association.
- Spearman's ρ uses ranks; robust to monotonic non-linearity and outliers.
- Correlation is not causation, and zero correlation does not imply independence (only for joint normals).

---

### 3.2 Sampling and the Central Limit Theorem

#### Population vs sample

- **Population:** all units of interest.
- **Sample:** subset used to estimate.
- **Parameter:** population quantity (`μ`, `σ`, `p`).
- **Statistic:** sample estimate (`x̄`, `s`, `p̂`).

#### Sampling distribution

The distribution of a statistic across repeated samples. Its standard deviation is the **standard error**.

```
SE(x̄) = σ / √n
SE(p̂) = √(p(1−p)/n)
```

Larger samples → smaller standard error → more precise estimates. Precision improves with `√n`, so 4× the sample halves the error.

#### Central Limit Theorem

For i.i.d. `X_i` with mean `μ` and variance `σ²`:

```
√n (x̄ − μ) / σ  →  N(0, 1)   as n → ∞
```

Practical rule: `n ≥ 30` is often enough, unless the distribution is extremely skewed or heavy-tailed.

**Consequences:**

- Confidence intervals and t-tests rely on approximate normality of the sample mean.
- Proportions approach normal for `np ≥ 10` and `n(1−p) ≥ 10`.
- It does **not** make the underlying data normal; it makes the *mean* normal.

---

### 3.3 Hypothesis testing step by step

#### The six steps

1. **State hypotheses.**
   ```
   H₀: μ = μ₀       (no effect)
   H₁: μ ≠ μ₀       (two-sided) or μ > μ₀ / μ < μ₀
   ```
2. **Choose α** (e.g., 0.05).
3. **Select the test** based on data type, sample size, and assumptions.
4. **Compute the statistic** and p-value.
5. **Decide:** reject `H₀` if `p < α`.
6. **Interpret** in context, with effect size and uncertainty.

#### p-value

The probability of observing a test statistic at least as extreme as the one computed, assuming `H₀` is true.

- It is **not** `P(H₀ | data)`.
- It is **not** the probability of a false positive after the fact.
- A small p-value means the data are unlikely under `H₀`, not that the effect is large or important.

#### Errors and power

| Decision | H₀ true | H₀ false |
|----------|---------|----------|
| Reject H₀ | Type I error (α) | Correct (power = 1−β) |
| Fail to reject | Correct | Type II error (β) |

- **Power** increases with larger effect size, larger `n`, lower variance, and higher `α`.
- Underpowered studies produce false negatives and exaggerated effects when they do find significance.

#### One- vs two-tailed

- Two-tailed: any difference in either direction.
- One-tailed: a directional hypothesis; more power but must be justified **before** seeing data.

#### Effect size

Statistical significance ≠ practical significance.

```
Cohen's d = (x̄₁ − x̄₂) / s_pooled
```

Rules of thumb: 0.2 small, 0.5 medium, 0.8 large.

---

### 3.4 t-tests, chi-square, ANOVA

#### One-sample t-test

```
t = (x̄ − μ₀) / (s / √n),   df = n − 1
```

```python
from scipy import stats
t, p = stats.ttest_1samp(sample, popmean=100)
```

#### Independent two-sample t-test

Use Welch's t-test when variances differ (the safe default):

```
t = (x̄₁ − x̄₂) / √(s₁²/n₁ + s₂²/n₂)
```

```python
t, p = stats.ttest_ind(group_a, group_b, equal_var=False)
```

#### Paired t-test

For before/after measurements on the same units:

```python
t, p = stats.ttest_rel(before, after)
```

#### Assumptions

- Independent observations (or paired design).
- Approximately normal data or large `n` (CLT).
- For Student's t-test, equal variances; Welch relaxes this.

#### Chi-square test

**Goodness of fit:** does an observed frequency distribution match an expected one?

```
χ² = Σ (O_i − E_i)² / E_i
```

**Independence:** are two categorical variables associated?

```python
contingency = pd.crosstab(df["city"], df["churn"])
chi2, p, dof, expected = stats.chi2_contingency(contingency)
```

Assumptions: expected counts ≥ 5 in most cells; use Fisher's exact test for small samples.

#### ANOVA

Compare means across 3+ groups:

```
F = Between-group variance / Within-group variance
```

```python
f, p = stats.f_oneway(group1, group2, group3)
```

A significant ANOVA says *at least one* mean differs; follow with post-hoc tests (Tukey HSD) and multiple-comparison correction.

#### Non-parametric alternatives

| Parametric | Non-parametric |
|------------|----------------|
| one-sample t | Wilcoxon signed-rank |
| independent t | Mann–Whitney U |
| paired t | Wilcoxon signed-rank |
| ANOVA | Kruskal–Wallis |
| Pearson correlation | Spearman correlation |

Use them for small samples, ordinal data, or severe non-normality.

---

### 3.5 Confidence intervals and power

#### Confidence interval for a mean

```
CI = x̄ ± t_{1−α/2, n−1} · s/√n
```

```python
from scipy import stats
import numpy as np

sample = np.array([12, 15, 14, 10, 18, 13, 16])
n = len(sample)
mean = sample.mean()
se = stats.sem(sample)
ci = stats.t.interval(0.95, df=n-1, loc=mean, scale=se)
print(mean, ci)
```

#### Confidence interval for a proportion

```
p̂ ± z_{1−α/2} √(p̂(1−p̂)/n)
```

Use Wilson's interval for small samples or proportions near 0/1.

#### Sample size for a mean

```
n = (z_{1−α/2} σ / E)²
```

where `E` is the desired margin of error.

#### Sample size for a proportion

```
n = z² p(1−p) / E²
```

Use `p = 0.5` for the most conservative estimate.

#### Power analysis

```python
from statsmodels.stats.power import TTestIndPower

analysis = TTestIndPower()
n = analysis.solve_power(effect_size=0.5, alpha=0.05, power=0.8, ratio=1)
print(n)   # ~64 per group
```

Run this **before** the experiment, not after.

---

### 3.6 Correlation, causation, regression

#### Pearson vs Spearman

```python
df["x"].corr(df["y"])                    # Pearson
df["x"].corr(df["y"], method="spearman") # Spearman
```

- Pearson: linear, sensitive to outliers.
- Spearman: monotonic, rank-based, robust.

#### Simple regression

```
y = β₀ + β₁x + ε
β̂₁ = Cov(x,y)/Var(x)
```

`β₁` is the expected change in `y` for a one-unit change in `x`.

#### Multiple regression

```
y = Xβ + ε
β̂ = (XᵀX)⁻¹Xᵀy
```

Interpretation: each coefficient is the effect of that feature **holding others constant**.

#### R² and adjusted R²

```
R² = 1 − SS_res/SS_tot
```

- Proportion of variance explained.
- Always increases with more features; use adjusted `R²` or cross-validation.
- Can be negative on unseen data (worse than predicting the mean).

#### Regression assumptions and diagnostics

1. Linearity.
2. Independence of errors.
3. Homoscedasticity (constant variance).
4. Normal residuals (for inference).
5. No severe multicollinearity.

```python
import statsmodels.api as sm

X = sm.add_constant(df[["x1", "x2"]])
model = sm.OLS(df["y"], X).fit()
print(model.summary())
```

`statsmodels` gives coefficients, standard errors, t-statistics, p-values, `R²`, and diagnostics — use it when inference matters.

#### Causality

To claim causation you need:

- **Temporal precedence** (cause before effect).
- **Covariation**.
- **No confounding** (or control for it).
- **A credible identification strategy:** randomized experiment, difference-in-differences, instrumental variables, regression discontinuity, propensity-score matching.

**Simpson's paradox:** a trend within each group can reverse when groups are pooled. Always segment before concluding.

---

### 3.7 A/B testing

#### The workflow

1. Define the metric and guardrail metrics.
2. State the hypothesis and minimum detectable effect.
3. Compute the required sample size and duration.
4. Randomize users (not sessions) and ensure balance.
5. Run for the planned duration; do not peek and stop early.
6. Analyze with the pre-registered test.
7. Check novelty effects, seasonality, and segment heterogeneity.
8. Decide and document.

#### Metrics

- **Primary:** conversion, revenue, retention.
- **Guardrails:** latency, error rate, churn, complaints.
- **Proxy:** clicks (only if validated against the primary).

#### Sample size and power

```
n per group ≈ 16 σ² / Δ²        (rule of thumb for 80% power, α=0.05)
```

For proportions, use the power library or a calculator. Underpowered tests are common and produce false negatives.

#### Common pitfalls

- **Peeking:** repeatedly checking p-values inflates false positives. Use sequential tests or a fixed horizon.
- **Multiple metrics:** correct for multiple comparisons or pre-register one primary metric.
- **Simpson's paradox:** aggregate results can mislead; predefine segments.
- **Novelty/primacy effects:** early behavior may not persist.
- **Sample ratio mismatch:** if the split is not 50/50, the randomization is broken.
- **Interference:** social features where treated users affect controls.
- **Survivorship bias:** analyzing only users who stayed.

#### Practical analysis

```python
from statsmodels.stats.proportion import proportions_ztest

successes = np.array([120, 150])
totals = np.array([1000, 1020])
z, p = proportions_ztest(successes, totals)
lift = (150/1020) - (120/1000)
print(z, p, lift)
```

Report absolute and relative lift, confidence intervals, and practical significance.

---

### 3.8 Apriori and association rules

Used for market-basket analysis (and explicitly listed in the 202211 hands-on).

#### Definitions

```
Support(A)        = transactions containing A / total transactions
Support(A → B)    = transactions containing A and B / total
Confidence(A → B) = Support(A ∪ B) / Support(A)
Lift(A → B)       = Confidence(A → B) / Support(B)
```

- **Support:** how common the itemset is.
- **Confidence:** `P(B | A)`.
- **Lift:** how much more likely B is given A; `>1` positive association, `=1` independent, `<1` negative.

#### Apriori principle

If an itemset is infrequent, all its supersets are infrequent. This prunes the search space.

#### Algorithm

1. Find frequent 1-itemsets (support ≥ min_support).
2. Generate candidate k-itemsets from frequent (k−1)-itemsets.
3. Prune those with infrequent subsets.
4. Count support and keep frequent ones.
5. Repeat until no candidates.
6. Generate rules with confidence ≥ min_confidence.

```python
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

transactions = [
    ["bread", "milk"],
    ["bread", "diapers", "beer", "eggs"],
    ["milk", "diapers", "beer", "coke"],
    ["bread", "milk", "diapers", "beer"],
    ["bread", "milk", "diapers", "coke"],
]

te = TransactionEncoder()
encoded = te.fit(transactions).transform(transactions)
df = pd.DataFrame(encoded, columns=te.columns_)

frequent = apriori(df, min_support=0.4, use_colnames=True)
rules = association_rules(frequent, metric="confidence", min_threshold=0.6)
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]])
```

#### Pitfalls

- A high-confidence rule can be trivial if B is common — always check lift.
- Support thresholds must be tuned to dataset size.
- Correlation does not imply causation; rules are descriptive.
- Large datasets can produce combinatorial explosion.

---

### 3.9 Exam-style statistics problems

#### Problem 1 — Bayes

A factory has two machines. Machine A produces 60% of items with a 2% defect rate; Machine B produces 40% with a 5% defect rate. An item is defective. What is the probability it came from A?

```
P(A|D) = (0.6 × 0.02) / (0.6×0.02 + 0.4×0.05)
       = 0.012 / (0.012 + 0.020)
       = 0.375
```

#### Problem 2 — Confidence interval

A sample of 25 observations has mean 50 and standard deviation 10. Compute the 95% CI.

```
SE = 10/√25 = 2
t_{0.975, 24} ≈ 2.064
CI = 50 ± 2.064×2 = (45.87, 54.13)
```

#### Problem 3 — Type I/II

A test has α = 0.05 and power = 0.80. Interpret.

- 5% chance of a false positive if `H₀` is true.
- 20% chance of a false negative if `H₁` is true.
- 80% chance of detecting the specified effect.

#### Problem 4 — Chi-square

Observed: 30, 20, 50 across three categories; expected: 33.3 each.

```
χ² = (30−33.3)²/33.3 + (20−33.3)²/33.3 + (50−33.3)²/33.3
   ≈ 0.33 + 5.31 + 8.37 = 14.01
df = 2
```

Compare to the critical value `χ²_{0.95,2} = 5.99`; reject independence/goodness of fit.

#### Problem 5 — A/B test

Control: 120/1000 conversions. Treatment: 150/1020. Is it significant?

```
p̂_c = 0.120, p̂_t = 0.147
pooled = (120+150)/(1000+1020) = 0.1324
SE = √(pooled(1−pooled)(1/1000 + 1/1020)) ≈ 0.0152
z = (0.147 − 0.120)/0.0152 ≈ 1.78
p ≈ 0.075 (two-sided)
```

At α=0.05, not significant. Report the CI and note the test may be underpowered.

#### Problem 6 — Apriori

Transactions: `{A,B}`, `{A,C}`, `{A,B,C}`, `{B,C}`.

```
Support(A) = 3/4 = 0.75
Support(B) = 3/4 = 0.75
Support(A,B) = 2/4 = 0.50
Confidence(A→B) = 0.50/0.75 = 0.667
Lift(A→B) = 0.667/0.75 = 0.889   (slightly negative association)
```

#### Problem 7 — Regression interpretation

`y = 20 + 3x₁ − 2x₂`, with `x₁` = years experience, `x₂` = distance in km.

- Each additional year of experience is associated with +3 units of `y`, holding distance constant.
- Each additional km is associated with −2 units, holding experience constant.
- The intercept is the predicted `y` when both are zero (may be meaningless).

---

### 3.10 Exercises

1. Compute mean, median, variance, IQR, skewness for a real dataset; explain differences.
2. Simulate 10,000 sample means from an exponential distribution and plot the sampling distribution; verify the CLT.
3. Run one-sample, independent, and paired t-tests on appropriate data; interpret p-values and effect sizes.
4. Perform a chi-square independence test on a contingency table.
5. Compute the sample size needed to detect a 2% lift at 80% power.
6. Analyze an A/B test with a conversion metric; report lift, CI, and p-value.
7. Derive the confidence interval formula from the CLT.
8. Run Apriori on a small transaction dataset; interpret support, confidence, and lift.
9. Build a regression with statsmodels; check residual plots and VIF.
10. Explain Simpson's paradox with a constructed example.

---

## Part 4 — Classical Machine Learning

> **Why this part matters:** `module0001-0001.md` allocates the largest share of marks to ML ("ML-20"), and the hands-on exams are almost entirely classical ML workflows: preprocess → split → fit → evaluate → choose. Master this before deep learning.

---

### 4.1 Taxonomy and workflow

#### Learning paradigms

| Paradigm | Labels | Goal | Examples |
|----------|--------|------|----------|
| Supervised | yes | predict `y` from `X` | regression, classification |
| Unsupervised | no | find structure | clustering, dimensionality reduction |
| Semi-supervised | some | leverage unlabelled data | pseudo-labelling |
| Self-supervised | generated | learn representations | next-token, contrastive |
| Reinforcement | reward | learn a policy | RLHF, games, robotics |

#### The ML workflow

```
1. Frame the problem      → regression/classification/ranking? metric?
2. Collect data           → sources, labels, consent
3. Explore (EDA)          → distributions, missingness, outliers
4. Split                  → train/validation/test (or time-based)
5. Preprocess             → impute, encode, scale (fit on train)
6. Feature engineering    → domain features, interactions
7. Train baselines        → majority class / mean / linear model
8. Train candidates       → trees, ensembles, etc.
9. Evaluate               → cross-validation + held-out test
10. Tune                  → hyperparameters, threshold
11. Explain & validate    → feature importance, error analysis
12. Deploy & monitor      → drift, retraining
```

**Always establish a baseline.** A logistic regression or majority-class predictor tells you whether the complex model earns its complexity.

#### Regression vs classification

- **Regression:** continuous target (price, demand, latency).
- **Classification:** discrete label (churn, fraud, disease).
- **Ranking:** order items (search, recommendations).
- **Clustering:** no labels, group similar points.

#### The scikit-learn API

```python
model = Estimator(**params)
model.fit(X_train, y_train)
preds = model.predict(X_test)
probs = model.predict_proba(X_test)     # classifiers
score = model.score(X_test, y_test)
```

Transformers use `fit`, `transform`, `fit_transform`; predictors use `predict`. Pipelines compose both.

---

### 4.2 Linear regression

#### Model

```
ŷ = β₀ + β₁x₁ + ... + β_dx_d = Xβ
```

#### Loss: mean squared error

```
L(β) = (1/n) Σ (y_i − ŷ_i)²
```

#### Closed-form solution

```
β̂ = (XᵀX)⁻¹Xᵀy
```

Requires `XᵀX` invertible. With multicollinearity, use ridge or the pseudoinverse.

#### Gradient descent solution

```
β ← β − η · (2/n) Xᵀ(Xβ − y)
```

#### Assumptions

1. Linearity in parameters.
2. Independent errors.
3. Homoscedasticity.
4. Normal errors (for inference).
5. No perfect multicollinearity.

#### Metrics

```
MAE  = (1/n) Σ |y − ŷ|
MSE  = (1/n) Σ (y − ŷ)²
RMSE = √MSE
MAPE = (100/n) Σ |(y − ŷ)/y|     (careful with y≈0)
R²   = 1 − SS_res/SS_tot
```

- MAE is robust to outliers and in the target's units.
- RMSE penalises large errors and is also in target units.
- `R²` is unitless but can be negative on test data.
- MAPE is interpretable but unstable near zero.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("MAE", mean_absolute_error(y_test, pred))
print("RMSE", np.sqrt(mean_squared_error(y_test, pred)))
print("R2", r2_score(y_test, pred))
print("coef", model.coef_, "intercept", model.intercept_)
```

#### Polynomial regression

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

model = make_pipeline(PolynomialFeatures(degree=2, include_bias=False),
                      LinearRegression())
```

Higher degree → more variance; always validate.

#### When linear regression fails

- Non-linear relationships (use splines, trees, or polynomial features).
- Strong outliers (use robust regression/Huber).
- Count data (use Poisson regression).
- Binary target (use logistic regression).

---

### 4.3 Logistic regression

#### Model

```
z = wᵀx + b
p = σ(z) = 1 / (1 + e^(−z))
```

#### Loss: binary cross-entropy (log loss)

```
L = −(1/n) Σ [ y log p + (1−y) log(1−p) ]
```

#### Gradient

```
∂L/∂w = (1/n) Xᵀ(p − y)
```

This is the same form as linear regression with MSE — a useful unifying insight.

#### Odds and odds ratios

```
odds = p / (1−p)
log-odds = wᵀx + b
odds ratio for feature j = exp(w_j)
```

`exp(w_j)` is the multiplicative change in odds for a one-unit increase in `x_j`.

#### Decision boundary

Predict class 1 if `p ≥ threshold` (default 0.5). The boundary is linear in feature space. Adjust the threshold for imbalanced costs.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.4).astype(int)

print(confusion_matrix(y_test, preds))
print(classification_report(y_test, preds))
print("AUC", roc_auc_score(y_test, probs))
```

#### Multinomial logistic regression

For `K` classes, softmax:

```
p_k = exp(z_k) / Σ_j exp(z_j)
L = −Σ y_k log p_k
```

scikit-learn handles this automatically when the target has more than two classes.

#### Why logistic regression is still used

- Interpretable coefficients and odds ratios.
- Fast, low memory, strong baseline.
- Calibrated probabilities (with enough data).
- Works well with sparse high-dimensional text features.

#### Common pitfalls

- Not scaling features (convergence issues).
- Perfect separation → huge coefficients; use regularization.
- Using accuracy on imbalanced data.
- Interpreting coefficients as causal effects.

---

### 4.4 Regularization: ridge, lasso, elastic net

#### Ridge (L2)

```
L = MSE + α Σ w_j²
```

- Shrinks coefficients smoothly toward zero.
- Handles multicollinearity.
- Never sets coefficients exactly to zero.

#### Lasso (L1)

```
L = MSE + α Σ |w_j|
```

- Performs feature selection (some coefficients become exactly zero).
- Good for sparse high-dimensional data.
- Unstable with correlated features.

#### Elastic Net

```
L = MSE + α [ ρ Σ|w_j| + (1−ρ) Σ w_j² ]
```

Combines L1 and L2; `l1_ratio` controls the mix.

#### Geometric intuition

- L2 constraint is a circle; the optimum rarely lands on an axis → dense weights.
- L1 constraint is a diamond; the optimum often lands on a corner → sparse weights.

#### Scaling is mandatory

Regularization penalises coefficient magnitude, which depends on feature scale. Standardise features first.

```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet

ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.01)
enet = ElasticNet(alpha=0.01, l1_ratio=0.5)
```

#### Choosing alpha

Use cross-validation:

```python
from sklearn.linear_model import RidgeCV, LassoCV

ridge = RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5).fit(X_train, y_train)
print(ridge.alpha_)
```

#### Bayesian interpretation

- Gaussian prior → L2.
- Laplace prior → L1.
- Regularization is a prior toward simpler models.

---

### 4.5 k-Nearest Neighbours

#### Algorithm

1. Compute distance from query to all training points.
2. Select the `k` nearest.
3. Classification: majority vote (or distance-weighted).
4. Regression: average of neighbours.

```
distance: Euclidean (scale features first!)
```

#### Choosing k

- Small `k`: low bias, high variance, sensitive to noise.
- Large `k`: high bias, smoother boundaries.
- Use odd `k` for binary classification to avoid ties.
- Tune with cross-validation.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
model.fit(X_train, y_train)
```

#### Strengths and weaknesses

- **Pros:** no training, non-linear, intuitive.
- **Cons:** slow prediction (`O(n·d)`), memory-heavy, sensitive to scale and irrelevant features, curse of dimensionality.
- Use KD-trees/ball trees for low dimensions; approximate NN for large data.

#### Curse of dimensionality

As dimensions grow, distances concentrate and nearest neighbours become less meaningful. Reduce dimensions or use specialized indexes.

---

### 4.6 Naive Bayes

#### Bayes rule

```
P(y | x) ∝ P(y) P(x | y)
```

#### Naive assumption

Features are conditionally independent given the class:

```
P(x | y) = Π_j P(x_j | y)
```

This is usually false, yet the classifier works well for text.

#### Variants

| Variant | Likelihood | Use |
|---------|------------|-----|
| Gaussian | normal per feature | continuous features |
| Multinomial | counts | text, bag-of-words |
| Bernoulli | binary presence | binary features |

```python
from sklearn.naive_bayes import GaussianNB, MultinomialNB

model = MultinomialNB(alpha=1.0)   # alpha = Laplace smoothing
```

#### Laplace smoothing

```
P(x_j | y) = (count(x_j, y) + α) / (count(y) + α·|V|)
```

Prevents zero probabilities from dominating the product. `α=1` is standard.

#### Strengths and weaknesses

- **Pros:** extremely fast, works with small data, strong text baseline.
- **Cons:** independence assumption, poor probability calibration, correlated features hurt.

---

### 4.7 Support Vector Machines

#### Maximum-margin classifier

For linearly separable data, find the hyperplane that maximises the margin:

```
wᵀx + b = 0
margin = 2 / ‖w‖
```

Optimisation:

```
min ½‖w‖²
s.t. y_i(wᵀx_i + b) ≥ 1
```

#### Soft margin (hinge loss)

```
L = Σ max(0, 1 − y_i(wᵀx_i + b)) + λ‖w‖²
```

The slack allows misclassification; `C` controls the trade-off (large `C` = less regularization).

#### Kernel trick

Replace dot products with a kernel:

```
linear:   K(x, z) = xᵀz
polynomial: K(x, z) = (γxᵀz + r)^d
RBF:      K(x, z) = exp(−γ‖x − z‖²)
```

This implicitly maps to a higher-dimensional space without computing the mapping.

```python
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", probability=True))
model.fit(X_train, y_train)
```

#### Strengths and weaknesses

- **Pros:** effective in high dimensions, strong margin, kernels for non-linearity.
- **Cons:** slow on large datasets (`O(n²)`–`O(n³)`), sensitive to `C`/`γ`, needs scaling, probability calibration is costly.

---

### 4.8 Decision trees

#### Structure

- **Root:** first split.
- **Internal nodes:** tests on features.
- **Branches:** outcomes.
- **Leaves:** predictions.

#### Splitting criteria

**Entropy:**

```
H(S) = −Σ p_i log₂ p_i
Information gain = H(parent) − Σ (|S_v|/|S|) H(S_v)
```

**Gini impurity:**

```
Gini(S) = 1 − Σ p_i²
```

Gini is cheaper; both usually give similar trees.

#### Regression trees

Split to minimise MSE within leaves:

```
MSE = (1/n) Σ (y_i − ȳ_leaf)²
```

#### Growing and pruning

- Grow greedily by choosing the best split.
- Stop with `max_depth`, `min_samples_split`, `min_samples_leaf`.
- Prune via cost-complexity (`ccp_alpha`) to reduce overfitting.

```python
from sklearn.tree import DecisionTreeClassifier, export_text

tree = DecisionTreeClassifier(
    criterion="gini", max_depth=4, min_samples_leaf=5, random_state=42
)
tree.fit(X_train, y_train)
print(export_text(tree, feature_names=list(X.columns)))
```

#### Strengths and weaknesses

- **Pros:** interpretable, handles non-linearity and interactions, no scaling needed.
- **Cons:** high variance, unstable, prone to overfitting; a single tree is rarely the best model.

#### Feature importance

Impurity-based importance is biased toward high-cardinality features; permutation importance is more reliable.

```python
from sklearn.inspection import permutation_importance

result = permutation_importance(tree, X_test, y_test, n_repeats=10, random_state=42)
```

---

### 4.9 Ensembles: bagging, random forest, boosting

#### Bagging

Train many models on bootstrap samples and average/vote. Reduces variance.

#### Random forest

Bagging + random feature subsets at each split. Decorrelates trees.

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    max_features="sqrt",
    n_jobs=-1,
    random_state=42,
)
rf.fit(X_train, y_train)
```

**Key hyperparameters:**

- `n_estimators`: more is better (diminishing returns), no overfitting from adding trees.
- `max_features`: `sqrt(d)` for classification, `d/3` for regression.
- `max_depth` / `min_samples_leaf`: control overfitting.
- `class_weight`: handle imbalance.

**Out-of-bag (OOB) score** is a free validation estimate:

```python
rf = RandomForestClassifier(oob_score=True, random_state=42)
```

#### Boosting

Sequentially fit models to correct previous errors.

**AdaBoost:** reweight misclassified samples.
**Gradient boosting:** fit each new tree to the negative gradient (residuals) of the loss.

```
F_0 = constant
F_m = F_{m−1} + η · h_m
```

where `h_m` fits the residuals and `η` is the learning rate.

```python
from sklearn.ensemble import GradientBoostingClassifier

gb = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=42
)
gb.fit(X_train, y_train)
```

### 4.10 XGBoost, LightGBM, CatBoost

#### XGBoost

Regularized gradient boosting with second-order approximations:

```
Obj = Σ L(y_i, ŷ_i) + Σ Ω(f_k)
Ω(f) = γT + ½λ‖w‖²
```

- Handles missing values.
- Column and row subsampling.
- Early stopping.
- Strong tabular performance.

```python
from xgboost import XGBClassifier

model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    eval_metric="logloss",
    early_stopping_rounds=50,
    random_state=42,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
```

#### LightGBM

- Leaf-wise growth (faster, lower memory).
- Native categorical support.
- Great for large datasets.

```python
from lightgbm import LGBMClassifier

model = LGBMClassifier(
    n_estimators=500, learning_rate=0.05, num_leaves=31,
    subsample=0.8, colsample_bytree=0.8, random_state=42
)
```

#### CatBoost

- Ordered boosting reduces target leakage.
- Excellent categorical handling.
- Strong defaults.

#### Comparison

| Feature | XGBoost | LightGBM | CatBoost |
|---------|---------|----------|----------|
| Growth | level-wise | leaf-wise | symmetric |
| Speed | moderate | fast | moderate |
| Categoricals | encoded | native | native |
| Overfitting risk | moderate | higher (leaf-wise) | lower |
| Best for | general | large data | categorical-heavy |

#### Practical guidance

1. Start with LightGBM or XGBoost on tabular data.
2. Use early stopping on a validation set.
3. Tune learning rate (0.01–0.1), depth/leaves, and subsampling.
4. Watch for leakage; boosted trees exploit it aggressively.
5. Use SHAP for explanations.

---

### 4.11 Clustering

#### k-means

**Objective:**

```
minimize Σ_k Σ_{x∈C_k} ‖x − μ_k‖²
```

**Algorithm (Lloyd's):**

1. Initialize `k` centroids (k-means++).
2. Assign each point to the nearest centroid.
3. Recompute centroids as the mean of assigned points.
4. Repeat until convergence.

```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42)
labels = kmeans.fit_predict(X_scaled)
print(kmeans.inertia_)
```

**Choosing k:**

- **Elbow method:** plot inertia vs `k`, look for a bend.
- **Silhouette score:** `(b−a)/max(a,b)` per point; higher is better.
- Domain knowledge.

```python
from sklearn.metrics import silhouette_score
print(silhouette_score(X_scaled, labels))
```

**Assumptions:** spherical clusters, similar size, Euclidean distance. Scale features first.

#### Hierarchical clustering

- **Agglomerative (bottom-up):** start with each point, merge closest clusters.
- **Linkage:** single, complete, average, Ward.
- Dendrogram visualises merges.

```python
from scipy.cluster.hierarchy import linkage, dendrogram

Z = linkage(X_scaled, method="ward")
dendrogram(Z)
```

#### DBSCAN

Density-based; finds arbitrary shapes and marks outliers as noise.

```python
from sklearn.cluster import DBSCAN

db = DBSCAN(eps=0.5, min_samples=5)
labels = db.fit_predict(X_scaled)   # -1 = noise
```

**Parameters:** `eps` (neighbourhood radius), `min_samples` (density threshold).

#### Clustering metrics

- **Silhouette:** cohesion vs separation.
- **Davies–Bouldin:** lower is better.
- **Calinski–Harabasz:** higher is better.
- **Adjusted Rand Index / NMI:** when true labels exist.

---

### 4.12 Dimensionality reduction

#### PCA

Covered in Part 1.4. Use for compression, denoising, visualization, and speed.

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=0.95)      # keep 95% variance
X_pca = pca.fit_transform(X_scaled)
```

#### t-SNE

Non-linear, preserves local neighbourhoods; great for visualization, not for features.

```python
from sklearn.manifold import TSNE

X_tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto",
              init="pca", random_state=42).fit_transform(X_scaled)
```

- Perplexity ~5–50; tune.
- Distances between clusters are not meaningful.
- Slow on large datasets; use PCA first.

#### UMAP

Faster than t-SNE, preserves more global structure, supports transform.

```python
import umap

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
X_umap = reducer.fit_transform(X_scaled)
```

#### Linear discriminant analysis (LDA)

Supervised dimensionality reduction; maximises class separation. Assumes normal class distributions and equal covariance.

---

### 4.13 Model evaluation

#### Confusion matrix (binary)

```
                 Predicted 0    Predicted 1
Actual 0            TN             FP
Actual 1            FN             TP
```

```python
from sklearn.metrics import confusion_matrix
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
```

#### Classification metrics

```
Accuracy    = (TP + TN) / (TP + TN + FP + FN)
Precision   = TP / (TP + FP)          # of predicted positives, how many are right
Recall      = TP / (TP + FN)          # of actual positives, how many we found
Specificity = TN / (TN + FP)
F1          = 2PR / (P + R)
FPR         = FP / (FP + TN)
FNR         = FN / (FN + TP)
```

- **Accuracy** is misleading with imbalance.
- **Precision** matters when false positives are costly (spam filters, fraud alerts).
- **Recall** matters when false negatives are costly (cancer screening, security).
- **F1** balances precision and recall.
- **Macro F1** averages per class equally; **weighted F1** weights by support; **micro F1** equals accuracy for single-label multiclass.

```python
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report)

print(accuracy_score(y_test, y_pred))
print(precision_score(y_test, y_pred, average="weighted", zero_division=0))
print(recall_score(y_test, y_pred, average="weighted"))
print(f1_score(y_test, y_pred, average="weighted"))
print(classification_report(y_test, y_pred))
```

#### ROC-AUC and PR-AUC

- **ROC curve:** TPR vs FPR across thresholds.
- **AUC:** probability that a random positive is ranked above a random negative; 0.5 = random.
- **PR curve:** precision vs recall; better for rare positives.
- **PR-AUC (average precision):** more informative than ROC-AUC under severe imbalance.

```python
from sklearn.metrics import roc_auc_score, average_precision_score

probs = model.predict_proba(X_test)[:, 1]
print(roc_auc_score(y_test, probs))
print(average_precision_score(y_test, probs))
```

#### Regression metrics

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)
```

#### Handling imbalanced data

1. **Better metric:** PR-AUC, recall, F1, cost-sensitive evaluation.
2. **Class weights:** `class_weight="balanced"`.
3. **Resampling:** random oversampling, SMOTE, undersampling.
4. **Threshold tuning:** choose based on the cost matrix.
5. **Ensembles:** balanced random forest, EasyEnsemble.
6. **Collect more positives** when possible.

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

pipeline = ImbPipeline([
    ("scale", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("clf", LogisticRegression(max_iter=1000)),
])
```

**Important:** resample only the training set, never the test set.

#### Threshold selection

```python
import numpy as np
from sklearn.metrics import f1_score

thresholds = np.linspace(0.1, 0.9, 81)
scores = [f1_score(y_test, (probs >= t).astype(int)) for t in thresholds]
best_t = thresholds[int(np.argmax(scores))]
```

---

### 4.14 Cross-validation and tuning

#### Why cross-validation

A single train/test split is noisy. `k`-fold CV averages performance across folds and uses data efficiently.

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring="f1_weighted")
print(scores.mean(), scores.std())
```

#### CV variants

| Variant | Use |
|---------|-----|
| KFold | regression |
| StratifiedKFold | classification, preserves class balance |
| GroupKFold | groups (same patient/user) |
| TimeSeriesSplit | temporal data |
| LeaveOneOut | tiny datasets (expensive) |

#### Data leakage in CV

- Fit scalers/encoders **inside** the pipeline so they are fit per fold.
- Group rows by entity to avoid the same entity in train and validation.
- For time series, always validate on the future.

#### Hyperparameter tuning

```python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from scipy.stats import loguniform

param_grid = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [None, 5, 10],
    "clf__min_samples_leaf": [1, 3, 5],
}

search = GridSearchCV(pipeline, param_grid, cv=5, scoring="f1_weighted", n_jobs=-1)
search.fit(X_train, y_train)
print(search.best_params_, search.best_score_)
```

```python
# Random search for large spaces
search = RandomizedSearchCV(
    pipeline,
    {"clf__n_estimators": [100, 300, 500],
     "clf__max_depth": [None, 3, 5, 8],
     "clf__min_samples_leaf": [1, 2, 4]},
    n_iter=20, cv=5, scoring="f1_weighted", random_state=42, n_jobs=-1,
)
```

- Grid search: exhaustive, expensive.
- Random search: better for high-dimensional spaces.
- Bayesian optimization (Optuna) for expensive models.
- Always keep a final untouched test set.

---

### 4.15 Pipelines and leakage

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("encode", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

pipeline = Pipeline([("prep", preprocess), ("clf", RandomForestClassifier(random_state=42))])
pipeline.fit(X_train, y_train)
```

**Why pipelines matter:**

- No leakage: transformations are fit only on training folds.
- Reproducibility: one object encapsulates preprocessing + model.
- Deployment: the same object can be serialized and served.
- Tuning: hyperparameters of both preprocessing and model can be searched.

---

### 4.16 The 11-question exam walkthrough

The source `module0002-0002.md` describes a hands-on exam with 11 questions on one dataset. Here is the full workflow with corrected, explained code.

#### Setup

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

df = pd.read_csv("data.csv")
```

#### Q1 — Count of target categories

```python
print(df["target"].value_counts())
print(df["target"].value_counts(normalize=True))
```

`value_counts` returns counts sorted descending; `normalize=True` gives proportions.

#### Q2 — Total null values

```python
print(df.isna().sum())          # per column
print(df.isna().sum().sum())    # total
print(df.isna().mean())         # fraction missing
```

#### Q3 — Scatter plot

```python
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="feature1", y="feature2", hue="target")
plt.title("Feature 1 vs Feature 2")
plt.tight_layout()
plt.show()
```

#### Q4 — Discretization

Rules: `small` if `<12`, `medium` if `12 ≤ x ≤ 15`, `large` if `>15`.

```python
def band(x):
    if x < 12:
        return "small"
    if x <= 15:
        return "medium"
    return "large"

df["feature1_band"] = df["feature1"].apply(band)

# Vectorised equivalent
df["feature1_band"] = pd.cut(
    df["feature1"], bins=[-np.inf, 12, 15, np.inf],
    labels=["small", "medium", "large"], right=True
)
```

Note the boundary: `pd.cut` with `right=True` includes the right edge, so 12 is medium and 15 is medium.

#### Q5 — Preprocess: drop nulls, encode, scale, split X/y

```python
df = df.dropna().copy()

X = df.drop(columns=["target"])
y = df["target"]

# Encode target
target_encoder = LabelEncoder()
y_encoded = target_encoder.fit_transform(y)

# Encode categorical features
X = pd.get_dummies(X, drop_first=True)

# Split BEFORE scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Scale after split (fit on train only)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Correction vs the source:** the source scales before splitting, which leaks test statistics. Always split first.

#### Q6 — Train/test split

Included above. Use `stratify=y` for classification to preserve class proportions.

#### Q7 — Logistic regression

```python
log_reg = LogisticRegression(max_iter=1000, multi_class="auto")
log_reg.fit(X_train_scaled, y_train)
y_pred_lr = log_reg.predict(X_test_scaled)

print(confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr, zero_division=0))
```

#### Q8 — Random forest

```python
rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)          # no scaling needed
y_pred_rf = rf.predict(X_test)

print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf, zero_division=0))
```

#### Q9 — Gradient boosting

```python
gb = GradientBoostingClassifier(random_state=42)
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)

print(confusion_matrix(y_test, y_pred_gb))
print(classification_report(y_test, y_pred_gb, zero_division=0))
```

#### Q10 — Choose the best model

```python
results = {
    "logistic": f1_score(y_test, y_pred_lr, average="weighted"),
    "random_forest": f1_score(y_test, y_pred_rf, average="weighted"),
    "gradient_boosting": f1_score(y_test, y_pred_gb, average="weighted"),
}
best = max(results, key=results.get)
print(results, "best:", best)
```

**Exam tip:** the question is usually an MCQ asking which model has the highest weighted F1. Compute all three, compare, and select.

#### Q11 — Retrain the best model

```python
best_model = {"logistic": log_reg, "random_forest": rf,
              "gradient_boosting": gb}[best]
best_model.fit(X_train_scaled if best == "logistic" else X_train, y_train)
```

The source retrains GradientBoosting on the full `X, y`, which is acceptable for a final model but leaves no held-out evaluation. Prefer retraining on train+validation after evaluation, and keep a test set for the final report.

#### Additional confusion-matrix questions

```python
cm = confusion_matrix(y_test, y_pred_gb)
tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (None, None, None, None)

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
fpr = fp / (fp + tn)
fnr = fn / (fn + tp)
```

For multiclass, use `average="weighted"` or compute per class.

**Situational mapping:**

- "False positives are costly" → maximise **precision**.
- "False negatives are costly" → maximise **recall**.
- "Balance both" → maximise **F1**.
- "How many negatives did we wrongly flag?" → **FPR**.
- "How many positives did we miss?" → **FNR**.

#### Q18 — Regression with weighted F1

The source asks for a regression model evaluated with weighted F1. That is conceptually inconsistent: F1 is a classification metric. The likely intent is either:

1. A **classification** task with a regression model used incorrectly, or
2. A regression task evaluated with **RMSE/MAE/R²**, or
3. A regression output thresholded into classes before F1.

The correct answer for a regression task:

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

reg = LinearRegression()
reg.fit(X_train, y_train)
pred = reg.predict(X_test)
print("MAE", mean_absolute_error(y_test, pred))
print("RMSE", np.sqrt(mean_squared_error(y_test, pred)))
print("R2", r2_score(y_test, pred))
```

If the exam insists on weighted F1, explicitly convert the target to bins and document the choice.

---

### 4.17 Car evaluation dataset case

`module0001-0001.md` mentions the Kaggle **Car Evaluation** dataset and algorithms: regression, classification, clustering, PCA, random forest, k-means.

#### Dataset

Features: `buying`, `maint`, `doors`, `persons`, `lug_boot`, `safety`; target: `class` (unacc, acc, good, vgood).

#### Load and inspect

```python
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
cols = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
df = pd.read_csv(url, names=cols)
print(df.shape, df["class"].value_counts())
```

#### Preprocess + model

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

X = df.drop(columns=["class"])
y = df["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), X.columns.tolist())
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
])
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))
```

#### Clustering + PCA

```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

X_encoded = pd.get_dummies(X, drop_first=True)
X_scaled = StandardScaler().fit_transform(X_encoded)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
labels = kmeans.fit_predict(X_scaled)

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="viridis", s=15)
plt.title("KMeans clusters (PCA projection)")
plt.show()
```

**Caveat:** PCA on one-hot encoded categorical data is not ideal; it is shown because the exam asks for it. For pure categorical data, use correspondence analysis or embed categories.

#### Key exam insight

The dataset is **multiclass classification**, not regression. If asked for "regression, classification, clustering, PCA", map each algorithm to the correct task:

- Regression: not applicable unless you predict an ordinal encoding of class.
- Classification: logistic regression, random forest, gradient boosting.
- Clustering: k-means on encoded features.
- PCA: visualization/compression.

---

### 4.18 Exercises

1. Implement linear regression with gradient descent and compare to `LinearRegression`.
2. Derive the logistic regression gradient and verify it numerically.
3. Compare L1, L2, and elastic net on a dataset with correlated features.
4. Tune `k` for k-NN and plot the validation curve.
5. Implement a decision tree split criterion (Gini) for one feature.
6. Compare random forest, XGBoost, and LightGBM with cross-validation.
7. Cluster a dataset with k-means, DBSCAN, and hierarchical clustering; compare silhouettes.
8. Build a full pipeline with `ColumnTransformer` and tune it with `GridSearchCV`.
9. Compute precision, recall, F1, FPR, FNR from a confusion matrix and explain when each matters.
10. Take the 11-question exam workflow and run it end-to-end on a real dataset.

---

## Part 5 — Natural Language Processing

> **Why this part matters:** `module0001-0001.md` lists NLP as a full section (10–15 marks) and the MCQs specifically mention NLTK tokenization, stemming, and Rasa chatbots. NLP is also the bridge from classical ML to Transformers.

---

### 5.1 Text preprocessing

Raw text is noisy. Preprocessing decisions strongly affect downstream quality.

#### Standard pipeline

```
raw text
  → lower-case (sometimes)
  → remove HTML/URLs/emails
  → expand contractions
  → remove punctuation/special characters
  → tokenize
  → remove stopwords (carefully)
  → stem or lemmatize
  → normalize (numbers, dates, emojis)
```

```python
import re

def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)                 # HTML
    text = re.sub(r"http\S+|www\.\S+", " ", text)        # URLs
    text = re.sub(r"\S+@\S+", " ", text)                 # emails
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)         # punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()
```

#### Should you lowercase?

- **Yes** for topic classification, sentiment, search.
- **No** for NER, POS tagging, case-sensitive entities (product codes, names).
- Modern transformer tokenizers handle case via subwords, so lowercasing is less critical.

#### Stopwords

Common words ("the", "is", "and") that carry little topical signal.

```python
from nltk.corpus import stopwords
stop = set(stopwords.words("english"))
```

**Caution:** removing "not", "no", "but" destroys negation and sentiment. For sentiment, keep negation words or use negation handling.

#### Contractions

```python
CONTRACTIONS = {
    "don't": "do not", "can't": "cannot", "won't": "will not",
    "i'm": "i am", "it's": "it is", "they're": "they are",
}
def expand(text: str) -> str:
    return re.sub(r"\b\w+'\w+\b", lambda m: CONTRACTIONS.get(m.group(0).lower(), m.group(0)), text)
```

#### Handling emojis and social text

- Map emojis to text (for example, a smiling emoji becomes "happy") for sentiment.
- Remove mentions/hashtags or keep the hashtag text.
- Normalize repeated characters ("sooooo" → "soo" or "so").

---

### 5.2 Tokenization with NLTK

Tokenization splits text into sentences or words.

```python
import nltk
nltk.download("punkt")
nltk.download("punkt_tab")

from nltk.tokenize import word_tokenize, sent_tokenize, RegexpTokenizer

text = "Dr. Smith didn't arrive at 5 p.m. He was late!"

print(sent_tokenize(text))
# ['Dr. Smith didn\'t arrive at 5 p.m.', 'He was late!']

print(word_tokenize(text))
# ['Dr.', 'Smith', 'did', "n't", 'arrive', 'at', '5', 'p.m.', 'He', 'was', 'late', '!']

tokenizer = RegexpTokenizer(r"\w+")
print(tokenizer.tokenize(text))
# ['Dr', 'Smith', 'didn', 't', 'arrive', 'at', '5', 'p', 'm', 'He', 'was', 'late']
```

#### Tokenizer types

| Tokenizer | Behaviour |
|-----------|-----------|
| `word_tokenize` | Penn Treebank rules; splits contractions |
| `sent_tokenize` | sentence boundaries, handles abbreviations |
| `RegexpTokenizer` | custom pattern |
| `TreebankWordTokenizer` | aggressive contraction splitting |
| `TweetTokenizer` | handles hashtags, mentions, emojis |
| spaCy tokenizer | fast, language-specific, rule-based |

```python
from nltk.tokenize import TweetTokenizer
tw = TweetTokenizer(strip_handles=True, reduce_len=True)
print(tw.tokenize("@user I loooove this! #NLP :)"))
```

#### spaCy

```python
import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is looking at buying U.K. startup for $1 billion.")

print([token.text for token in doc])
print([(ent.text, ent.label_) for ent in doc.ents])
print([(token.text, token.pos_, token.dep_) for token in doc[:5]])
```

spaCy tokens carry linguistic annotations (lemma, POS, dependency, entity), which NLTK requires separate tools for.

---

### 5.3 Stemming vs lemmatization

#### Stemming

Heuristic chopping of word endings. Fast, no dictionary, may produce non-words.

```python
from nltk.stem import PorterStemmer, SnowballStemmer, LancasterStemmer

porter = PorterStemmer()
print([porter.stem(w) for w in ["running", "runs", "runner", "better", "studies"]])
# ['run', 'run', 'runner', 'better', 'studi']
```

| Stemmer | Notes |
|---------|-------|
| Porter | classic, gentle |
| Snowball | improved Porter, multilingual |
| Lancaster | aggressive, can over-stem |

#### Lemmatization

Dictionary-based reduction to the canonical form, using POS.

```python
from nltk.stem import WordNetLemmatizer
nltk.download("wordnet")
nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()
print(lemmatizer.lemmatize("running", pos="v"))   # run
print(lemmatizer.lemmatize("better", pos="a"))    # good
print(lemmatizer.lemmatize("studies", pos="n"))   # study
```

#### Comparison

| Aspect | Stemming | Lemmatization |
|--------|----------|---------------|
| Method | rule-based suffix removal | dictionary + morphology |
| Speed | faster | slower |
| Output | may be non-word | valid word |
| Context | ignores POS | uses POS |
| Use | search, quick baselines | linguistically precise tasks |

**Rule:** lemmatize when meaning matters; stem when speed and recall matter.

---

### 5.4 POS tagging and NER

#### Part-of-speech tagging

```python
import nltk
nltk.download("averaged_perceptron_tagger")
nltk.download("averaged_perceptron_tagger_eng")

tokens = word_tokenize("The quick brown fox jumps over the lazy dog.")
print(nltk.pos_tag(tokens))
# [('The','DT'), ('quick','JJ'), ('brown','JJ'), ('fox','NN'), ...]
```

Common tags: `NN` noun, `VB` verb, `JJ` adjective, `RB` adverb, `DT` determiner, `IN` preposition, `PRP` pronoun.

#### Named Entity Recognition

```python
from nltk import ne_chunk, pos_tag, word_tokenize

text = "Barack Obama visited Paris in 2015."
tree = ne_chunk(pos_tag(word_tokenize(text)))
print(tree)
```

spaCy is easier:

```python
for ent in nlp("Barack Obama visited Paris in 2015.").ents:
    print(ent.text, ent.label_)
# Barack Obama PERSON
# Paris GPE
# 2015 DATE
```

**Uses:** information extraction, redaction, search, knowledge graphs, résumé parsing.

#### Dependency parsing

spaCy exposes heads and dependency labels:

```python
for token in nlp("The cat sat on the mat."):
    print(token.text, token.dep_, token.head.text)
```

Used for relation extraction and question answering.

---

### 5.5 Bag of words, n-grams, TF-IDF

#### Bag of words (BoW)

Represent a document by token counts, ignoring order.

```python
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "cats and dogs are friends",
]
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(corpus)
print(vectorizer.get_feature_names_out())
print(X.toarray())
```

#### N-grams

Capture local order:

```python
bigrams = CountVectorizer(ngram_range=(1, 2))
```

- Unigrams: single words.
- Bigrams: pairs ("not good").
- Trigrams: triples.

Higher `n` → more context, sparser features, more memory.

#### TF-IDF

```
TF(t, d)  = count(t, d) / |d|              (or raw count)
IDF(t)    = log((1 + N) / (1 + df(t))) + 1  (sklearn smoothing)
TF-IDF    = TF × IDF
```

- Terms frequent in a document but rare across the corpus score high.
- scikit-learn L2-normalises rows by default.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.9,
    sublinear_tf=True,
)
X = tfidf.fit_transform(corpus)
print(X.shape)
```

#### Text classification with TF-IDF

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))
```

This is a strong baseline for many text tasks and often beats naive deep learning on small datasets.

#### Hashing vectorizer

For very large corpora, `HashingVectorizer` avoids storing a vocabulary but loses interpretability.

---

### 5.6 Word embeddings

#### One-hot limitations

- High-dimensional and sparse.
- No notion of similarity.
- Cannot generalise to unseen words.

#### Word2Vec

Two architectures:

- **CBOW:** predict the centre word from context.
- **Skip-gram:** predict context words from the centre.

Training uses a sliding window and negative sampling / hierarchical softmax.

```python
from gensim.models import Word2Vec

sentences = [["the", "cat", "sat"], ["the", "dog", "sat"]]
model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, sg=1)
print(model.wv["cat"])
print(model.wv.most_similar("cat"))
```

#### GloVe

Factorises a global word–word co-occurrence matrix. Vectors capture global statistics.

#### fastText

Represents words as sums of character n-grams, handling morphology and OOV words.

#### Contextual embeddings

Word2Vec/GloVe give one vector per word. ELMo/BERT/GPT produce different vectors per context ("bank" in river vs finance). This is the foundation of modern NLP.

#### Properties and caveats

- Analogies: `king − man + woman ≈ queen` (imperfect and biased).
- Cosine similarity is standard.
- Embeddings encode social biases; audit and mitigate.
- Static embeddings are largely superseded by contextual models for accuracy, but remain useful for speed and interpretability.

---

### 5.7 Text classification

#### Full pipeline

```
clean → tokenize → vectorize (TF-IDF or embeddings) → classifier → evaluate
```

#### Models

| Model | Strengths |
|-------|-----------|
| Naive Bayes | fast, strong baseline |
| Logistic regression | interpretable, calibrated |
| Linear SVM | high-dimensional text |
| Random forest | non-linear, less common for text |
| Fine-tuned transformer | best accuracy, more data/compute |

#### Handling class imbalance in text

- Class weights.
- Threshold tuning.
- Resampling (careful with duplicates).
- Macro F1 as the metric.

#### Error analysis

Inspect false positives/negatives, label noise, ambiguous examples, and domain shift. Most gains come from data quality, not model swaps.

---

### 5.8 Sentiment analysis

#### Lexicon-based: VADER

```python
from nltk.sentiment import SentimentIntensityAnalyzer
nltk.download("vader_lexicon")

sia = SentimentIntensityAnalyzer()
print(sia.polarity_scores("I love this product!"))
# {'neg': 0.0, 'neu': 0.31, 'pos': 0.69, 'compound': 0.6696}
```

VADER handles emojis, capitalization, and intensifiers; good for social media, no training required.

#### Supervised

TF-IDF + logistic regression, or a fine-tuned transformer. Use labelled reviews with 3–5 classes.

#### Challenges

- Sarcasm and irony.
- Negation ("not bad").
- Aspect-based sentiment ("battery great, screen terrible").
- Domain shift (movie reviews vs product reviews).
- Label noise and annotator disagreement.

#### Aspect-based sentiment

Extract aspects (battery, screen) and classify sentiment per aspect. Requires aspect-level labels or an LLM.

---

### 5.9 Rasa chatbots

Rasa is an open-source framework for conversational AI with two parts:

- **NLU:** intent classification and entity extraction.
- **Core:** dialogue management (stories, rules, actions).

#### Project structure

```
mybot/
  config.yml          # NLU pipeline and policies
  domain.yml          # intents, entities, slots, responses, actions
  data/
    nlu.yml           # training examples
    stories.yml       # conversation flows
    rules.yml         # deterministic rules
  actions/
    actions.py        # custom actions
  endpoints.yml
```

#### `config.yml`

```yaml
language: en
pipeline:
  - name: WhitespaceTokenizer
  - name: RegexFeaturizer
  - name: LexicalSyntacticFeaturizer
  - name: CountVectorsFeaturizer
  - name: DIETClassifier
    epochs: 100
  - name: EntitySynonymMapper

policies:
  - name: MemoizationPolicy
  - name: RulePolicy
  - name: TEDPolicy
    max_history: 5
    epochs: 100
```

#### `nlu.yml`

```yaml
version: "3.1"
nlu:
  - intent: greet
    examples: |
      - hi
      - hello
      - good morning

  - intent: book_table
    examples: |
      - book a table for [four](party_size) at [7pm](time)
      - reserve a table tomorrow
```

#### `domain.yml`

```yaml
version: "3.1"
intents:
  - greet
  - book_table
entities:
  - party_size
  - time
slots:
  party_size:
    type: text
    mappings:
      - type: from_entity
        entity: party_size
responses:
  utter_greet:
    - text: "Hello! How can I help?"
actions:
  - action_check_availability
```

#### `stories.yml`

```yaml
version: "3.1"
stories:
  - story: book a table
    steps:
      - intent: greet
      - action: utter_greet
      - intent: book_table
      - action: action_check_availability
```

#### Custom action

```python
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher

class ActionCheckAvailability(Action):
    def name(self):
        return "action_check_availability"

    def run(self, dispatcher, tracker, domain):
        size = tracker.get_slot("party_size")
        dispatcher.utter_message(text=f"Checking availability for {size}...")
        return []
```

#### Training and running

```bash
rasa train
rasa run actions
rasa shell
```

#### Exam points

- Rasa separates **NLU** (understanding) from **Core** (dialogue).
- Stories teach dialogue; rules enforce deterministic behaviour.
- Custom actions call external APIs.
- `domain.yml` defines the universe of intents, entities, slots, responses.

---

### 5.10 Evaluation

#### Classification

Use precision/recall/F1 per class, macro/weighted averages, and confusion matrices. Accuracy is misleading for imbalance.

#### Language modelling

**Perplexity** = `exp(cross-entropy)`. Lower is better; only comparable across the same tokenizer.

#### Translation

**BLEU:** n-gram precision with a brevity penalty. Correlates weakly with human judgement.

#### Summarisation

**ROUGE-N:** n-gram recall against references. **ROUGE-L:** longest common subsequence.

#### Speech

**WER** (word error rate) = `(S + D + I) / N`.

#### Human evaluation

For generation, use Likert scales, pairwise preference, and rubric-based judging. Always report inter-annotator agreement.

---

### 5.11 Exam MCQ topics

The source MCQs mention:

- **NLTK tokenize** — know `word_tokenize`, `sent_tokenize`, `RegexpTokenizer`.
- **Stemming in detail** — Porter vs Snowball vs Lancaster; stemming produces stems, not words.
- **Scikit-learn impute** — `SimpleImputer(strategy=...)`, `KNNImputer`.
- **SciPy linalg** — `scipy.linalg` vs `numpy.linalg`; solve, eig, svd.
- **NumPy array arguments** — `axis`, `dtype`, `shape`, `reshape(-1)`.
- **Matplotlib** — `plt.plot`, `scatter`, `hist`, labels, subplots.
- **Pandas concat/buffer** — `pd.concat(axis=0/1)`, `ignore_index`.
- **Pandas Series** — labelled 1-D array; `.values`, `.index`, `.iloc`.
- **Sparse series** — `pd.SparseSeries` (legacy) / `SparseArray`; memory efficiency.
- **Evaluation metrics** — precision, recall, F1, confusion matrix.
- **Rasa chatbot** — NLU vs Core, domain, stories.

#### Quick answers

| Question | Answer |
|----------|--------|
| `word_tokenize` returns? | list of word tokens |
| `sent_tokenize` returns? | list of sentences |
| Porter stem of "studies"? | "studi" |
| Lemma of "better"? | "good" (adjective) |
| `TfidfVectorizer` output? | sparse matrix |
| `SimpleImputer(strategy="median")`? | replaces NaN with column median |
| `np.reshape(-1, 1)`? | one column, inferred rows |
| `pd.concat([a,b], axis=1)`? | side-by-side columns |
| Rasa NLU does? | intent + entity extraction |
| Rasa Core does? | dialogue management |

---

### 5.12 Exercises

1. Build a text-cleaning function and test it on HTML, URLs, emojis, and contractions.
2. Compare `word_tokenize`, `TweetTokenizer`, and a regex tokenizer on the same text.
3. Stem and lemmatize 20 words; compare outputs and explain differences.
4. Extract named entities from 10 news sentences with spaCy; compute per-type counts.
5. Build a TF-IDF + logistic regression classifier on a public dataset; report macro F1.
6. Visualise the top 20 TF-IDF terms per class.
7. Train Word2Vec on a corpus and inspect nearest neighbours; find one biased analogy.
8. Build a VADER sentiment analyser and compare with a supervised model.
9. Create a minimal Rasa bot with two intents and one custom action.
10. Evaluate a summariser with ROUGE and critique the metric.

---

## Part 6 — Deep Learning

> **Why this part matters:** `module0001-0001.md` lists DL as a section (often 10 marks) and `Roadmap.md` requires building a Transformer from scratch in PyTorch. Deep learning is also the foundation for every modern LLM.

---

### 6.1 Perceptron and multilayer perceptron

#### Perceptron

```
z = wᵀx + b
ŷ = step(z)
```

A single perceptron can only learn linearly separable functions (not XOR).

#### Multilayer perceptron (MLP)

```
h₁ = σ(W₁x + b₁)
h₂ = σ(W₂h₁ + b₂)
ŷ  = softmax(W₃h₂ + b₃)
```

A network with at least one hidden layer and a non-linear activation is a **universal approximator** (given enough width).

#### Why non-linearity

Without activations, stacked linear layers collapse to a single linear map:

```
W₂(W₁x) = (W₂W₁)x
```

Non-linearity is what gives depth its power.

#### Parameter count

For a layer with `d_in` inputs and `d_out` outputs:

```
weights: d_in × d_out
biases:  d_out
total:   d_out(d_in + 1)
```

Example: `784 → 256 → 10`:

```
256×784 + 256 = 200,960
10×256 + 10   = 2,570
total         = 203,530
```

---

### 6.2 Activations and losses

#### Activations

| Function | Formula | Range | Notes |
|----------|---------|-------|-------|
| Sigmoid | `1/(1+e^-z)` | (0,1) | saturates, vanishing gradients |
| Tanh | `(e^z−e^-z)/(e^z+e^-z)` | (−1,1) | zero-centred, still saturates |
| ReLU | `max(0,z)` | [0,∞) | cheap, sparse, dying ReLU |
| Leaky ReLU | `max(αz,z)` | (−∞,∞) | fixes dying ReLU |
| GELU | `z·Φ(z)` | ≈(−0.17,∞) | smooth, Transformers |
| SiLU/Swish | `z·σ(z)` | ≈(−0.28,∞) | LLaMA, efficient |
| Softmax | `e^{z_i}/Σe^{z_j}` | (0,1), sums 1 | multiclass output |

#### Loss functions

**Regression:**

```
MSE  = (1/n) Σ (y − ŷ)²
MAE  = (1/n) Σ |y − ŷ|
Huber = MSE for small errors, MAE for large
```

**Binary classification:**

```
BCE = −(1/n) Σ [y log ŷ + (1−y) log(1−ŷ)]
```

**Multiclass:**

```
CE = −(1/n) Σ_i Σ_k y_{ik} log p_{ik}
```

**Contrastive / triplet:**

```
InfoNCE = −log( exp(sim(q,k⁺)/τ) / Σ_j exp(sim(q,k_j)/τ) )
```

#### Softmax + cross-entropy gradient

A key result:

```
∂CE/∂z = p − y_onehot
```

This clean gradient is why softmax + CE is the default for classification.

```python
import torch
import torch.nn.functional as F

logits = torch.randn(4, 5)
targets = torch.tensor([0, 2, 1, 4])
loss = F.cross_entropy(logits, targets)   # combines log_softmax + NLL
```

In PyTorch, `CrossEntropyLoss` expects **raw logits**, not probabilities.

---

### 6.3 Backpropagation and autograd

#### Computation graph

Every operation creates a node; the graph records how to compute gradients.

```python
import torch

x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([3.0], requires_grad=True)
b = torch.tensor([1.0], requires_grad=True)

y = w * x + b
loss = (y - 5) ** 2

loss.backward()
print(w.grad, b.grad, x.grad)
```

#### Manual backprop checklist

1. Write the forward pass with intermediate variables.
2. Compute `dL/doutput`.
3. Walk backwards applying the chain rule.
4. Accumulate gradients for shared parameters.
5. Update with the optimizer.

#### Gradient accumulation

If a parameter is used multiple times, gradients add:

```
∂L/∂w = Σ_paths ∂L/∂path · ∂path/∂w
```

Autograd handles this automatically.

#### `zero_grad`

PyTorch accumulates gradients by default. Call `optimizer.zero_grad()` before each backward pass, or gradients from previous steps add up.

---

### 6.4 Training dynamics

#### Initialization

- **Xavier/Glorot:** for tanh/sigmoid; variance scaled by `1/(fan_in + fan_out)`.
- **He/Kaiming:** for ReLU; variance scaled by `2/fan_in`.
- Bad init → vanishing/exploding activations.

```python
import torch.nn as nn

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.zeros_(m.bias)
```

#### Learning rate

The most important hyperparameter.

- Too high: divergence/NaN.
- Too low: slow, stuck.
- Use a learning-rate finder or sweep logarithmically.
- Schedules: warmup + cosine decay, step decay, one-cycle.

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
```

#### Optimizers

| Optimizer | Notes |
|-----------|-------|
| SGD | strong generalisation, needs tuning |
| SGD + momentum | accelerates consistent directions |
| Adam | adaptive, fast convergence |
| AdamW | decoupled weight decay, standard for Transformers |

#### Batch size

- Small batches: noisy, regularising, slower per epoch.
- Large batches: stable, fast, may need LR scaling.
- Linear scaling rule: `lr ∝ batch_size` (with warmup).

#### Epochs and early stopping

Track validation loss; stop when it stops improving for `patience` epochs; restore the best checkpoint.

```python
best = float("inf")
patience, bad = 5, 0
for epoch in range(epochs):
    train_one_epoch()
    val_loss = validate()
    if val_loss < best - 1e-4:
        best, bad = val_loss, 0
        torch.save(model.state_dict(), "best.pt")
    else:
        bad += 1
        if bad >= patience:
            break
```

#### Overfitting and underfitting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Train loss high, val high | underfitting | bigger model, more epochs, better features |
| Train loss low, val high | overfitting | regularization, augmentation, more data |
| Both NaN | LR too high / bad data | lower LR, check inputs |
| Val loss oscillates | LR too high / batch too small | tune |

---

### 6.5 PyTorch fundamentals

#### Tensors

```python
import torch

x = torch.tensor([[1., 2.], [3., 4.]])
print(x.shape, x.dtype, x.device)

x.to("cuda")
x.float()
x.reshape(4)
x.T
x @ x.T
x.sum(dim=0)
```

#### Autograd

```python
w = torch.randn(3, requires_grad=True)
loss = (w ** 2).sum()
loss.backward()
print(w.grad)
```

Use `torch.no_grad()` for evaluation/inference to save memory.

#### `nn.Module`

```python
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)

model = MLP(784, 256, 10)
print(sum(p.numel() for p in model.parameters()))
```

#### Dataset and DataLoader

```python
from torch.utils.data import Dataset, DataLoader

class TabularDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
```

#### Training loop

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

for epoch in range(epochs):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    print(epoch, correct / total)
```

#### Saving and loading

```python
torch.save(model.state_dict(), "model.pt")
model.load_state_dict(torch.load("model.pt", map_location=device))
```

Save the state dict, not the whole model, for portability. Also save the optimizer and scheduler for resuming.

---

### 6.6 Convolutional networks

#### Convolution

A filter (kernel) slides over the input, computing dot products:

```
output[i, j] = Σ_{u,v} input[i+u, j+v] · kernel[u, v]
```

For multiple channels, the kernel has shape `(in_channels, kH, kW)`.

#### Output size

```
out = floor((W − K + 2P) / S) + 1
```

where `W` input size, `K` kernel, `P` padding, `S` stride.

#### Why convolutions

- **Local connectivity:** nearby pixels are related.
- **Weight sharing:** the same filter detects a pattern anywhere.
- **Translation equivariance:** features shift with the input.
- Far fewer parameters than a fully connected layer.

#### Pooling

- **Max pooling:** strongest activation in a window.
- **Average pooling:** mean.
- Reduces spatial size, adds invariance, no parameters.

#### Padding

- `same`: output size equals input (for stride 1).
- `valid`: no padding, output shrinks.

#### Architectures

| Model | Key idea |
|-------|----------|
| LeNet-5 | early CNN for digits |
| AlexNet | ReLU, dropout, GPU training |
| VGG | stacked 3×3 convs |
| ResNet | residual connections enable deep nets |
| Inception | multi-scale parallel convs |
| EfficientNet | compound scaling |
| ViT | transformer on image patches |

#### Residual connections

```
y = F(x) + x
```

If `F` learns zero, the block is identity. This solves vanishing gradients in very deep networks.

```python
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + x)
```

#### A small CNN

```python
class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.flatten(1))
```

---

### 6.7 Sequence models: RNN, LSTM, GRU

#### RNN

```
h_t = tanh(W_h h_{t−1} + W_x x_t + b)
```

Shared weights across time. Backprop through time (BPTT) suffers from vanishing/exploding gradients.

#### LSTM

Gates control information flow:

```
f_t = σ(W_f [h_{t−1}, x_t] + b_f)      forget gate
i_t = σ(W_i [h_{t−1}, x_t] + b_i)      input gate
g_t = tanh(W_g [h_{t−1}, x_t] + b_g)   candidate
c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t        cell state
o_t = σ(W_o [h_{t−1}, x_t] + b_o)      output gate
h_t = o_t ⊙ tanh(c_t)
```

The cell state provides a gradient highway, mitigating vanishing gradients.

#### GRU

Simplified LSTM with two gates (reset, update):

```
z_t = σ(W_z [h_{t−1}, x_t])
r_t = σ(W_r [h_{t−1}, x_t])
h̃_t = tanh(W [r_t ⊙ h_{t−1}, x_t])
h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t
```

Fewer parameters, often similar performance.

```python
rnn = nn.LSTM(input_size=128, hidden_size=256, num_layers=2,
              batch_first=True, bidirectional=True, dropout=0.1)
out, (h_n, c_n) = rnn(x)   # x: (batch, seq, 128)
```

#### When to use RNNs

- Streaming/online sequence data with limited compute.
- Small datasets where Transformers overfit.
- Baseline before Transformers.

Transformers dominate most NLP today, but RNN concepts (hidden state, gating) still appear in interviews and in state-space models.

---

### 6.8 Regularization and normalization

#### Regularization

- **Weight decay (L2):** penalise large weights.
- **Dropout:** randomly zero activations during training.
- **Early stopping:** stop on validation plateau.
- **Data augmentation:** more effective than most tricks.
- **Label smoothing:** soft targets reduce overconfidence.
- **Stochastic depth:** drop entire layers (deep nets).

```python
nn.Dropout(p=0.2)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
```

#### BatchNorm

Normalises each channel across the batch:

```
x̂ = (x − μ_batch) / √(σ²_batch + ε)
y = γx̂ + β
```

- Speeds training, allows higher LR.
- Depends on batch statistics; problematic for small batches or sequences.
- Use `model.eval()` to use running statistics.

#### LayerNorm

Normalises across features per sample:

```
x̂ = (x − μ_features) / √(σ²_features + ε)
```

- Independent of batch size.
- Standard in Transformers.

#### RMSNorm

LayerNorm without mean centering; cheaper; used in LLaMA.

#### Weight initialization + normalization + residuals

These three together make deep networks trainable. If a network won't train, check them first.

---

### 6.9 Debugging deep networks

#### The checklist

1. **Overfit one batch.** If the model cannot reach near-zero loss on 10 examples, there is a bug.
2. **Check shapes** at every step. Most bugs are shape mismatches.
3. **Check inputs:** NaNs, unnormalised data, wrong label encoding.
4. **Check loss:** correct reduction, correct logits vs probabilities.
5. **Check gradients:** `torch.autograd.gradcheck` for custom functions; monitor gradient norms.
6. **Lower the learning rate** if loss explodes.
7. **Simplify:** remove augmentation, dropout, and fancy layers; add them back one at a time.
8. **Verify data pipeline:** visualize a few samples and labels.
9. **Check `train()` vs `eval()`** for dropout/batchnorm.
10. **Reproduce a known baseline** before inventing.

#### Common errors

| Symptom | Likely cause |
|---------|--------------|
| Loss stays at `log(num_classes)` | random predictions; LR too low or bug |
| Loss NaN | LR too high, log(0), division by zero |
| Val much worse than train | overfitting or distribution shift |
| Train accuracy 100%, val random | leakage or misaligned labels |
| GPU OOM | batch size, sequence length, no `no_grad` |
| Slow training | no `num_workers`, data loading bottleneck |

#### Gradient clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Essential for RNNs and unstable Transformers.

---

### 6.10 Full training project: CIFAR-10 CNN

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

train_ds = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
test_ds = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=4)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(256, 10)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

device = "cuda" if torch.cuda.is_available() else "cpu"
model = Net().to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=0.1, epochs=20, steps_per_epoch=len(train_loader)
)

for epoch in range(20):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total += yb.size(0)
    print(f"epoch {epoch}: test acc {correct/total:.3f}")
```

**What to observe:** training accuracy should exceed test accuracy slightly; if test accuracy is near 10%, the model is not learning. Try overfitting a small subset first.

---

### 6.11 Exercises

1. Implement an MLP from scratch in NumPy (forward + backward) and train on MNIST.
2. Derive `∂CE/∂z = p − y` for softmax + cross-entropy.
3. Compare SGD, momentum, Adam, and AdamW on the same task.
4. Plot learning curves for different learning rates; explain the shapes.
5. Implement a residual block and train a 20-layer CNN with and without residuals.
6. Implement an LSTM cell from scratch and compare to `nn.LSTM`.
7. Reproduce CIFAR-10 at >85% test accuracy.
8. Deliberately introduce a shape bug and a label bug; practice debugging.
9. Profile a training loop and identify the data-loading bottleneck.
10. Write a training script with checkpointing, early stopping, and logging.

---

## Part 7 — Transformers and LLMs from Scratch

> **Why this part matters:** `Roadmap.md` explicitly requires building a Transformer from scratch in pure PyTorch, without Hugging Face. This is the single most valuable project for research-engineering interviews. This part takes you from attention math to a working GPT.

---

### 7.1 Tokenization and embeddings

#### From text to ids

```
"the cat sat" → ["the", "cat", "sat"] → [1996, 4937, 3332]
```

- The vocabulary is fixed at training time.
- Each id maps to a learned embedding vector.
- Unknown text is split into subwords, not mapped to `[UNK]` in modern tokenizers.

#### Why subwords

- Word-level vocabularies are huge and fail on rare words.
- Character-level sequences are too long.
- Subwords (BPE/WordPiece/Unigram) balance coverage and length.

#### BPE in five lines

```python
def learn_bpe(corpus, num_merges):
    vocab = {tuple(word) for word in corpus}
    merges = []
    for _ in range(num_merges):
        pairs = {}
        for word in vocab:
            for a, b in zip(word, word[1:]):
                pairs[(a, b)] = pairs.get((a, b), 0) + 1
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        merges.append(best)
        vocab = {tuple("".join(pair) if pair == best else c for pair in zip(word, word[1:])) for word in vocab}
    return merges
```

Real tokenizers (tiktoken, SentencePiece) are optimized versions of this idea.

#### Embedding layer

```python
import torch.nn as nn

vocab_size, d_model = 50_257, 768
tok_emb = nn.Embedding(vocab_size, d_model)
```

Embedding matrices are often **weight-tied** with the output projection (`lm_head`), saving parameters and improving performance.

#### Token budget facts

- English: ~1 token ≈ 0.75 words ≈ 4 characters.
- Code/JSON: more tokens per character.
- Non-English: often 2–4× more tokens.
- Numbers tokenize inconsistently, which hurts arithmetic.

---

### 7.2 Scaled dot-product attention

#### The math

Given `X ∈ R^{n×d}`:

```
Q = X W_Q,  K = X W_K,  V = X W_V
scores = Q Kᵀ / √d_k
A = softmax(scores)
out = A V
```

Shapes:

```
X:      (n, d)
W_Q:    (d, d_k)
Q, K, V:(n, d_k)
scores: (n, n)
A:      (n, n)
out:    (n, d_k)
```

#### Why scale by √d_k

Dot products of independent random vectors with variance 1 have variance `d_k`. Large logits push softmax into saturation, producing near-zero gradients. Dividing by `√d_k` keeps the variance around 1.

#### Causal mask

For autoregressive generation, token `i` may only attend to `j ≤ i`:

```python
mask = torch.triu(torch.ones(n, n), diagonal=1).bool()
scores = scores.masked_fill(mask, float("-inf"))
```

After softmax, masked positions have weight 0.

#### NumPy implementation

```python
import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def attention(X, Wq, Wk, Wv, causal=True):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    if causal:
        n = scores.shape[0]
        scores = np.where(np.triu(np.ones((n, n)), k=1).astype(bool), -1e9, scores)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights

n, d, d_k = 4, 8, 8
X = np.random.randn(n, d)
out, weights = attention(X, np.random.randn(d, d_k), np.random.randn(d, d_k), np.random.randn(d, d_k))
print(out.shape, weights.shape)   # (4, 8) (4, 4)
```

#### Complexity

- Time: `O(n² d)` for the score matrix and `O(n² d)` for the weighted sum.
- Memory: `O(n²)` for the attention matrix (unless FlashAttention).
- This quadratic cost is why long context is expensive.

---

### 7.3 Multi-head attention

#### Why multiple heads

One head learns one attention pattern. Multiple heads learn different relations in parallel subspaces (syntax, coreference, position).

```
head_i = Attention(X W_Q^i, X W_K^i, X W_V^i)
MHA(X) = Concat(head_1, ..., head_h) W_O
```

With `d_model = 768` and `h = 12`, each head has `d_k = 64`.

#### PyTorch implementation

```python
import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, causal=True, return_weights=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=2)

        # (B, T, C) -> (B, heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if causal:
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        out = weights @ v                              # (B, heads, T, d_k)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out(out)
        return (out, weights) if return_weights else out
```

**Shape discipline:** write the shape comment at every line. It prevents most attention bugs.

#### Grouped-query attention (GQA)

Instead of `h` key/value heads, share `g` K/V heads across query heads (`g < h`). Reduces KV-cache memory with minimal quality loss; used in LLaMA 2/3, Mistral.

#### Multi-query attention (MQA)

`g = 1`: all query heads share one K/V head. Maximum memory savings, some quality loss.

---

### 7.4 Positional encoding and RoPE

Attention is permutation-invariant, so order must be injected.

#### Sinusoidal encoding

```
PE(pos, 2i)   = sin(pos / 10000^{2i/d})
PE(pos, 2i+1) = cos(pos / 10000^{2i/d})
```

Added to token embeddings. Deterministic and extrapolates poorly beyond training length.

```python
def sinusoidal(max_len, d_model):
    import torch
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe
```

#### Learned absolute embeddings

`nn.Embedding(block_size, d_model)`, added to token embeddings. Simple; limited to the maximum length seen in training.

#### RoPE (Rotary Position Embedding)

Rotate query and key vectors by an angle proportional to position:

```
q_m = R_m q,   k_n = R_n k
q_mᵀ k_n depends on (m − n)
```

So attention scores depend on **relative** position. Used in LLaMA, Qwen, Mistral, and most modern LLMs.

Properties:

- Relative position awareness.
- No added parameters.
- Can be extended with scaling (NTK, YaRN) for longer contexts.

#### ALiBi

Add a linear penalty to attention scores based on distance:

```
score_ij −= m · (i − j)
```

Simple length extrapolation; used by BLOOM.

---

### 7.5 The Transformer block

#### Pre-LN block (modern)

```
x = x + MHA(LayerNorm(x))
x = x + FFN(LayerNorm(x))
```

Pre-LN is more stable than the original post-LN, especially for deep models.

#### Feed-forward network

```
FFN(x) = W₂ · activation(W₁x + b₁) + b₂
```

Typically `d_ff = 4·d_model`. Variants:

- **GELU** (BERT/GPT-2).
- **SwiGLU** (LLaMA): `W₂(SiLU(W₁x) ⊙ W₃x)`; three matrices, often `d_ff ≈ 8/3·d_model`.

#### RMSNorm

```
RMSNorm(x) = x / √(mean(x²) + ε) · γ
```

No mean centering; cheaper than LayerNorm.

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight
```

#### Dropout

Applied to attention weights, residual branches, and embeddings. Disabled at inference (`model.eval()`).

#### Parameter count per block

```
attention: 4 d²          (Q, K, V, O)
FFN (4×):  8 d²
total:     ~12 d² per layer
```

A 7B model with 32 layers and `d=4096`: `12 × 4096² × 32 ≈ 6.4B` plus embeddings.

---

### 7.6 Encoder, decoder, and masks

| Architecture | Attention | Pretraining | Examples |
|--------------|-----------|-------------|----------|
| Encoder-only | bidirectional | masked LM | BERT, RoBERTa |
| Decoder-only | causal | next token | GPT, LLaMA, Claude |
| Encoder–decoder | bidirectional encoder + causal decoder with cross-attention | seq2seq | T5, BART, Whisper |

#### Encoder self-attention

Every token attends to every token. Good for understanding, classification, embeddings.

#### Decoder self-attention

Causal mask: token `i` attends only to `≤ i`. Good for generation.

#### Cross-attention

Decoder queries attend to encoder keys/values:

```
Attention(Q_decoder, K_encoder, V_encoder)
```

This is how translation/summarisation conditions on the source.

#### Padding masks

Besides causality, mask padding tokens so they do not affect attention:

```python
scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))
```

---

### 7.7 Build a GPT in PyTorch

A complete, minimal decoder-only Transformer. This is the project `Roadmap.md` asks for.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class GPTConfig:
    def __init__(
        self,
        vocab_size=65,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.1,
    ):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(config.block_size, config.block_size), diagonal=1)
                 .view(1, 1, config.block_size, config.block_size)
                 .bool(),
        )

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight      # weight tying

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size
        pos = torch.arange(T, device=idx.device)

        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
```

#### What to explain in an interview

1. **Embeddings:** token + position.
2. **Block:** pre-LN → attention → residual → pre-LN → MLP → residual.
3. **Attention:** Q/K/V projections, scaled dot product, causal mask, softmax, weighted sum, output projection.
4. **Output:** final LayerNorm → linear to vocab.
5. **Loss:** cross-entropy over next token.
6. **Generation:** crop context, forward, sample from last logits.

---

### 7.8 Training a small language model

#### Character-level tokenizer

```python
text = open("input.txt", "r", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
data = torch.tensor(encode(text), dtype=torch.long)
```

For real work, use BPE (tiktoken/SentencePiece); character-level is only for learning.

#### Batch sampler

```python
def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
```

#### Train/val split

```python
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
```

#### Training loop

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
config = GPTConfig(vocab_size=len(chars), block_size=128, n_layer=4, n_head=4, n_embd=256)
model = GPT(config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)

for step in range(5000):
    xb, yb = get_batch(train_data, config.block_size, 32, device)
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 500 == 0:
        model.eval()
        with torch.no_grad():
            xv, yv = get_batch(val_data, config.block_size, 32, device)
            _, val_loss = model(xv, yv)
        model.train()
        print(step, loss.item(), val_loss.item())
```

#### Sampling

```python
model.eval()
start = torch.tensor([[stoi["\n"]]], device=device)
out = model.generate(start, max_new_tokens=500, temperature=0.8, top_k=50)
print(decode(out[0].tolist()))
```

#### What success looks like

With a small model and enough steps, the output should look like English-ish text with correct character statistics, then words, then syntax. It will not be coherent — that requires much more data and compute.

#### Scaling laws (intuition)

- Loss falls as a power law with parameters, data, and compute.
- Chinchilla: for a fixed compute budget, balance parameters and tokens (~20 tokens per parameter).
- Modern models often train on far more tokens than Chinchilla-optimal because inference cost matters.

---

### 7.9 Fine-tuning and LoRA

#### Full fine-tuning

Update all weights on a task-specific dataset. Expensive in memory and storage.

#### LoRA

Freeze the base weights and learn a low-rank update:

```
W' = W + (α/r) · B A
```

- `A`: `(r, d_in)`, `B`: `(d_out, r)`, `r << d`.
- Only `A` and `B` are trained.
- Merge at inference: `W' = W + BA`.

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)
```

With PEFT:

```python
from peft import LoraConfig, get_peft_model

config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, config)
model.print_trainable_parameters()
```

#### QLoRA

Quantise the base model to 4-bit and train LoRA adapters on top. Enables fine-tuning large models on a single GPU.

#### Instruction tuning

Format data as `(instruction, input, output)` and train with the prompt tokens masked out of the loss. Teaches format and instruction following.

#### When to fine-tune

- You need a specific style/format/behaviour.
- You have hundreds to thousands of high-quality examples.
- Prompting and RAG are insufficient.
- You want a smaller/cheaper model for a narrow task.

Do **not** fine-tune to add facts; use RAG.

---

### 7.10 Inference optimization

#### KV cache

During generation, past keys/values are fixed. Cache them to avoid recomputation:

```
without cache: O(n²) per generated token
with cache:    O(n) per generated token
```

Memory:

```
2 × layers × heads × head_dim × seq_len × batch × bytes_per_value
```

For long contexts, the KV cache dominates memory. GQA/MQA reduce it.

#### PagedAttention (vLLM)

Stores the KV cache in fixed-size blocks with a page table, eliminating fragmentation and enabling continuous batching. This is why vLLM achieves high throughput.

#### FlashAttention

An IO-aware exact attention algorithm:

- Tiles the computation to keep data in SRAM.
- Avoids materialising the full `n × n` attention matrix in HBM.
- Faster and more memory-efficient, especially for long sequences.

#### Quantization

| Precision | Bytes | Notes |
|-----------|-------|-------|
| FP32 | 4 | baseline |
| FP16/BF16 | 2 | standard training/inference |
| FP8 | 1 | Hopper+, minimal quality loss |
| INT8 | 1 | common serving |
| INT4 | 0.5 | aggressive; needs calibration |

Quantisation reduces memory and speeds memory-bound decoding, with some quality loss.

#### Speculative decoding

A small draft model proposes `k` tokens; the large model verifies them in one forward pass. Accepted tokens are kept. Speedup depends on the acceptance rate.

#### Continuous batching

Instead of waiting for a whole batch to finish, the server adds new requests as slots free up. Improves GPU utilization and tail latency.

#### Serving stack

- **vLLM:** PagedAttention, continuous batching, OpenAI-compatible API.
- **TGI:** Hugging Face serving.
- **TensorRT-LLM:** NVIDIA-optimized.
- **llama.cpp/Ollama:** local/CPU.
- **Managed:** Bedrock, Vertex AI, Azure OpenAI.

#### Latency metrics

- **TTFT:** time to first token (prefill-bound).
- **TPOT:** time per output token (decode-bound).
- **Throughput:** tokens/sec across requests.

---

### 7.11 Evaluation and safety

#### Language model metrics

- **Perplexity:** `exp(cross-entropy)` on held-out text.
- **Task accuracy:** classification, QA, reasoning benchmarks.
- **Generation quality:** human preference, LLM-as-judge, rubric scores.
- **Factuality:** groundedness, citation accuracy.
- **Safety:** toxicity, jailbreak resistance, refusal calibration.

#### Benchmarks (know the names)

MMLU (knowledge), GSM8K (math), HumanEval (code), HellaSwag (commonsense), TruthfulQA (truthfulness), MT-Bench (chat quality), HELM (holistic).

**Caveat:** benchmark contamination and overfitting are real; always evaluate on your own domain.

#### Safety

- Red-team before deployment.
- Guardrails on input/output.
- Refusal behaviour for harmful requests.
- PII redaction.
- Rate limits and abuse monitoring.
- Human oversight for high-stakes uses.

---

### 7.12 Exercises

1. Implement scaled dot-product attention in NumPy and PyTorch; verify they match.
2. Add causal and padding masks; test with variable-length sequences.
3. Implement multi-head attention and check output shapes.
4. Derive the parameter count of your GPT; compare with `sum(p.numel())`.
5. Train the GPT on Tiny Shakespeare; sample at temperatures 0.5, 0.8, 1.2.
6. Add weight tying and measure the parameter reduction.
7. Replace LayerNorm with RMSNorm and SwiGLU; compare training stability.
8. Implement a KV cache and measure the speedup.
9. Implement LoRA for one linear layer and verify only adapters train.
10. Quantise a model to int8 and measure quality vs speed.

---

## Part 8 — MLOps, Cloud, and Azure

> **Why this part matters:** `module0001-0001.md` lists "Azure ML Development: basic concepts, ML Studio, deploying and managing models." `Roadmap.md` requires Docker and Kubernetes for GPU clusters. A model that is not deployed and monitored is a notebook, not a product.

---

### 8.1 The ML lifecycle

```
Problem → Data → Experiment → Train → Evaluate → Register → Deploy → Monitor → Retrain
             ↑                                                        │
             └──────────────── feedback / drift ──────────────────────┘
```

#### What MLOps adds to DevOps

- **Data versioning** and lineage.
- **Experiment tracking** (params, metrics, artifacts).
- **Model registry** and approval.
- **Feature stores** for consistency between training and serving.
- **Continuous evaluation** (quality, not just uptime).
- **Drift monitoring** and retraining triggers.

#### Maturity levels

| Level | Characteristics |
|-------|-----------------|
| 0 | manual notebooks, no reproducibility |
| 1 | automated training pipeline, tracked experiments |
| 2 | CI/CD for ML, automated deployment, monitoring |
| 3 | automated retraining, feature store, governance |

Most teams are between 0 and 1. Interviewers value awareness of the gap.

---

### 8.2 Experiment tracking

#### What to log

- Git commit, config, seed.
- Dataset version/hash.
- Hyperparameters.
- Metrics per epoch and final.
- Artifacts: checkpoints, plots, predictions.
- Environment (requirements, CUDA, hardware).

#### Weights & Biases

```python
import wandb

wandb.init(project="my-model", config={
    "lr": 3e-4, "batch_size": 64, "epochs": 20, "model": "resnet18",
})

for epoch in range(epochs):
    train_loss = train_one_epoch()
    val_loss, val_acc = validate()
    wandb.log({"train_loss": train_loss, "val_loss": val_loss,
               "val_acc": val_acc, "epoch": epoch})

wandb.finish()
```

#### TensorBoard

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/exp1")
writer.add_scalar("loss/train", loss, step)
writer.add_scalar("loss/val", val_loss, step)
writer.add_graph(model, sample_input)
writer.close()
```

#### Rules

- Log **everything** that affects a result; undocumented runs are worthless.
- Use consistent metric names across runs.
- Log the git SHA and config file.
- Keep artifacts out of git; use object storage/registry.

---

### 8.3 Data and model versioning

#### Why

If you cannot reproduce the exact data + code + config, you cannot debug a regression or audit a decision.

#### Data versioning

- **DVC:** content-addressed data files tracked alongside git.
- **lakeFS:** git-like branching for data lakes.
- **Delta Lake/Iceberg:** table formats with time travel.
- **Object-store versioning:** S3 versioning + manifests.

```bash
dvc init
dvc add data/train.csv
git add data/train.csv.dvc .gitignore
dvc push
```

#### Model registry

Stores model artifacts with metadata:

- version, stage (staging/production), owner,
- metrics and eval report,
- training data hash and code commit,
- approval status.

Cloud options: MLflow Model Registry, SageMaker Model Registry, Azure ML Model Registry.

#### Reproducibility checklist

- [ ] Pinned dependencies (`requirements.txt`/lockfile).
- [ ] Fixed seeds (and awareness of non-determinism on GPU).
- [ ] Data hash/version recorded.
- [ ] Config in version control.
- [ ] Container image digest recorded.
- [ ] Hardware/driver versions recorded.

---

### 8.4 Serving patterns

#### Batch inference

Run periodically over a large dataset; write predictions to a table.

- Use when freshness is not critical (daily churn scores).
- Cheap, high throughput; no latency SLA.

#### Online inference

Expose an API; predict per request.

- Use for interactive products (search, chat, fraud).
- Needs latency SLOs, autoscaling, and monitoring.

#### Streaming inference

Consume from a queue/stream and emit predictions.

- Use for events (clicks, transactions, sensor data).
- Needs exactly-once/at-least-once semantics.

#### Edge inference

Run on-device (mobile, browser, camera).

- Privacy, latency, offline capability.
- Quantisation and small models required.

#### Serving stack options

| Tool | Use |
|------|-----|
| FastAPI | custom Python APIs |
| BentoML | packaging and serving |
| TorchServe | PyTorch models |
| Triton Inference Server | multi-framework, GPU batching |
| KServe | Kubernetes-native serving |
| vLLM | LLM serving |
| SageMaker/Azure ML endpoints | managed |

#### API design for ML

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

class PredictRequest(BaseModel):
    features: list[float] = Field(min_length=4, max_length=4)

class PredictResponse(BaseModel):
    prediction: int
    probability: float

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    proba = model.predict_proba([req.features])[0]
    return PredictResponse(prediction=int(proba.argmax()), probability=float(proba.max()))

@app.get("/healthz")
def health():
    return {"status": "ok"}
```

**Production essentials:** input validation, timeouts, model version in response, request IDs, structured logs, metrics, and a health endpoint.

#### Model packaging

- Save preprocessing + model together (a pipeline), not just weights.
- Record the feature schema and expected dtypes.
- Version the artifact; never overwrite `latest`.

---

### 8.5 Monitoring and drift

#### What to monitor

| Layer | Metrics |
|-------|---------|
| System | CPU/GPU, memory, latency, throughput, errors |
| Data | schema violations, missing values, ranges, drift |
| Model | prediction distribution, confidence, accuracy (when labels arrive) |
| Business | conversion, revenue, churn, cost per prediction |

#### Data drift

The input distribution `P(X)` changes. Detect with:

- Population Stability Index (PSI).
- Kolmogorov–Smirnov test.
- Jensen–Shannon divergence.
- Simple summary statistics and histograms.

#### Concept drift

The relationship `P(y|X)` changes (e.g., fraud patterns, user preferences). Detect via delayed label performance.

#### Label drift

The target distribution changes.

#### Drift response

1. Alert and investigate.
2. Shadow-evaluate a retrained model.
3. Canary deploy.
4. Roll back if metrics degrade.

#### Tools

- **Evidently:** drift reports and dashboards.
- **WhyLabs/Arize/Fiddler:** model monitoring.
- **Prometheus + Grafana:** system metrics.
- **CloudWatch/Azure Monitor:** managed metrics.

```python
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=train_df, current_data=prod_df)
report.save_html("drift.html")
```

#### Logging for observability

- Log inputs (privacy-reviewed), predictions, model version, latency.
- Hash or redact PII.
- Sample high-volume requests.
- Retain enough history to debug and retrain.

---

### 8.6 Azure Machine Learning

Azure ML is a managed platform for the full lifecycle: data, compute, training, tracking, deployment, and governance.

#### Core concepts

| Concept | Purpose |
|---------|---------|
| **Workspace** | top-level resource grouping |
| **Compute instance** | dev VM with notebooks |
| **Compute cluster** | autoscaling training cluster (CPU/GPU) |
| **Datastore** | connection to Blob/ADLS/SQL |
| **Data asset** | versioned dataset reference |
| **Environment** | Docker image + dependencies |
| **Job** | a training/experiment run |
| **Component** | reusable step in a pipeline |
| **Pipeline** | DAG of components |
| **Model** | registered artifact |
| **Endpoint** | managed online or batch deployment |

#### Getting started (SDK v2)

```python
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id="...",
    resource_group_name="rg-ml",
    workspace_name="ws-ml",
)
```

#### Register data

```python
from azure.ai.ml.entities import Data
from azure.ai.ml.constants import AssetTypes

data = Data(
    path="azureml://datastores/workspaceblobstore/paths/data/train.csv",
    type=AssetTypes.URI_FILE,
    name="train-data",
    version="1",
)
ml_client.data.create_or_update(data)
```

#### Submit a job

```python
from azure.ai.ml import command

job = command(
    code="./src",
    command="python train.py --data ${{inputs.data}} --lr 0.001",
    inputs={"data": "azureml:train-data:1"},
    environment="azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu@latest",
    compute="cpu-cluster",
    experiment_name="churn-experiment",
)
returned_job = ml_client.jobs.create_or_update(job)
```

#### AutoML

```python
from azure.ai.ml import automl

classification_job = automl.classification(
    compute="cpu-cluster",
    training_data=my_data,
    target_column_name="churn",
    primary_metric="accuracy",
    n_cross_validations=5,
    enable_model_explainability=True,
)
```

AutoML tries preprocessing + model combinations; useful for baselines, but understand the resulting pipeline before production.

#### Designer

A drag-and-drop canvas for building pipelines from prebuilt components. Good for prototyping and for teams without deep coding skills; less flexible than code.

#### Deploy a model

```python
from azure.ai.ml.entities import ManagedOnlineEndpoint, ManagedOnlineDeployment

endpoint = ManagedOnlineEndpoint(name="churn-endpoint", auth_mode="key")
ml_client.online_endpoints.begin_create_or_update(endpoint).result()

deployment = ManagedOnlineDeployment(
    name="blue",
    endpoint_name="churn-endpoint",
    model="azureml:churn-model:1",
    instance_type="Standard_DS3_v2",
    instance_count=1,
)
ml_client.online_deployments.begin_create_or_update(deployment).result()
```

#### Azure ML exam points

- Workspace is the top-level container.
- Compute clusters autoscale and scale to zero.
- Environments ensure reproducibility.
- Registered models are versioned artifacts.
- Managed online endpoints support traffic splitting (blue/green, canary).
- Batch endpoints run scoring over large datasets.

#### Azure vs AWS vs GCP

| Capability | Azure | AWS | GCP |
|------------|-------|-----|-----|
| Managed ML platform | Azure ML | SageMaker | Vertex AI |
| AutoML | Azure AutoML | SageMaker Autopilot | Vertex AutoML |
| Model registry | Azure ML registry | SageMaker registry | Vertex registry |
| Online endpoints | Managed online endpoints | SageMaker endpoints | Vertex endpoints |
| Pipeline | Components + jobs | SageMaker Pipelines | Vertex Pipelines |
| Experiment tracking | MLflow integration | SageMaker Experiments | Vertex Experiments |

---

### 8.7 Docker

#### Why containers

- Reproducible environment (Python, CUDA, system libs).
- Same artifact runs on laptop, CI, and production.
- Isolation and resource limits.

#### A production Dockerfile

```dockerfile
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD curl -f http://localhost:8000/healthz || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### Multi-stage build (smaller image)

```dockerfile
FROM python:3.11 AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt

FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels /wheels/* && rm -rf /wheels
COPY app ./app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### Docker Compose (local stack)

```yaml
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      - MODEL_PATH=/models/model.pt
    volumes: ["./models:/models:ro"]
  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]
```

#### Best practices

- Pin base image digests.
- Don't run as root.
- Keep images small (`.dockerignore`, slim bases).
- One process per container.
- Scan images for vulnerabilities (Trivy).
- Never bake secrets into images.

---

### 8.8 Kubernetes and GPUs

#### Why Kubernetes

- Declarative deployment and scaling.
- Self-healing and rolling updates.
- Resource scheduling across a cluster.
- GPU sharing and node pools.

#### Core objects

| Object | Purpose |
|--------|---------|
| Pod | smallest deployable unit |
| Deployment | replicated stateless pods |
| Service | stable network endpoint |
| Ingress | HTTP routing + TLS |
| ConfigMap/Secret | configuration |
| HPA | horizontal autoscaling |
| Job/CronJob | batch/scheduled work |
| StatefulSet | stateful workloads |
| PVC | persistent storage |

#### Deployment example

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: churn-api
spec:
  replicas: 3
  selector:
    matchLabels: {app: churn-api}
  template:
    metadata:
      labels: {app: churn-api}
    spec:
      containers:
        - name: api
          image: registry/churn-api:1.2.3
          ports: [{containerPort: 8000}]
          resources:
            requests: {cpu: "500m", memory: "1Gi"}
            limits: {cpu: "2", memory: "2Gi"}
          readinessProbe:
            httpGet: {path: /healthz, port: 8000}
            periodSeconds: 5
          livenessProbe:
            httpGet: {path: /healthz, port: 8000}
            initialDelaySeconds: 15
```

#### GPU scheduling

```yaml
resources:
  limits:
    nvidia.com/gpu: 1
```

Requirements:

- NVIDIA device plugin installed.
- GPU node pool with taints/tolerations.
- Correct CUDA driver/image compatibility.
- MIG for partitioning A100/H100 GPUs.

#### Autoscaling

- HPA on CPU is poor for I/O-bound APIs; use custom metrics (RPS, queue depth, latency).
- Cluster Autoscaler/Karpenter adds nodes.
- Scale-to-zero for batch/inference endpoints when supported.

#### GPU cluster best practices

- Separate pools for training and inference.
- Use spot instances for fault-tolerant training with checkpointing.
- Pin CUDA/driver versions.
- Monitor GPU utilization, memory, temperature, ECC errors.
- Use node affinity to place large models on the right GPU type.

---

### 8.9 CI/CD for ML

#### Pipeline

```
lint → unit tests → data validation → train (small) → eval gate
→ build image → scan → push → deploy staging → integration tests
→ canary → promote / rollback
```

#### Data validation

```python
import pandera as pa
from pandera import Column, DataFrameSchema, Check

schema = DataFrameSchema({
    "age": Column(int, Check.in_range(0, 120)),
    "salary": Column(float, Check.ge(0)),
    "city": Column(str),
})

schema.validate(df)
```

Fail the pipeline if the schema or distribution shifts beyond thresholds.

#### Model eval gate

```python
def gate(new_metrics, baseline, tolerance=0.01):
    assert new_metrics["f1"] >= baseline["f1"] - tolerance, "F1 regression"
    assert new_metrics["latency_p95"] <= baseline["latency_p95"] * 1.1
```

#### Deployment strategies

- **Rolling:** replace pods gradually.
- **Blue/green:** two environments, switch traffic.
- **Canary:** small % of traffic, monitor, promote or rollback.
- **Shadow:** duplicate traffic to the new model without serving it.

#### Rollback

- Immutable image tags (git SHA).
- Keep the previous model version registered.
- Backward-compatible data/schema changes.
- One-command rollback, tested regularly.

---

### 8.10 Cost management

#### Where ML money goes

- GPU training (often the largest).
- Inference (steady-state, can exceed training).
- Storage (datasets, checkpoints, logs).
- Data transfer.
- Managed platform overhead.

#### Levers

1. **Right-size instances:** don't use an H100 for a logistic regression.
2. **Spot/preemptible instances** with checkpointing.
3. **Autoscaling and scale-to-zero.**
4. **Mixed precision and quantization.**
5. **Batch inference** instead of real-time where possible.
6. **Caching** embeddings/features.
7. **Data lifecycle policies** (delete old checkpoints).
8. **Budget alerts** and per-team tagging.

#### Training cost estimate

```
hours = epochs × steps_per_epoch × step_time / 3600
cost  = hours × GPUs × price_per_gpu_hour
```

Example: 8×H100 at $3/GPU-hour for 24 hours = 8 × 24 × 3 = **$576**.

#### Inference cost estimate

```
cost_per_1k = (tokens_per_request / 1e6) × price_per_million × 1000
```

Always measure, then optimise the biggest line item.

---

### 8.11 Exercises

1. Containerise a scikit-learn model with FastAPI and Docker.
2. Deploy it to Kubernetes with 3 replicas, probes, and an HPA.
3. Set up W&B or TensorBoard tracking for a training script.
4. Version a dataset with DVC and reproduce a training run from the hash.
5. Create an Azure ML workspace, register data, and submit a training job.
6. Deploy a model to a managed online endpoint and test it with `curl`.
7. Build a drift report with Evidently and interpret the results.
8. Write a CI pipeline with tests, an eval gate, and a canary deploy.
9. Estimate the monthly cost of a training and inference workload.
10. Write a runbook for a model performance regression.

---

## Part 9 — Distributed Training and Efficiency

> **Why this part matters:** `Roadmap.md` Phase 2 is "learn to handle models that don't fit on one GPU": DDP, pipeline parallelism, FlashAttention, FP8/INT8, and Kubernetes GPU clusters. These are the skills that separate a model user from a research engineer.

---

### 9.1 Why distribute

Three limits force distribution:

1. **Memory:** model weights + gradients + optimizer states + activations exceed one GPU.
2. **Compute:** training would take years on one GPU.
3. **Throughput:** serving requires many concurrent requests.

#### Memory breakdown for training

For `N` parameters:

```
weights:         2N bytes   (bf16)
gradients:       2N bytes
optimizer state: 8–12N bytes (Adam: fp32 m, v, master weights)
activations:     depends on batch, sequence, layers
```

Rule of thumb: **~16–20 bytes per parameter** for Adam mixed-precision training. A 7B model needs ~120 GB before activations, so it does not fit on an 80 GB GPU.

#### Parallelism strategies

| Strategy | Splits | Best for |
|----------|--------|----------|
| Data parallel (DP/DDP) | batch | model fits on one GPU |
| Tensor parallel (TP) | layers' weight matrices | very large layers |
| Pipeline parallel (PP) | layers across stages | deep models |
| Sequence/context parallel | sequence dimension | long context |
| ZeRO/FSDP | params, grads, optimizer states | memory-constrained training |
| Expert parallel (MoE) | experts | sparse models |

Most large training runs combine **DP + TP + PP** (often called 3D parallelism).

---

### 9.2 Data parallelism and DDP

#### How it works

1. Replicate the model on every GPU.
2. Give each GPU a different mini-batch.
3. Compute gradients locally.
4. **All-reduce** gradients so every GPU has the average.
5. Apply the same update to every replica.

```
GPU0: batch0 → grad0 ┐
GPU1: batch1 → grad1 ├─ all-reduce → avg grad → update all replicas
GPU2: batch2 → grad2 ┘
```

#### Effective batch size

```
effective_batch = per_gpu_batch × world_size × grad_accum_steps
```

If you change world size, scale the learning rate (linear scaling rule) and warm up.

#### PyTorch DDP

```python
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

def setup():
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def train():
    setup()
    model = MyModel().cuda()
    model = DDP(model, device_ids=[torch.cuda.current_device()])

    dataset = MyDataset()
    sampler = DistributedSampler(dataset)
    loader = DataLoader(dataset, batch_size=32, sampler=sampler, num_workers=4)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    for epoch in range(epochs):
        sampler.set_epoch(epoch)          # important for shuffling
        for xb, yb in loader:
            xb, yb = xb.cuda(), yb.cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()               # DDP all-reduces gradients
            optimizer.step()

    dist.destroy_process_group()
```

Launch:

```bash
torchrun --nproc_per_node=8 train.py
```

#### DDP internals

- Gradients are bucketed and all-reduced in parallel with backward computation.
- `find_unused_parameters=True` slows training; use only when necessary.
- Each process must see the same model initialization; seed before wrapping.
- Only rank 0 should write checkpoints/logs.

#### All-reduce cost

Ring all-reduce communicates ~`2 × (N−1)/N × model_size` per step. For large models, communication becomes the bottleneck; overlap with computation and use fast interconnects (NVLink, InfiniBand).

---

### 9.3 Tensor parallelism

Split individual weight matrices across GPUs.

#### Column parallel

Split the output dimension:

```
W = [W₁ | W₂]      # each GPU holds half the output columns
Y = X W            # each GPU computes half of Y
```

No communication needed until the next layer.

#### Row parallel

Split the input dimension:

```
W = [W₁; W₂]       # each GPU holds half the rows
Y = X₁W₁ + X₂W₂    # partial sums → all-reduce
```

#### MLP example

```
Y = GeLU(X W₁) W₂
```

- `W₁` column-parallel (no comm).
- `W₂` row-parallel (all-reduce at the end).

#### Attention

- Q, K, V projections are column-parallel across heads.
- Output projection is row-parallel.
- Each GPU handles a subset of heads.

#### Trade-offs

- **Pros:** fits huge layers; reduces per-GPU memory.
- **Cons:** frequent all-reduces; needs high-bandwidth interconnect (NVLink); best within a node.

Megatron-LM popularized this approach.

---

### 9.4 Pipeline parallelism

Split layers into stages across GPUs; pass activations between stages.

```
GPU0: layers 0–7   → GPU1: layers 8–15 → GPU2: layers 16–23 → GPU3: layers 24–31
```

#### Micro-batching

Split a batch into micro-batches to keep all stages busy:

```
GPipe schedule:
  F0 F1 F2 F3
     F0 F1 F2 F3
        ...
  B3 B2 B1 B0
```

#### Bubble

Pipeline bubbles waste compute. For `p` stages and `m` micro-batches:

```
bubble_fraction ≈ (p − 1) / (m + p − 1)
```

More micro-batches → smaller bubble but more memory.

#### 1F1B schedule

Interleave one forward and one backward to reduce memory and bubble:

```
warmup forwards → steady 1F1B → cooldown backwards
```

#### Trade-offs

- **Pros:** fits very deep models; less communication than TP.
- **Cons:** bubble overhead; complex scheduling; activation memory.
- Best across nodes where bandwidth is lower.

---

### 9.5 Sequence and context parallelism

For very long sequences, split the sequence dimension.

- **Sequence parallel:** shard activations/normalization across GPUs; requires communication for attention.
- **Context parallel (ring attention):** each GPU holds a chunk of the sequence and computes attention with communication of K/V blocks.
- **Ulysses:** all-to-all based sequence parallelism.

Used for long-context training (100k+ tokens) and inference.

---

### 9.6 ZeRO and FSDP

#### ZeRO stages (DeepSpeed)

| Stage | Shards | Memory saving |
|-------|--------|---------------|
| 1 | optimizer states | ~4× |
| 2 | + gradients | ~8× |
| 3 | + parameters | ~N× (model-size dependent) |

- Stage 3 partitions parameters; before each layer's forward, it all-gathers the needed weights.
- Communication increases with the stage.

#### FSDP (PyTorch)

Fully Sharded Data Parallel:

- Shards parameters, gradients, and optimizer states across ranks.
- All-gathers parameters per layer before forward.
- Reduce-scatters gradients after backward.
- Supports mixed precision and CPU offload.

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy

model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,
    mixed_precision=mp_policy,
    device_id=torch.cuda.current_device(),
)
```

#### ZeRO vs FSDP

- ZeRO is DeepSpeed's implementation; FSDP is native PyTorch.
- Both shard optimizer/grad/params; FSDP is increasingly the default in PyTorch stacks.
- Choose based on ecosystem, maturity, and team familiarity.

#### CPU/NVMe offload

Move optimizer states or parameters to CPU/NVMe to fit larger models at the cost of speed. Useful for fine-tuning on limited GPUs.

---

### 9.7 Communication and NCCL

#### Collectives

| Operation | Purpose |
|-----------|---------|
| Broadcast | send one value to all |
| All-reduce | combine and distribute (sum/mean) |
| All-gather | gather shards to all ranks |
| Reduce-scatter | reduce then shard |
| All-to-all | exchange data (MoE, sequence parallel) |

#### NCCL

NVIDIA's collective communication library, used by PyTorch DDP/FSDP.

- Detects topology (NVLink, PCIe, InfiniBand).
- Uses ring/tree algorithms.
- Set `NCCL_DEBUG=INFO` to diagnose.

#### Interconnect hierarchy

```
GPU ↔ GPU: NVLink (900 GB/s on H100)
Node ↔ node: InfiniBand (400 Gb/s) or Ethernet
```

**Rule:** tensor parallel within a node (NVLink); pipeline/data parallel across nodes.

#### Overlap

- Overlap communication with computation (DDP bucketing, FSDP prefetch).
- Use gradient accumulation to amortize communication.
- Avoid frequent small all-reduces.

---

### 9.8 Mixed precision

#### FP16 vs BF16

| Format | Exponent | Mantissa | Notes |
|--------|----------|----------|-------|
| FP32 | 8 | 23 | baseline |
| FP16 | 5 | 10 | range-limited; needs loss scaling |
| BF16 | 8 | 7 | same range as FP32; preferred |
| FP8 | 5/8 | 2/3 | Hopper+; needs scaling |

#### How it works

- Keep a master copy of weights in FP32.
- Compute forward/backward in FP16/BF16.
- Update FP32 master weights.

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for xb, yb in loader:
    optimizer.zero_grad(set_to_none=True)
    with autocast(dtype=torch.bfloat16):
        loss = criterion(model(xb), yb)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

With BF16, `GradScaler` is usually unnecessary.

#### Benefits

- ~2× faster on tensor cores.
- ~2× less activation memory.
- Minimal quality loss with BF16.

---

### 9.9 Gradient accumulation and activation checkpointing

#### Gradient accumulation

Simulate a larger batch with limited memory:

```python
for i, (xb, yb) in enumerate(loader):
    with autocast(dtype=torch.bfloat16):
        loss = criterion(model(xb), yb) / accum_steps
    loss.backward()
    if (i + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

Effective batch = `per_gpu_batch × world_size × accum_steps`.

#### Activation checkpointing

Trade compute for memory: recompute activations during backward instead of storing them.

```python
from torch.utils.checkpoint import checkpoint

def forward(self, x):
    x = checkpoint(self.block1, x, use_reentrant=False)
    x = checkpoint(self.block2, x, use_reentrant=False)
    return x
```

Memory drops substantially; training is ~20–30% slower.

---

### 9.10 FlashAttention

#### The problem

Standard attention materialises the `n × n` score matrix in GPU HBM:

```
memory = O(n²) per head
```

For `n = 8k`, that is 64M floats per head — huge, and memory bandwidth dominates.

#### The idea

FlashAttention computes exact attention **without materialising the full matrix**:

1. Tile Q, K, V into blocks that fit in SRAM.
2. Compute partial attention for each tile.
3. Use **online softmax** to combine partial results incrementally.
4. Never write the full `n × n` matrix to HBM.

```
for each Q tile:
    for each K/V tile:
        compute partial scores
        update running max/sum (online softmax)
        accumulate output
```

#### Properties

- **Exact**, not an approximation.
- Faster and much more memory-efficient.
- Enables long-context training.
- Now standard in most frameworks (`F.scaled_dot_product_attention`).

```python
import torch.nn.functional as F

out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

PyTorch dispatches to a fused/Flash implementation when possible.

#### FlashAttention versions

- v1: forward + backward.
- v2: better parallelism and work partitioning.
- v3: Hopper-specific (FP8, TMA).

---

### 9.11 Quantization: FP8, INT8, INT4

#### Why

- Weights dominate memory; decoding is memory-bandwidth-bound.
- Lower precision → smaller model, faster memory-bound inference.

#### PTQ vs QAT

- **Post-training quantization (PTQ):** quantise a trained model; simple, some accuracy loss.
- **Quantization-aware training (QAT):** simulate quantization during training; better accuracy, more work.

#### Methods

| Method | Precision | Notes |
|--------|-----------|-------|
| Dynamic INT8 | 8-bit | activations quantised at runtime |
| Static INT8 | 8-bit | calibration dataset needed |
| GPTQ | 3–4 bit | layer-wise Hessian-based |
| AWQ | 4-bit | activation-aware scaling |
| SmoothQuant | 8-bit | smooths activation outliers |
| QLoRA | 4-bit base + LoRA | fine-tuning |

#### Per-tensor vs per-channel

- Per-tensor: one scale for the whole tensor; simple, less accurate.
- Per-channel/per-group: separate scales; better accuracy, more metadata.

#### FP8

- `E4M3` (more mantissa) and `E5M2` (more range).
- Supported on H100/H200 and newer.
- Requires scaling for outliers.

#### Quality evaluation

Always measure task metrics after quantization, not just perplexity. Some layers (embeddings, first/last) are sensitive; keep them higher precision.

---

### 9.12 GPU clusters on Kubernetes

#### Node pools

- Separate CPU, training GPU, and inference GPU pools.
- Use taints/tolerations and node affinity.
- Label GPU type (`nvidia.com/gpu.product=A100`).

#### Device plugin

```bash
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/main/nvidia-device-plugin.yml
```

#### GPU pod

```yaml
resources:
  limits:
    nvidia.com/gpu: 4
```

#### Scheduling considerations

- Gang scheduling: all workers must start together (Volcano, Kueue).
- Topology-aware scheduling for NVLink/InfiniBand.
- Pod disruption budgets for long training jobs.
- Checkpointing to survive preemption on spot instances.

#### Job example

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: train-gpt
spec:
  completions: 1
  parallelism: 1
  template:
    spec:
      containers:
        - name: trainer
          image: registry/train:1.0
          command: ["torchrun", "--nproc_per_node=8", "train.py"]
          resources:
            limits: {nvidia.com/gpu: 8, memory: "512Gi", cpu: "64"}
      restartPolicy: Never
```

#### Observability

- DCGM exporter for GPU metrics (utilization, memory, temperature, ECC).
- Prometheus + Grafana dashboards.
- Logs to Loki/CloudWatch.
- Alert on GPU idle, memory pressure, and job failures.

---

### 9.13 Throughput math

#### Training FLOPs

Approximate:

```
training FLOPs ≈ 6 × N × D
```

where `N` = parameters, `D` = tokens. The factor 6 accounts for forward (2) and backward (4).

#### Inference FLOPs

```
per token ≈ 2 × N
```

#### Model FLOPs Utilization (MFU)

```
MFU = achieved FLOPs/s / peak FLOPs/s
```

Good large-model training reaches 40–60% MFU. Low MFU means bottlenecks: data loading, communication, or small batches.

#### Example

7B model, 2T tokens:

```
training FLOPs ≈ 6 × 7e9 × 2e12 = 8.4e22
H100 peak ≈ 1e15 FLOP/s (bf16, with sparsity higher)
GPU-hours ≈ 8.4e22 / (1e15 × 3600 × 0.4) ≈ 58,000 GPU-hours
```

At $3/GPU-hour, ~$175k. This is why compute budgeting matters.

#### Scaling efficiency

```
efficiency = throughput(N GPUs) / (N × throughput(1 GPU))
```

Efficiency drops with communication overhead. Measure and report it.

---

### 9.14 Exercises

1. Train a small model with DDP on 2 GPUs; verify the effective batch and loss.
2. Implement a ring all-reduce in NumPy to understand the communication pattern.
3. Estimate the memory needed to train a 7B model with Adam in BF16.
4. Implement activation checkpointing and measure the memory/speed trade-off.
5. Compare FP32, FP16, and BF16 training stability.
6. Quantise a model to INT8 and measure accuracy vs latency.
7. Compute the pipeline bubble fraction for `p=4, m=8`.
8. Calculate MFU for a training run given tokens/sec and GPU peak.
9. Write a Kubernetes Job for multi-GPU training with checkpointing.
10. Explain when to use TP, PP, DP, and FSDP together.

---

## Part 10 — Alignment and Interpretability

> **Why this part matters:** `Roadmap.md` calls Phase 3 "The Anthropic Edge": RLHF, mechanistic interpretability, and Constitutional AI. These topics distinguish a candidate who understands models as systems from one who only calls APIs.

---

### 10.1 The alignment problem

#### Outer vs inner alignment

- **Outer alignment:** does the specified objective match what humans actually want?
- **Inner alignment:** does the learned model optimise the specified objective, or something else it discovered?

#### Specification gaming and reward hacking

The model finds a way to maximise the proxy reward without doing the intended task.

Examples:

- A cleaning robot learns to hide mess instead of cleaning.
- A game agent exploits a bug to farm points.
- An LLM learns to produce answers that graders like rather than true answers.

#### Goodhart's law

"When a measure becomes a target, it ceases to be a good measure." Every proxy reward is vulnerable.

#### Mesa-optimisation and deceptive alignment

A model may develop internal optimisation processes that pursue their own objectives. Deceptive alignment is the hypothetical case where a model behaves well during training to avoid modification, then defects. These are research concerns, not established facts; treat them as risk models to design against.

#### The alignment toolkit

| Approach | Idea |
|----------|------|
| RLHF | learn from human preferences |
| DPO | optimise preferences directly |
| Constitutional AI | AI feedback against principles |
| Red-teaming | adversarially find failures |
| Interpretability | understand internal mechanisms |
| Evaluations | measure capabilities and risks |
| Guardrails | constrain inputs/outputs/actions |

---

### 10.2 RLHF pipeline

#### Three stages

```
1. SFT: supervised fine-tuning on demonstrations
2. Reward model: learn a scalar reward from human comparisons
3. PPO: optimise the policy against the reward with a KL penalty
```

#### Stage 1 — SFT

Train the base model on high-quality `(prompt, response)` pairs. This teaches format and basic instruction following.

#### Stage 2 — Reward model

Collect comparisons: given a prompt and two responses, humans choose the better one. Train a model `r(x, y)` to score responses so that preferred responses score higher.

#### Stage 3 — PPO

Sample responses from the policy, score them with the reward model, and update the policy to increase reward while staying close to the SFT model (KL penalty).

```
maximize  E[R(x, y)] − β · KL(π(y|x) ‖ π_ref(y|x))
```

The KL term prevents reward hacking and catastrophic drift.

#### Why the reference model

Without it, the policy exploits the reward model's imperfections. The KL penalty keeps outputs in the distribution the reward model was trained on.

---

### 10.3 Reward modeling

#### Bradley–Terry model

For a prompt `x` and two responses `y_w` (preferred) and `y_l` (rejected):

```
P(y_w ≻ y_l | x) = σ(r(x, y_w) − r(x, y_l))
```

#### Loss

```
L = −log σ(r(x, y_w) − r(x, y_l))
```

Only differences matter; rewards are defined up to a constant.

```python
import torch
import torch.nn.functional as F

def reward_loss(r_w, r_l):
    return -F.logsigmoid(r_w - r_l).mean()
```

#### Practical issues

- **Reward hacking:** the policy finds high-reward outputs that humans dislike.
- **Length bias:** longer answers often get higher scores; control for length.
- **Annotator disagreement:** measure agreement and use multiple raters.
- **Distribution shift:** the policy moves away from the reward model's training data.
- **Calibration:** rewards are relative, not absolute.

#### Reward model ensembles

Train multiple reward models and use the minimum/average to reduce over-optimisation.

---

### 10.4 PPO

#### Policy gradient

```
∇J = E[∇log π(a|s) · A]
```

where `A` is the advantage (how much better than expected).

#### Clipped objective

```
r_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t)
L_CLIP = E[min(r_t A_t, clip(r_t, 1−ε, 1+ε) A_t)]
```

Clipping prevents destructively large updates.

#### Advantage estimation (GAE)

```
δ_t = r_t + γV(s_{t+1}) − V(s_t)
A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
```

#### Full RLHF objective

```
L = L_CLIP − c₁ · L_value + c₂ · entropy + β · KL(π ‖ π_ref)
```

#### Why PPO is hard

- Many moving parts: policy, value, reward, reference models.
- Sensitive to hyperparameters.
- Expensive (4 models in memory).
- Reward hacking and instability.

This motivated DPO.

---

### 10.5 DPO (Direct Preference Optimization)

#### Key insight

The optimal policy under a KL-constrained reward has a closed form. Substitute it into the preference likelihood and you can optimise preferences **without a separate reward model or RL loop**.

#### Loss

```
L_DPO = −log σ( β · [ log(π_θ(y_w|x)/π_ref(y_w|x))
                    − log(π_θ(y_l|x)/π_ref(y_l|x)) ] )
```

- `β` controls how strongly to deviate from the reference.
- Increase the likelihood of preferred responses relative to rejected ones.

```python
import torch.nn.functional as F

def dpo_loss(pi_logps_w, pi_logps_l, ref_logps_w, ref_logps_l, beta=0.1):
    logits = beta * ((pi_logps_w - ref_logps_w) - (pi_logps_l - ref_logps_l))
    return -F.logsigmoid(logits).mean()
```

#### DPO vs RLHF

| Aspect | RLHF (PPO) | DPO |
|--------|------------|-----|
| Reward model | required | not required |
| RL loop | yes | no |
| Stability | harder | easier |
| Memory | 4 models | 2 models |
| Performance | strong | competitive |
| Online data | can collect | offline pairs |

#### Variants

- **IPO:** avoids overfitting to preferences.
- **KTO:** uses binary good/bad labels instead of pairs.
- **ORPO:** combines SFT and preference optimisation.
- **SimPO:** reference-free, length-normalised.

---

### 10.6 Constitutional AI and RLAIF

#### Constitutional AI (Anthropic)

1. **Supervised phase:** the model critiques and revises its own outputs against a written constitution (principles).
2. **RL phase:** AI feedback (RLAIF) labels which response is better according to the constitution; train a reward model and optimise with RL.

#### Why

- Reduces reliance on human labels for every comparison.
- Makes values explicit and auditable.
- Scales oversight.

#### Risks

- The constitution may be ambiguous or incomplete.
- AI feedback can inherit model biases.
- Over-refusal and moralizing.
- Specification gaming against the principles.

#### RLAIF

Use an LLM as the preference labeller. Cheap and fast, but validate against human labels and watch for self-preference bias.

---

### 10.7 Red-teaming and evaluation

#### Red-teaming

Adversarially probe for:

- Jailbreaks and prompt injection.
- Harmful content (violence, self-harm, illegal).
- Bias and discrimination.
- Privacy leakage.
- Hallucination and misinformation.
- Tool misuse and excessive agency.
- Data exfiltration.

#### Evaluation types

| Type | What it measures |
|------|------------------|
| Capability evals | can the model do the task? |
| Safety evals | does it refuse harmful requests? |
| Robustness evals | does it hold under adversarial input? |
| Alignment evals | does it pursue intended goals? |
| Interpretability evals | do we understand internals? |

#### Refusal calibration

A model should refuse harmful requests but comply with benign ones. Measure both:

- **False refusal rate** on benign prompts.
- **Compliance rate** on harmful prompts.

Over-refusal is a product failure; under-refusal is a safety failure.

#### Benchmarks

TruthfulQA, BBQ (bias), RealToxicityPrompts, AdvBench, HarmBench, MMLU, GSM8K.

---

### 10.8 Mechanistic interpretability

#### Goal

Reverse-engineer the internal computations of a neural network: what features does it represent, and how do they combine to produce behavior?

#### Levels of analysis

| Level | Question |
|-------|----------|
| Neurons | what does a single neuron detect? |
| Features | what directions/concepts are represented? |
| Circuits | which components implement a behavior? |
| Algorithms | what computation is being performed? |

#### Key findings

- **Polysemanticity:** individual neurons respond to multiple unrelated concepts.
- **Superposition:** models represent more features than they have dimensions by using nearly-orthogonal directions.
- **Features:** interpretable directions exist (e.g., "gender", "is-French", "code").
- **Circuits:** specific head/MLP combinations implement tasks (induction heads, indirect object identification).
- **Induction heads:** a two-head circuit that copies patterns: one head attends to the previous token, another attends to the token after the previous occurrence, enabling in-context learning.

#### Techniques

| Technique | What it does |
|-----------|--------------|
| Probing | train a classifier on activations to detect a concept |
| Activation patching | swap activations between runs to find causal components |
| Ablation | zero/mean-ablate a component and measure effect |
| Logit lens | decode intermediate layers through the unembedding |
| Attention analysis | inspect attention patterns |
| Sparse autoencoders (SAEs) | decompose activations into sparse features |
| Transcoder | learn input→output mappings of MLPs |

#### Superposition and SAEs

If a model has `d` dimensions but represents `m > d` features, features are superimposed. Sparse autoencoders learn an overcomplete dictionary:

```
x ≈ Σ_i f_i(x) d_i
```

with an L1 penalty on `f` to encourage sparsity. Each dictionary vector `d_i` is a candidate feature.

```
L = ‖x − x̂‖² + λ‖f‖₁
```

Anthropic's "Towards Monosemanticity" and "Scaling Monosemanticity" use this approach to find interpretable features in Claude.

---

### 10.9 TransformerLens

TransformerLens (Neel Nanda) exposes model internals with hooks.

```python
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("gpt2-small")
logits, cache = model.run_with_cache("The capital of France is")

# Attention patterns for layer 0
pattern = cache["blocks.0.attn.hook_pattern"]   # (batch, heads, q, k)
print(pattern.shape)

# Residual stream after layer 3
resid = cache["blocks.3.hook_resid_post"]
print(resid.shape)

# Ablate a head: zero its output
def ablate_head(z, hook):
    z[:, 3, :, :] = 0.0
    return z

logits_ablated = model.run_with_hooks(
    "The capital of France is",
    fwd_hooks=[("blocks.0.attn.hook_z", ablate_head)],
)
```

#### Activation patching

Run a clean and corrupted prompt, then copy an activation from clean to corrupted at a specific position/component. If the output flips to the clean answer, that component is causally important.

```python
clean = "The capital of France is"
corrupted = "The capital of Germany is"

clean_logits, clean_cache = model.run_with_cache(clean)
corrupted_logits, corrupted_cache = model.run_with_cache(corrupted)

def patch(act, hook):
    act[:, -1, :] = clean_cache[hook.name][:, -1, :]
    return act

patched = model.run_with_hooks(
    corrupted,
    fwd_hooks=[("blocks.5.hook_resid_post", patch)],
)
```

#### Induction head experiment

1. Create a repeated random sequence: `A B C D ... A B C`.
2. Measure the model's prediction of `D` at the second `C`.
3. Identify heads that attend to the token after the previous occurrence.
4. Ablate them and watch the in-context learning ability drop.

This is a classic project for research-engineering applications.

---

### 10.10 Features, circuits, superposition, SAEs

#### Features

A feature is a property of the input that a model represents and uses. Examples: "this token is a number", "this text is in French", "this code has a bug".

Features can be:

- **Monosemantic:** one neuron/direction = one concept.
- **Polysemantic:** many concepts per neuron.
- **Distributed:** a concept spread across many neurons.

#### Circuits

A circuit is a subgraph of components that implements a behavior. Circuit analysis usually combines:

1. Behavioral task and metric.
2. Component ablation/patching.
3. Attention pattern inspection.
4. Causal validation on new inputs.

#### Superposition

Models compress many features into fewer dimensions. This is why neurons are polysemantic and why interpretability is hard.

Evidence: models can represent more features than dimensions if features are sparse.

#### Sparse autoencoders

Train an SAE on activations:

```python
class SAE(nn.Module):
    def __init__(self, d_model, d_sae):
        super().__init__()
        self.W_enc = nn.Parameter(torch.randn(d_model, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.randn(d_sae, d_model))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        f = torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        x_hat = f @ self.W_dec + self.b_dec
        return x_hat, f
```

Loss: reconstruction MSE + L1 sparsity. Evaluate with:

- **Feature interpretability:** do top-activating examples share a concept?
- **Reconstruction loss:** how much information is lost?
- **Sparsity:** average active features per token.

#### Open problems

- Scaling SAEs to frontier models.
- Validating that features are causal, not correlational.
- Understanding composition and circuits.
- Connecting interpretability to safety guarantees.

---

### 10.11 Safety engineering

#### Defense in depth

```
Data → Training → Evaluation → Deployment → Monitoring → Incident response
```

#### Training-time

- Curated data, filtering, deduplication.
- Safety fine-tuning and preference optimization.
- Red-teaming during development.
- Capability evaluations.

#### Deployment-time

- Input/output guardrails.
- Rate limits and abuse detection.
- Human oversight for high-stakes actions.
- Least-privilege tools.
- Audit logging.

#### Organizational

- Model cards and system cards.
- Risk assessments.
- Incident response plans.
- External audits.
- Clear ownership.

#### Evaluation is not proof

A model passing evals does not guarantee safety. Evals are samples; deployment needs monitoring and the ability to roll back.

---

### 10.12 Exercises

1. Implement the Bradley–Terry loss and train a tiny reward model on synthetic preferences.
2. Derive the DPO loss from the KL-constrained objective.
3. Implement PPO's clipped objective for a toy bandit.
4. Compare DPO and SFT on a small preference dataset.
5. Build a constitutional critique-revise loop with an LLM API.
6. Use TransformerLens to inspect attention patterns in GPT-2.
7. Ablate an attention head and measure the effect on a task.
8. Replicate the induction-head experiment.
9. Train a small SAE on GPT-2 activations and inspect features.
10. Write a red-team report with 20 adversarial prompts and results.

---

## Part 11 — Research Engineering Practice

> **Why this part matters:** `Roadmap.md` Phase 4 is "research agency and shipping": reproduce a paper, contribute to open source, and write about failures. Elite labs hire people who can run experiments rigorously, not just people who can train a model.

---

### 11.1 Reading papers

#### The three-pass method

**Pass 1 (5–10 min):** title, abstract, intro, headings, figures, conclusion.

Answer:

- What problem?
- What is the claim?
- Is it relevant to me?

**Pass 2 (30–60 min):** method and experiments, skip proofs.

Answer:

- What are the assumptions?
- What data/compute?
- What baselines?
- What metric?
- Does the evidence support the claim?

**Pass 3 (2–4 h):** reproduce an equation or small experiment.

Answer:

- Can I derive it?
- Can I implement it?
- What happens if I change one thing?

#### Paper summary template

```
Title / authors / year:
Problem:
Key idea (one sentence):
Method (3 bullets):
Data + compute:
Baselines:
Main result:
Ablations:
Limitations:
Threats to validity:
What I would test next:
```

#### Reading list by area

| Area | Start with |
|------|-----------|
| Transformers | Attention Is All You Need; GPT-2/3; LLaMA |
| Scaling | Kaplan et al.; Chinchilla |
| Efficiency | FlashAttention; PagedAttention/vLLM; LoRA; QLoRA |
| Alignment | InstructGPT; RLHF; DPO; Constitutional AI |
| Interpretability | Zoom In (circuits); Toy Models of Superposition; Towards Monosemanticity |
| Distributed | Megatron-LM; ZeRO; GPipe; FSDP |

---

### 11.2 Reproduction methodology

#### Choose the right paper

Good first reproductions:

- Small compute (single GPU or a few).
- Clear metric and public data.
- Code available or simple to implement.
- A specific claim you can isolate.

Avoid: frontier-scale training, proprietary data, vague claims.

#### Scope the reproduction

| Level | What you do |
|-------|-------------|
| L0 | Read and summarize |
| L1 | Re-implement a component and verify shapes/numbers |
| L2 | Reproduce a result on a smaller dataset/model |
| L3 | Match the paper's numbers at reduced scale |
| L4 | Extend or challenge the result |

Most portfolio projects should target **L2–L3**.

#### Reproduction plan

```
1. State the claim precisely.
2. Identify the minimum experiment that tests it.
3. Reimplement the baseline first.
4. Match the baseline numbers.
5. Add the proposed method.
6. Run with ≥3 seeds.
7. Compare with confidence intervals.
8. Document deviations and compute.
```

#### What to report

- Exact configs, seeds, hardware, and runtime.
- Deviations from the paper and why.
- Negative results.
- Compute cost.
- Code and logs.

**Negative results are valuable.** "I could not reproduce X under Y conditions" is a legitimate research contribution if rigorous.

---

### 11.3 Experimental design and ablations

#### The goal

Establish causal attribution: which component causes the improvement?

#### Controls

- **Baseline:** current best method.
- **Ablation:** remove one component at a time.
- **Placebo:** an equivalent-cost change that should not help.
- **Compute-matched comparison:** equal FLOPs/params, not just equal epochs.

#### Confounders

- Different data or preprocessing.
- Different hyperparameter budgets.
- Different evaluation prompts.
- Different hardware/precision.
- Early stopping on the test set.

#### Seeds and variance

Run at least 3 seeds; report mean ± std. A single run can be luck.

```python
import numpy as np
runs = [0.81, 0.83, 0.79]
print(np.mean(runs), np.std(runs, ddof=1))
```

#### Statistical significance

Use a paired test across seeds or bootstrap confidence intervals. Do not claim significance from non-overlapping error bars alone.

#### Ablation table

| Config | Params | Tokens | Metric | Δ |
|--------|--------|--------|--------|---|
| Baseline | 125M | 2B | 2.91 | — |
| + RoPE | 125M | 2B | 2.84 | −0.07 |
| + SwiGLU | 125M | 2B | 2.79 | −0.12 |
| + both | 125M | 2B | 2.71 | −0.20 |

Always show the cost (params, tokens, latency) alongside the gain.

---

### 11.4 Compute budgeting

#### FLOPs and GPU-hours

```
training FLOPs ≈ 6 × N × D
GPU-hours      ≈ FLOPs / (peak_FLOPs × MFU × 3600)
cost           ≈ GPU-hours × price_per_hour
```

Example: 1B params, 20B tokens, H100 at 40% MFU:

```
FLOPs = 6 × 1e9 × 20e9 = 1.2e20
GPU-hours = 1.2e20 / (1e15 × 0.4 × 3600) ≈ 83 GPU-hours
```

At $3/hour, ~$250. Small experiments are affordable; frontier runs are not.

#### Budgeting checklist

- Estimate before you run.
- Start with a tiny model/data subset.
- Use learning-rate sweeps on small runs.
- Scale up only after the pipeline is validated.
- Checkpoint frequently; use spot instances.
- Kill runs that are clearly failing.

#### Scaling laws for planning

Loss scales as a power law:

```
L(N) ≈ a N^(−α)
```

Fit on small runs, extrapolate cautiously. Chinchilla-style: balance parameters and tokens for a fixed compute budget.

---

### 11.5 Reproducibility

#### Sources of non-determinism

- GPU atomics and cuDNN kernels.
- Data loader order and workers.
- Random seeds and dropout.
- Floating-point accumulation order.
- Distributed communication.

#### Practical reproducibility

```python
import random, numpy as np, torch

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

Determinism can cost speed; use it for debugging and final comparisons, not necessarily every run.

#### Reproducibility package

```
repo/
  README.md          # setup + commands
  requirements.txt   # pinned
  configs/           # YAML per experiment
  data/              # DVC pointers or download script
  src/
  scripts/
  results/           # metrics, logs, plots
```

Log the git SHA, config hash, data hash, and container digest with every run.

---

### 11.6 Contributing to vLLM

vLLM is a high-throughput LLM serving engine built on PagedAttention.

#### Why contribute

- You learn production inference internals.
- It is a visible, respected open-source project.
- It demonstrates systems + ML skills.

#### Architecture you should understand

- **Scheduler:** continuous batching, prefill/decode.
- **PagedAttention:** KV cache in blocks with a page table.
- **Model executor:** runs forward passes on GPU.
- **Worker/engine:** distributed orchestration.
- **OpenAI-compatible server:** API layer.
- **Quantization backends:** GPTQ, AWQ, FP8.
- **Prefix caching:** reuse common prefixes.

#### First contribution path

1. Read the docs and run the server locally.
2. Join the community (GitHub issues, Discord).
3. Look for `good first issue` labels.
4. Start with docs, tests, or a small bug fix.
5. Follow the PR template; add tests.
6. Respond to review promptly.

#### Good first contributions

- Fix a documentation error.
- Add a test for an edge case.
- Improve an error message.
- Add support for a small model/config.
- Benchmark and report a regression.

#### Larger contributions

- Kernel optimization (Triton/CUDA).
- New quantization support.
- Scheduling improvements.
- Multi-modal support.
- Distributed inference.

#### PR checklist

- [ ] Reproduces the issue.
- [ ] Adds a test.
- [ ] Passes CI and lint.
- [ ] Measures performance impact.
- [ ] Updates docs.
- [ ] Is small and reviewable.

---

### 11.7 Technical writing

#### Why it matters

Research engineers must communicate: design docs, experiment reports, papers, incident reviews. Elite labs explicitly value people who can explain *why* something failed.

#### Blog post structure

```
1. Hook: the surprising result or failure.
2. Context: why it matters.
3. What I tried (with configs).
4. What happened (numbers, plots).
5. Why (analysis).
6. What I would do next.
7. Code/reproduction link.
```

#### Writing rules

- Lead with the result.
- One idea per paragraph.
- Show numbers and uncertainty.
- Separate observation from interpretation.
- Include failures and limitations.
- Make it reproducible.

#### Project README template

```markdown
# Project name
One-line description.

## Result
- Metric: X (baseline Y)
- Compute: Z GPU-hours
- Key finding: ...

## Method
...

## Reproduce
```bash
pip install -r requirements.txt
python train.py --config configs/base.yaml
```

## What didn't work
...

## Limitations
...
```

---

### 11.8 Portfolio projects

Aim for **3–5 deep projects**, not 20 shallow notebooks.

#### Tier 1 — Foundations (weeks)

1. **Linear algebra + PCA from scratch:** NumPy only, with derivations.
2. **Classical ML pipeline:** end-to-end tabular project with proper CV, tuning, and error analysis.
3. **Transformer from scratch:** GPT trained on Tiny Shakespeare (Part 7).

#### Tier 2 — Systems (weeks–months)

4. **Distributed training benchmark:** DDP vs FSDP on 2–8 GPUs; measure scaling efficiency and MFU.
5. **Inference optimization:** serve a model with vLLM; measure throughput/latency; add prefix caching or quantization.
6. **MLOps deployment:** Docker + Kubernetes + monitoring + canary.
7. **RAG system with evaluation:** retrieval + reranking + golden set + CI gate (see the GenAI book).

#### Tier 3 — Research (months)

8. **Paper reproduction:** LoRA, DPO, FlashAttention, or a small interpretability paper.
9. **Interpretability project:** induction heads or SAE features in GPT-2.
10. **Alignment experiment:** reward model + DPO on a preference dataset.
11. **Open-source contribution:** vLLM, Transformers, or a serving framework.

#### What makes a project stand out

- A clear question and a measured result.
- Rigorous baselines and ablations.
- Reproducible code and configs.
- Honest limitations.
- A write-up that explains the *why*.

#### What to avoid

- Tutorial clones with no new question.
- Cherry-picked metrics.
- No baseline.
- No error analysis.
- Undocumented hyperparameters.

---

### 11.9 Career paths

#### Research Engineer

**Focus:** implement and scale research ideas; run experiments; optimize training/inference.

**Interview:**

- Coding (Python, PyTorch, algorithms).
- ML fundamentals (optimization, architectures, evaluation).
- Systems (distributed training, GPU memory, serving).
- Research taste (paper discussion, experimental design).
- Communication.

#### Research Scientist

**Focus:** propose novel ideas; design and lead experiments; publish.

**Interview:**

- Deep ML theory.
- Paper critiques.
- Novel research proposal.
- Math and statistics.
- Evidence of independent research.

#### ML Engineer

**Focus:** production models and pipelines.

**Interview:**

- Coding and software engineering.
- ML fundamentals.
- System design (data pipelines, serving).
- MLOps.

#### AI Infra / SRE

**Focus:** GPU clusters, reliability, performance.

**Interview:**

- Distributed systems, Kubernetes, networking.
- CUDA/GPU performance.
- Incident response.
- Coding.

#### How to choose

| You enjoy | Consider |
|-----------|----------|
| Math, open-ended questions | Research Scientist |
| Building and scaling experiments | Research Engineer |
| Shipping products | ML Engineer |
| Systems, reliability, performance | AI Infra/SRE |
| Data, business, experiments | Data Scientist |

#### Application materials

- 1-page resume with metrics.
- GitHub with 3 strong repos.
- A technical blog or write-up.
- A short research statement (for research roles).
- References who can speak to your work.

---

### 11.10 The 12-month execution plan

| Month | Learn | Build | Output |
|-------|-------|-------|--------|
| 1 | Linear algebra, calculus | PCA from scratch; backprop by hand | Derivation notes |
| 2 | Probability, statistics | A/B test analysis; MLE | Stats cheat sheet |
| 3 | NumPy, pandas, classical ML | End-to-end tabular project | Repo + README |
| 4 | Deep learning, PyTorch | MLP + CNN | Training report |
| 5 | Transformers | GPT from scratch | Blog: "Building GPT" |
| 6 | NLP, fine-tuning | LoRA fine-tune | Model card |
| 7 | Distributed training | DDP/FSDP benchmark | Scaling report |
| 8 | MLOps, K8s | Deploy with monitoring | Demo + runbook |
| 9 | RLHF, DPO | Reward model + DPO | Experiment report |
| 10 | Interpretability | Induction heads / SAE | Write-up |
| 11 | Paper reproduction | Reproduce a small result | Repo + blog |
| 12 | Open source, writing | vLLM PR; 2 posts | Portfolio |

#### Weekly cadence

- 10–15 hours/week study + build.
- 1 paper/week (three-pass).
- 1 experiment/week with a written result.
- 1 blog post/month.
- 1 open-source PR/quarter.

#### Milestones

- Month 3: one end-to-end ML project deployed.
- Month 6: GPT from scratch + fine-tuning.
- Month 9: distributed training + alignment experiment.
- Month 12: reproduction + open-source contribution + portfolio.

---

### 11.11 Exercises

1. Read one paper with the three-pass method and write a one-page summary.
2. Reproduce a small result from a paper on a reduced dataset.
3. Design an ablation study for a component you built.
4. Estimate the compute cost of training a 1B model on 20B tokens.
5. Make a training run reproducible: seed, config, data hash, container.
6. Find a `good first issue` in vLLM or Transformers and open a PR.
7. Write a blog post about a failure in your project.
8. Build a portfolio README with results and reproduction steps.
9. Map your experience to a research engineer job description.
10. Do a mock paper critique with a friend.

---

## Part 12 — Case Study: Cricket Betting with XGBoost

> **Why this part matters:** `module0002-0001.md` presents a complete-looking pipeline that trains XGBoost on cricket statistics, converts predicted probabilities into "implied odds", and bets whenever expected value is positive. It is an excellent teaching case because the code *runs* and the story *sounds* right, yet almost every step contains a methodological error that would destroy the strategy in production. Learning to spot these errors is more valuable than memorising the code.

---

### 12.1 Problem framing

#### What the source claims

The source describes this workflow:

1. Collect Pakistan and India squad statistics from their last 5 performances.
2. Collect statistics from the last 3 games at Nassau County Stadium.
3. Acquire betting odds for those matches.
4. Train an XGBoost classifier to predict the match outcome.
5. Convert predicted probabilities into "implied odds" and compare with bookmaker odds.
6. Bet whenever expected value (EV) is positive.
7. Report that the model "performed well" under K-Fold cross-validation and made a profit.

#### What is actually being asked

Stripped of the narrative, the task is:

```
Given pre-match features X and bookmaker decimal odds o,
estimate P(home win), P(away win),
find outcomes where P * o > 1,
size the bet,
and measure realised profit out of sample.
```

That is a **forecasting + decision + risk** problem, not a classification problem. The distinction matters because the correct evaluation metric is **profit and calibration**, not accuracy.

#### The three questions any betting model must answer

| Question | Wrong answer | Right answer |
|----------|--------------|--------------|
| Is the probability accurate? | "Accuracy is 70%" | "Is it calibrated? Log loss? Brier score?" |
| Is there an edge? | "EV > 0 on training data" | "EV > 0 on unseen matches, after vig" |
| How much to bet? | "Always 10,000" | "Fractional Kelly on current bankroll" |

The source answers none of these correctly. We will fix each one.

---

### 12.2 Data and features

#### The data the source describes

| Table | Contents | Rows (implied) |
|-------|----------|----------------|
| `pak_ind_squad_stats.csv` | player/squad stats from last 5 games | ~5 matches |
| `nassau_games_stats.csv` | last 3 games at the venue | ~3 matches |
| `betting_odds.csv` | decimal odds for team1/team2 | matched rows |

Merged on `match_id`, this yields **single-digit rows**. That is the first fatal problem: XGBoost with hundreds of trees cannot learn from 5–8 examples. It will memorise them.

#### What a real dataset would need

```text
- Hundreds to thousands of historical matches
- Pre-match features only (no post-match leakage)
- Date/time for temporal splits
- Venue, toss, weather, squad availability
- Opening and closing odds from multiple bookmakers
- Result including no-result/abandoned handling
```

#### Feature groups and leakage risk

| Group | Examples | Leakage risk |
|-------|----------|--------------|
| Team form | wins in last 5, run rate | Low if computed strictly before match |
| Player form | batting average, strike rate | Medium — must exclude current match |
| Venue | average first-innings score | Low if historical only |
| Toss | toss winner, decision | Low |
| Odds | opening/closing decimal odds | **High** if closing odds are used |
| Result-derived | margin, player of match | **Fatal** |

**Golden rule:** every feature for match `t` must be computable using only data available strictly before match `t` starts. If you compute "last 5 games" including match `t`, you have leaked the answer.

#### Building rolling features correctly

```python
import pandas as pd

# matches sorted by date, one row per match with team-level result
def rolling_form(df, team_col, result_col, window=5):
    df = df.sort_values("date").copy()
    # shift(1) excludes the current match
    df["form"] = (
        df.groupby(team_col)[result_col]
          .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )
    return df
```

The `.shift(1)` is the entire leakage defence. Without it, the model sees the match it is predicting.

#### Sample size reality check

```python
# A rough learning curve sanity check
for n in [50, 200, 1000, 5000]:
    print(f"{n} rows: roughly {n // 10} positive examples per class")
```

With 5 rows you cannot estimate a probability. Any reported "cross-validation score" is noise.

---

### 12.3 Odds, implied probability, and EV

This is the mathematical core, and the source gets the EV formula right while misusing every input to it.

#### Decimal odds

Decimal odds `o` mean: stake 1 returns `o` if the bet wins (profit `o − 1`), and 0 if it loses.

```
implied probability = 1 / o
```

Example: odds 2.50 → implied probability 0.40.

#### The overround (vig)

Bookmakers price both sides so the implied probabilities sum to **more than 1**:

```
o_home = 1.90  →  1/1.90 = 0.5263
o_away = 1.90  →  1/1.90 = 0.5263
sum = 1.0526  →  overround = 5.26%
```

The bookmaker's margin is embedded. To recover "fair" probabilities, normalise:

```
p_fair_i = (1/o_i) / Σ_j (1/o_j)
```

```python
def remove_vig(odds):
    inv = [1.0 / o for o in odds]
    total = sum(inv)
    return [x / total for x in inv], total - 1.0

fair, vig = remove_vig([1.90, 1.90])
print(fair, vig)   # [0.5, 0.5] 0.0526
```

**Critical point:** the source never removes the vig. It compares model probability directly against raw decimal odds. That is fine for EV *if* the model probability is genuinely better than the market's, but it means the model must beat a 5%+ head start.

#### Expected value

For a 1-unit stake on an outcome with true probability `p` and decimal odds `o`:

```
EV = p · (o − 1) − (1 − p) · 1
   = p·o − p − 1 + p
   = p·o − 1
```

So:

```
EV > 0  ⇔  p > 1/o  ⇔  p·o > 1
```

This is exactly the condition "your probability is higher than the implied probability". The source's formula `(o−1)·p − (1−p)` is algebraically identical. Good.

```python
def expected_value(p, o):
    return p * o - 1.0

print(expected_value(0.55, 2.00))   # +0.10
print(expected_value(0.45, 2.00))   # -0.10
```

#### Why a positive EV on paper is not profit

`EV > 0` is a statement about the **true** `p`. If `p` is wrong — because of leakage, overfitting, or a tiny sample — then the computed EV is fiction. The source computes `p` from a model trained on the same rows it bets on, so the EV is guaranteed optimistic.

#### Closing line value (CLV)

The sharpest test of a betting model is whether it beats the **closing odds** (the final odds before the match, which incorporate all market information):

```
CLV = (your_odds / closing_odds) − 1
```

Consistently positive CLV is strong evidence of a real edge. The source never measures it.

---

### 12.4 The model

#### What the source does

```python
model = XGBClassifier()
cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='accuracy')
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

#### Why XGBoost is a poor default here

| Issue | Consequence |
|-------|-------------|
| Tiny dataset | Trees memorise; no generalisation |
| Binary accuracy objective | Optimises the wrong thing (0/1 loss, not calibration) |
| No calibration | Probabilities are uncalibrated; EV is biased |
| No temporal split | Future leaks into past |
| Default hyperparameters | No tuning possible with 5 rows |
| Class imbalance unhandled | If one team wins more often, predicts the majority |

#### What you actually need

1. **A probabilistic classifier** whose output is calibrated: logistic regression, or XGBoost + isotonic/Platt calibration.
2. **Log loss or Brier score** as the training/validation metric, because these reward calibrated probabilities.
3. **A temporal split / walk-forward validation**, because matches happen in order.
4. **A proper baseline:** the bookmaker's own implied probability. If you cannot beat the market's probability estimate, you have no edge.

#### Calibration

A model is calibrated if, among all predictions of 0.6, about 60% are positive.

```python
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=10)
plt.plot(prob_pred, prob_true, marker="o", label="model")
plt.plot([0, 1], [0, 1], linestyle="--", label="perfect")
plt.xlabel("Predicted probability")
plt.ylabel("Observed frequency")
plt.legend()
```

XGBoost's raw `predict_proba` is often overconfident. Calibrate before using it for EV.

#### Log loss and Brier score

```
Log loss = −(1/n) Σ [ y log p + (1−y) log(1−p) ]
Brier    = (1/n) Σ (p − y)²
```

Lower is better for both. Accuracy ignores the magnitude of probability errors, which is exactly what betting cares about.

---

### 12.5 Code review: what the source implementation gets wrong

This is the most important section of the chapter. Each item below is a real defect in the code shown in `module0002-0001.md`.

#### Defect 1 — Feature mismatch at prediction time (the code crashes)

Training:

```python
X = data.drop(columns=['actual_outcome', 'betting_odds_team1', 'betting_odds_team2'])
model.fit(X_train, y_train)
```

Prediction:

```python
X_full = data.drop(columns=['actual_outcome'])   # still contains betting_odds_team1/2
implied_odds = model.predict_proba(X_full)
```

`X_full` has **two extra columns** that the model never saw. scikit-learn/XGBoost will raise a feature-name mismatch error. If the columns happened to be reordered or the names stripped, the model would silently use the wrong features. This alone means the script does not run as written.

#### Defect 2 — Predicting on the training data

Even if the feature bug is fixed, `model.predict_proba(X_full)` scores **every row, including the rows used to fit the model**. The model has memorised those outcomes. The resulting probabilities are in-sample and therefore overconfident. Every EV and every profit figure derived from them is invalid.

**Fix:** predict only on rows the model never saw, using a temporal holdout.

#### Defect 3 — Using accuracy for a betting model

Accuracy treats a confident wrong probability and a barely-wrong probability identically. Betting depends on the *probability value*, not the hard label. A model with 70% accuracy can be uncalibrated and lose money; a model with 55% accuracy can be profitable if it is well calibrated and the odds are right.

**Fix:** evaluate with log loss, Brier score, calibration curves, and realised profit/CLV.

#### Defect 4 — Shuffled K-Fold on time-ordered data

```python
kf = KFold(n_splits=5, shuffle=True, random_state=42)
```

Matches are temporal. Shuffling lets the model train on future matches and validate on past ones — classic look-ahead leakage. Reported CV scores are inflated.

**Fix:** `TimeSeriesSplit` or a walk-forward loop.

#### Defect 5 — No baseline against the market

The source never asks: *is my probability better than the bookmaker's implied probability?* If the model merely reproduces the market, EV ≈ −vig and there is no edge. The market is the baseline that matters.

**Fix:** compare model log loss and Brier score against the vig-free implied probabilities.

#### Defect 6 — Betting both sides

```python
data['bet_team1'] = np.where(data['ev_team1_win'] > 0, initial_investment, 0)
data['bet_team2'] = np.where(data['ev_team2_win'] > 0, initial_investment, 0)
```

If the model's two probabilities sum to more than 1 (common with uncalibrated trees), **both** EVs can be positive. Betting both sides locks in a loss equal to the bookmaker's margin, because only one side can win while both stakes are paid.

**Fix:** normalise probabilities to sum to 1 and bet at most one side per match — the one with the highest positive EV.

#### Defect 7 — Fixed stake, no bankroll management

```python
initial_investment = 10000
```

Betting a constant 10,000 regardless of bankroll or edge guarantees eventual ruin if the edge is small or negative. There is no Kelly sizing, no maximum exposure, no stop-loss.

**Fix:** fractional Kelly on the current bankroll, capped.

#### Defect 8 — No handling of no-results, ties, or abandoned matches

Cricket has draws, ties, DLS-affected results, and abandoned matches. A binary `actual_outcome ∈ {1, 2}` silently mislabels or drops these, distorting both training and profit.

**Fix:** explicit outcome classes or exclusion rules, documented.

#### Defect 9 — Profit computed in-sample

`total_profit` is computed on the same rows used to train. It is a measure of memorisation, not skill. A model that memorises every result will show a large "profit".

**Fix:** walk-forward backtest on unseen matches with realistic stake sizing.

#### Defect 10 — No transaction costs or market frictions

Real betting involves stake limits, account restrictions, odds movement between bet placement and kickoff, and the possibility that the offered odds are stale. None are modelled.

#### Defect 11 — "Implied odds" is a misnomer and unused

```python
data['implied_odds_team1_win'] = 1 / data['prob_team1_win']
```

These are just the reciprocal of the model probability ("fair odds"). They are never compared to the bookmaker odds; the EV formula uses the raw probability directly. The column adds no information and the naming invites confusion with the bookmaker's implied probability.

#### Defect 12 — Claiming success from cross-validation

"Model performed well using K-Fold Cross Validation" is not evidence of a betting edge. With 5 rows, CV scores have enormous variance, and shuffled folds leak. The claim is unsupported.

#### Summary table

| # | Defect | Severity | Effect |
|---|--------|----------|--------|
| 1 | Feature mismatch at predict | Fatal | Code errors or silent wrong features |
| 2 | In-sample prediction | Fatal | Fake EV and profit |
| 3 | Accuracy metric | High | Optimises wrong objective |
| 4 | Shuffled KFold | High | Temporal leakage |
| 5 | No market baseline | High | Cannot prove edge |
| 6 | Bets both sides | High | Guaranteed loss after vig |
| 7 | Fixed stake | High | Risk of ruin |
| 8 | Ignores no-results | Medium | Biased labels/profit |
| 9 | In-sample profit | Fatal | Meaningless result |
| 10 | No frictions | Medium | Overstated returns |
| 11 | Misnamed implied odds | Low | Confusion |
| 12 | CV success claim | High | False confidence |

---

### 12.6 Corrected Python implementation

This version fixes the methodology. It is deliberately conservative: it will often conclude "no edge", which is the honest result for most betting models.

#### Step 1 — Load and sort by time

```python
import numpy as np
import pandas as pd

# One row per match, pre-match features only, plus odds and result.
df = pd.read_csv("matches.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# Target: 1 if team1 won, 0 otherwise. Exclude no-results explicitly.
df = df[df["result"].isin(["team1", "team2"])].copy()
df["y"] = (df["result"] == "team1").astype(int)

feature_cols = [
    "team1_form", "team2_form",
    "team1_elo", "team2_elo",
    "venue_avg_score", "toss_winner_is_team1",
]
```

#### Step 2 — Walk-forward split

```python
def walk_forward_splits(n, initial_train=0.5, n_folds=5):
    start = int(n * initial_train)
    step = (n - start) // n_folds
    for k in range(n_folds):
        train_end = start + k * step
        test_end = train_end + step
        yield np.arange(0, train_end), np.arange(train_end, min(test_end, n))
```

Each fold trains only on the past and tests on the immediate future. No shuffling.

#### Step 3 — Baseline: the market

```python
def vig_free_probs(o1, o2):
    inv1, inv2 = 1.0 / o1, 1.0 / o2
    total = inv1 + inv2
    return inv1 / total, inv2 / total
```

The market's vig-free probability is the number to beat.

#### Step 4 — Model with calibration

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, brier_score_loss

def make_model():
    base = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0)),
    ])
    return CalibratedClassifierCV(base, method="isotonic", cv=3)
```

Start with logistic regression: with small data it is more stable than XGBoost, and its probabilities are easier to calibrate. Only move to gradient boosting once you have enough rows.

#### Step 5 — Walk-forward evaluation

```python
records = []

for train_idx, test_idx in walk_forward_splits(len(df)):
    train, test = df.iloc[train_idx], df.iloc[test_idx]

    model = make_model()
    model.fit(train[feature_cols], train["y"])

    p1 = model.predict_proba(test[feature_cols])[:, 1]
    p2 = 1.0 - p1

    market_p1, market_p2 = vig_free_probs(test["odds1"].values, test["odds2"].values)

    for i, (_, row) in enumerate(test.iterrows()):
        records.append({
            "date": row["date"],
            "p1": p1[i], "p2": p2[i],
            "market_p1": market_p1[i], "market_p2": market_p2[i],
            "o1": row["odds1"], "o2": row["odds2"],
            "y": row["y"],
        })

results = pd.DataFrame(records)
```

#### Step 6 — Compare against the market

```python
model_ll = log_loss(results["y"], results["p1"])
market_ll = log_loss(results["y"], results["market_p1"])
model_brier = brier_score_loss(results["y"], results["p1"])
market_brier = brier_score_loss(results["y"], results["market_p1"])

print(f"log loss   model={model_ll:.4f}  market={market_ll:.4f}")
print(f"brier      model={model_brier:.4f}  market={market_brier:.4f}")
```

**Interpretation:** if the model's log loss is not lower than the market's, there is no evidence of an edge. Stop here. Most models fail this test, and that is the correct finding.

#### Step 7 — EV and one-side selection

```python
results["ev1"] = results["p1"] * results["o1"] - 1.0
results["ev2"] = results["p2"] * results["o2"] - 1.0

# Normalise model probabilities so they cannot both be positive-EV
total_p = results["p1"] + results["p2"]
results["p1"] = results["p1"] / total_p
results["p2"] = results["p2"] / total_p
results["ev1"] = results["p1"] * results["o1"] - 1.0
results["ev2"] = results["p2"] * results["o2"] - 1.0

# Choose at most one side per match
results["side"] = np.where(
    (results["ev1"] > 0) & (results["ev1"] >= results["ev2"]), 1,
    np.where((results["ev2"] > 0) & (results["ev2"] > results["ev1"]), 2, 0),
)
```

#### Step 8 — Fractional Kelly staking

```python
def kelly_fraction(p, o, fraction=0.25, cap=0.05):
    edge = p * o - 1.0
    if edge <= 0:
        return 0.0
    f = edge / (o - 1.0)
    return min(f * fraction, cap)

results["stake_frac"] = [
    kelly_fraction(p, o) if side == 1 else kelly_fraction(1 - p, o) if side == 2 else 0.0
    for p, o, side in zip(results["p1"], results["o1"], results["side"])
]
```

`fraction=0.25` is quarter-Kelly; `cap=0.05` limits any single bet to 5% of bankroll. Full Kelly is far too aggressive when `p` is uncertain.

#### Step 9 — Simulate the bankroll

```python
bankroll = 10_000.0
peak = bankroll
max_drawdown = 0.0
curve = []

for _, row in results.iterrows():
    stake = bankroll * row["stake_frac"]
    if row["side"] == 1:
        profit = stake * (row["o1"] - 1) if row["y"] == 1 else -stake
    elif row["side"] == 2:
        profit = stake * (row["o2"] - 1) if row["y"] == 0 else -stake
    else:
        profit = 0.0

    bankroll += profit
    peak = max(peak, bankroll)
    max_drawdown = max(max_drawdown, (peak - bankroll) / peak)
    curve.append(bankroll)

print(f"final bankroll: {bankroll:,.2f}")
print(f"return: {(bankroll / 10_000 - 1) * 100:.1f}%")
print(f"max drawdown: {max_drawdown * 100:.1f}%")
print(f"bets placed: {(results['side'] > 0).sum()} / {len(results)}")
```

#### Step 10 — Statistical honesty

```python
from scipy import stats

bets = results[results["side"] > 0].copy()
bets["clv"] = np.where(
    bets["side"] == 1,
    bets["o1"] / bets["closing_o1"] - 1,
    bets["o2"] / bets["closing_o2"] - 1,
)
t, p = stats.ttest_1samp(bets["clv"].dropna(), 0)
print(f"mean CLV: {bets['clv'].mean():.4f}  p={p:.4f}")
```

Report confidence intervals. A backtest with 40 bets and a positive return is not statistically meaningful.

#### What the corrected pipeline will usually show

On realistic data, the honest outcomes are:

1. **Model log loss worse than the market** → no edge, do not bet.
2. **Model log loss similar, profit positive by luck** → not significant.
3. **Model log loss better and CLV positive across many bets** → candidate edge, paper-trade first.

The corrected code is valuable precisely because it can say "no".

---

### 12.7 Backtesting and bankroll

#### Why a single train/test split is not enough

One split gives one number. Betting results are noisy: a 55% win rate over 20 bets is indistinguishable from a coin flip. Backtesting must report the **distribution** of outcomes.

#### Walk-forward backtest

```
fold 1: train [1..50]   test [51..60]
fold 2: train [1..60]   test [61..70]
fold 3: train [1..70]   test [71..80]
...
```

This mirrors reality: you only ever know the past.

#### Metrics to report

| Metric | Meaning |
|--------|---------|
| Number of bets | sample size; below ~100 is anecdotal |
| ROI | profit / total staked |
| Yield | profit / number of bets |
| Max drawdown | worst peak-to-trough bankroll fall |
| Sharpe-like ratio | mean return / std of returns |
| CLV | did you beat the closing line? |
| Calibration | predicted vs observed frequency |

#### Bootstrapping the result

```python
def bootstrap_roi(returns, n_boot=10_000):
    rng = np.random.default_rng(42)
    means = [rng.choice(returns, size=len(returns), replace=True).mean()
             for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])

returns = bets["profit_per_unit"].values
print(bootstrap_roi(returns))
```

If the 95% interval for ROI includes zero, you have not demonstrated an edge.

#### Bankroll simulation

```python
def simulate(bankroll, stakes, odds, outcomes, n_sims=1000, seed=0):
    rng = np.random.default_rng(seed)
    finals = []
    for _ in range(n_sims):
        b = bankroll
        for s, o, won in zip(stakes, odds, outcomes):
            b += s * (o - 1) if won else -s
            if b <= 0:
                b = 0
                break
        finals.append(b)
    return np.array(finals)
```

Report the median, the 5th percentile, and the probability of ruin.

#### Why "profitable so far" is not evidence

- Small samples: variance dominates.
- Survivorship: people post winners, not losers.
- Selection: many models tried, the best one shown.
- Data snooping: the backtest was tuned until it looked good.

---

### 12.8 Kelly criterion and risk

#### The Kelly formula

For decimal odds `o` and true probability `p`:

```
f* = (p·o − 1) / (o − 1) = edge / (o − 1)
```

`f*` is the fraction of bankroll to stake to maximise long-run log growth.

```python
def kelly(p, o):
    edge = p * o - 1
    return max(0.0, edge / (o - 1))

print(kelly(0.55, 2.0))   # 0.10  → stake 10% of bankroll
print(kelly(0.52, 2.0))   # 0.04
print(kelly(0.50, 2.0))   # 0.00
```

#### Why nobody bets full Kelly

- `p` is estimated, not known; overestimating `p` over-bets.
- Full Kelly has huge drawdowns (50%+ is common).
- Real odds move and stakes are capped.

**Practice:** quarter-Kelly to half-Kelly, with a per-bet cap and a total-exposure cap.

#### Risk of ruin

Even with a positive edge, over-betting can bankrupt you. The probability of ruin rises sharply as the stake exceeds Kelly.

```python
import numpy as np

def ruin_probability(p, o, fraction, n_bets=500, n_sims=5000, seed=1):
    rng = np.random.default_rng(seed)
    ruined = 0
    for _ in range(n_sims):
        bankroll = 1.0
        for _ in range(n_bets):
            stake = bankroll * fraction
            if rng.random() < p:
                bankroll += stake * (o - 1)
            else:
                bankroll -= stake
            if bankroll < 0.01:
                ruined += 1
                break
    return ruined / n_sims

for f in [0.01, 0.05, 0.10, 0.25, 0.50]:
    print(f, ruin_probability(0.55, 2.0, f))
```

#### Correlation and exposure

Bets are not independent when they are on the same match, the same team, or the same day. Correlated bets multiply risk. Cap total exposure per match and per day.

#### The asymmetry that kills accounts

A 50% drawdown requires a 100% gain to recover. Risk management is not optional; it is the difference between a strategy and a gamble.

---

### 12.9 JavaScript implementation

The source also requests a JavaScript version. Here is a clean implementation of the **decision and risk** layer — the part that is genuinely reusable. It assumes the probabilities come from a model trained elsewhere.

```javascript
/**
 * Convert decimal odds to vig-free probabilities.
 */
function vigFree(odds) {
  const inv = odds.map((o) => 1 / o);
  const total = inv.reduce((a, b) => a + b, 0);
  return { probs: inv.map((x) => x / total), overround: total - 1 };
}

/**
 * Expected value of a 1-unit stake.
 */
function expectedValue(p, decimalOdds) {
  return p * decimalOdds - 1;
}

/**
 * Full Kelly fraction, clamped to [0, 1].
 */
function kellyFraction(p, decimalOdds) {
  const edge = p * decimalOdds - 1;
  if (edge <= 0) return 0;
  return Math.min(edge / (decimalOdds - 1), 1);
}

/**
 * Choose at most one side per match, then size with fractional Kelly.
 */
function decideBet({ p1, p2, odds1, odds2, bankroll, fraction = 0.25, cap = 0.05 }) {
  const total = p1 + p2;
  const q1 = p1 / total;
  const q2 = p2 / total;

  const ev1 = expectedValue(q1, odds1);
  const ev2 = expectedValue(q2, odds2);

  let side = 0;
  if (ev1 > 0 && ev1 >= ev2) side = 1;
  else if (ev2 > 0 && ev2 > ev1) side = 2;

  if (side === 0) {
    return { side, stake: 0, ev: Math.max(ev1, ev2), reason: "no positive EV" };
  }

  const p = side === 1 ? q1 : q2;
  const o = side === 1 ? odds1 : odds2;
  const f = Math.min(kellyFraction(p, o) * fraction, cap);
  const stake = Math.round(bankroll * f * 100) / 100;

  return { side, stake, ev: side === 1 ? ev1 : ev2, fraction: f };
}

/**
 * Settle a bet. Returns profit (negative for a loss).
 */
function settle({ side, stake, odds1, odds2, winner }) {
  if (side === 0 || stake === 0) return 0;
  const odds = side === 1 ? odds1 : odds2;
  return side === winner ? stake * (odds - 1) : -stake;
}

// --- Example ---
const odds = [1.95, 1.95];
const { probs, overround } = vigFree(odds);

const bet = decideBet({
  p1: probs[0] * 0.55 + 0.45 * 0.52, // illustrative model output
  p2: probs[1] * 0.55 + 0.45 * 0.48,
  odds1: odds[0],
  odds2: odds[1],
  bankroll: 10000,
});

console.log({ overround, bet });
```

#### What to port and what not to

| Port | Do not port |
|------|-------------|
| EV and Kelly math | in-sample training |
| One-side selection | fixed stake |
| Vig removal | accuracy-as-success |
| Bankroll simulation | both-sides betting |

JavaScript is fine for the decision layer. Training stays in Python.

---

### 12.10 Lessons and ethics

#### The transferable lessons

1. **Correctness of the pipeline matters more than the model.** A perfect model with leakage produces confident nonsense.
2. **Match the metric to the decision.** Betting needs calibration and profit, not accuracy.
3. **Respect time.** Temporal data requires temporal validation.
4. **Always beat a baseline.** For markets, the baseline is the market.
5. **Backtest out of sample, with costs, and report uncertainty.**
6. **Size bets with risk management, not a constant.**
7. **It is acceptable — often correct — to conclude there is no edge.**

#### Why sports betting is a hard place to demonstrate ML skill

- Markets are highly efficient; closing lines aggregate enormous information.
- The vig means you start behind.
- Data is noisy and low-signal relative to sample size.
- Bookmakers limit or close accounts that win.
- Results are realised slowly, so feedback is delayed.

A model that "works" on 8 matches has learned nothing. This is the deepest lesson of the case study.

#### Ethics and legality

- **Jurisdiction:** sports betting is regulated and illegal in many places. Check local law.
- **Age and harm:** gambling causes real financial and psychological harm. Never build tools that encourage problem gambling.
- **Terms of service:** automated betting and scraping may violate bookmaker/platform terms.
- **Privacy:** squad and player data can be personal data; handle it lawfully.
- **Honesty:** do not present in-sample backtests as evidence of profit.
- **Responsible disclosure:** if you find a genuine market inefficiency, do not publish exploit details that harm others.

#### How to present this project honestly

```
Title: Can XGBoost beat cricket betting markets?
Question: does a pre-match model produce calibrated probabilities
          better than the closing line?
Method: walk-forward validation, log loss vs market baseline,
        fractional Kelly, CLV, bootstrap CI.
Result: model log loss X vs market Y; ROI with 95% CI.
Conclusion: no statistically significant edge (or: weak evidence).
What I learned: leakage, calibration, risk, market efficiency.
```

That framing is far more impressive to a research-engineering interviewer than a fabricated profit line, because it demonstrates judgement.

---

### 12.11 Exercises

1. Fix the feature-mismatch bug in the source code and confirm it runs.
2. Replace shuffled K-Fold with `TimeSeriesSplit` and compare the scores.
3. Show empirically that predicting on training data inflates accuracy and EV.
4. Construct a case where both sides have positive EV; explain the loss.
5. Implement vig removal and compare raw vs fair implied probabilities.
6. Calibrate an XGBoost model with isotonic regression and plot the calibration curve.
7. Compare model log loss against market log loss on a public dataset.
8. Implement quarter-Kelly and compare max drawdown against fixed staking.
9. Simulate ruin probability for full Kelly vs quarter-Kelly.
10. Write an honest one-page report concluding whether there is an edge.

---

## Part 13 — Exam and Interview Preparation

> **Why this part matters:** `module0001-0001.md` specifies a 40-mark assessment and lists the exact MCQ topics. This part converts the previous twelve parts into exam-ready form: structure, strategy, hands-on patterns, a 100-question bank, a mock exam, and a last-week plan.

---

### 13.1 Exam structure and weightage

#### The 40-mark split described in the source

```
ML          : 20 marks
NLP / DL    : 10 marks   (variants: 10/10, 15/5, 5/15)
Other       : 10 marks   (analysis, visualization, MCQs)
```

Treat the split as a planning guide, not a guarantee. The safest strategy is to be strong in the 20-mark ML core and never lose easy marks in the "other" section.

#### Likely question types

| Type | What it tests | How to prepare |
|------|---------------|----------------|
| MCQ theory | definitions, metrics, library behaviour | the 100-question bank below |
| Code output | predict what a snippet returns | run snippets, know `axis`, shapes |
| Hands-on coding | preprocess → fit → evaluate | the 11-question workflow in Part 4.16 |
| Short answer | explain a concept | one-paragraph explanations |
| Chart interpretation | read a confusion matrix / curve | metric formulas in Part 4.13 |
| Debugging | spot leakage or a shape error | the pitfalls in each part |

#### Mark allocation heuristics

- **Definitions and formulas** are cheap marks — never skip them.
- **Plot labelling** (title, axes, legend) is often worth explicit marks.
- **Explaining why** usually earns more than extra code.
- **Stating assumptions and limitations** distinguishes top answers.

#### What examiners reward

1. Correct preprocessing order (split before fit).
2. Correct metric for the task.
3. Interpretation of results, not just numbers.
4. Awareness of leakage and imbalance.
5. Clean, readable code with comments.

---

### 13.2 MCQ strategy

#### The recurring traps

| Trap | Example | Correct reasoning |
|------|---------|-------------------|
| Metric mismatch | "Accuracy on 99% negative class" | use precision/recall/F1/PR-AUC |
| Scaling order | "Scale then split" | split first, fit scaler on train |
| Axis confusion | `sum(axis=0)` | collapses rows, aggregates columns |
| Copy vs view | `a[2:5]` then modify | basic slice is a view |
| Encoding | label-encode nominal features | one-hot for nominal |
| Overfitting | "more trees always overfit" | random forest does not overfit with more trees |
| Regularisation | "L1 shrinks all weights" | L1 can set weights to zero |
| p-value | "probability H0 is true" | it is not |
| Correlation | "r=0 means independent" | only true for joint normals |
| Precision/recall | "high recall means few false positives" | recall is about false negatives |

#### Elimination heuristics

1. Eliminate answers that confuse precision with recall.
2. Eliminate answers that scale before splitting.
3. Eliminate answers that use accuracy for imbalanced data.
4. Eliminate answers that confuse parameters with hyperparameters.
5. Eliminate answers that claim correlation implies causation.
6. If two answers differ only by "always" vs "usually", prefer the qualified one.
7. When unsure between two library functions, recall the return type and shape.

#### Time management

```
Total time T, marks M.
Minutes per mark ≈ T / M.
Do all easy MCQs first (one pass).
Flag and return to calculations.
Never leave a blank MCQ — no negative marking is common.
Reserve the last 10% of time for review.
```

#### Code-output questions: a checklist

1. What are the shapes?
2. Is this a view or a copy?
3. Is the index aligned (pandas) or positional (NumPy)?
4. Does `axis` collapse rows or columns?
5. Is the dtype integer (truncation!) or float?
6. Does the function modify in place (`inplace=True`) or return a new object?

---

### 13.3 Hands-on patterns

These are the reusable patterns that cover most practical questions.

#### Pattern 1 — Load and inspect

```python
import pandas as pd

df = pd.read_csv("data.csv")
print(df.shape)
print(df.dtypes)
print(df.isna().sum())
print(df.duplicated().sum())
print(df.describe(include="all").T)
```

#### Pattern 2 — Clean

```python
df = df.drop_duplicates()
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["target"])
df["city"] = df["city"].fillna("Unknown").astype("category")
```

#### Pattern 3 — Split first

```python
from sklearn.model_selection import train_test_split

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

#### Pattern 4 — Preprocess in a pipeline

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numeric = X.select_dtypes(include="number").columns.tolist()
categorical = X.select_dtypes(exclude="number").columns.tolist()

preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numeric),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical),
])
```

#### Pattern 5 — Fit, predict, evaluate (classification)

```python
from sklearn.metrics import classification_report, confusion_matrix, f1_score

model.fit(X_train, y_train)
pred = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, zero_division=0))
print("weighted F1:", f1_score(y_test, pred, average="weighted"))
```

#### Pattern 6 — Fit, predict, evaluate (regression)

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

pred = model.predict(X_test)
print("MAE", mean_absolute_error(y_test, pred))
print("RMSE", np.sqrt(mean_squared_error(y_test, pred)))
print("R2", r2_score(y_test, pred))
```

#### Pattern 7 — Compare models

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline

candidates = {
    "logistic": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "gradient_boosting": GradientBoostingClassifier(random_state=42),
}

scores = {}
for name, clf in candidates.items():
    pipe = Pipeline([("prep", preprocess), ("clf", clf)])
    pipe.fit(X_train, y_train)
    scores[name] = f1_score(y_test, pipe.predict(X_test), average="weighted")

print(scores)
print("best:", max(scores, key=scores.get))
```

#### Pattern 8 — Cross-validate and tune

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(
    Pipeline([("prep", preprocess), ("clf", RandomForestClassifier(random_state=42))]),
    {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 5, 10]},
    cv=cv, scoring="f1_weighted", n_jobs=-1,
)
search.fit(X_train, y_train)
print(search.best_params_, search.best_score_)
```

#### Pattern 9 — Plot

```python
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.histplot(df["age"], bins=30, ax=axes[0])
axes[0].set_title("Age distribution")
axes[0].set_xlabel("Age")

sns.scatterplot(data=df, x="age", y="salary", hue="target", ax=axes[1])
axes[1].set_title("Age vs salary")

fig.tight_layout()
plt.show()
```

#### Pattern 10 — Text classification

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

text_model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000)),
])
text_model.fit(X_train_text, y_train_text)
```

#### Pattern 11 — Confusion-matrix derived metrics

```python
cm = confusion_matrix(y_test, pred)
tn, fp, fn, tp = cm.ravel()   # binary only

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
fpr = fp / (fp + tn)
fnr = fn / (fn + tp)
specificity = tn / (tn + fp)
```

#### Pattern 12 — Save and load

```python
import joblib

joblib.dump(pipeline, "model.joblib")
loaded = joblib.load("model.joblib")
loaded.predict(X_test.head())
```

---

### 13.4 100 rapid-fire Q&A

#### Python, NumPy, Pandas (Q1–Q30)

**Q1. Difference between a Python list and a NumPy array?**
A list is heterogeneous and stores pointers; an array is homogeneous, contiguous, and supports vectorised operations.

**Q2. What does `ndim` return?**
The number of dimensions (axes) of an array.

**Q3. `a.shape` for a 2D array with 3 rows and 4 columns?**
`(3, 4)`.

**Q4. What does `reshape(-1, 1)` do?**
Reshapes to a single column, inferring the number of rows.

**Q5. Difference between `a[2:5]` and `a[[2,3,4]]`?**
The slice is a view; fancy indexing returns a copy.

**Q6. What is broadcasting?**
Applying operations on arrays of different shapes by aligning dimensions from the right and expanding size-1 dimensions.

**Q7. `np.ones((3,4)) + np.arange(4)` — result shape?**
`(3, 4)`, because `(4,)` broadcasts across rows.

**Q8. `np.ones((3,4)) + np.arange(3)` — result?**
Error; shapes `(3,4)` and `(3,)` are incompatible.

**Q9. What does `axis=0` mean in `sum`?**
Collapse rows, producing a result per column.

**Q10. What does `axis=1` mean?**
Collapse columns, producing a result per row.

**Q11. Default dtype of `np.array([1,2,3])`?**
Integer (`int64` on most 64-bit platforms).

**Q12. Why prefer `np.linalg.solve` over `inv(A) @ b`?**
It is more numerically stable and faster.

**Q13. What is a pandas Series?**
A labelled one-dimensional array with an index.

**Q14. Difference between `loc` and `iloc`?**
`loc` is label-based and inclusive; `iloc` is integer-position-based and exclusive.

**Q15. `df.iloc[0:2]` returns how many rows?**
Two: positions 0 and 1.

**Q16. `df.loc[0:2]` returns how many rows?**
Up to three, because label slicing is inclusive.

**Q17. How to count missing values per column?**
`df.isna().sum()`.

**Q18. How to count total missing values?**
`df.isna().sum().sum()`.

**Q19. How to drop rows with any missing value?**
`df.dropna()`.

**Q20. Difference between `dropna` and `fillna`?**
`dropna` removes rows/columns; `fillna` replaces missing values.

**Q21. What does `value_counts(normalize=True)` return?**
Proportions instead of counts.

**Q22. How to add a column equal to the mean salary per city?**
`df["city_mean"] = df.groupby("city")["salary"].transform("mean")`.

**Q23. Difference between `agg` and `transform`?**
`agg` reduces to one row per group; `transform` returns one value per original row.

**Q24. What does `pd.concat([a, b], axis=0)` do?**
Stacks rows vertically.

**Q25. What does `axis=1` in `concat` do?**
Joins columns side by side.

**Q26. What is the purpose of `ignore_index=True`?**
Resets the index after concatenation.

**Q27. Merge type that keeps all left rows?**
A left join (`how="left"`).

**Q28. What causes a many-to-many merge to explode rows?**
Multiple matching keys on both sides produce the Cartesian product per key.

**Q29. What is `SettingWithCopyWarning`?**
A warning that you may be modifying a temporary slice rather than the original frame; fix with `.copy()`.

**Q30. How to reduce DataFrame memory for a low-cardinality string column?**
Convert it to `category` dtype.

#### Statistics (Q31–Q50)

**Q31. Mean vs median under skew?**
The mean is pulled by outliers; the median is robust.

**Q32. Formula for sample variance?**
`s² = (1/(n−1)) Σ (x_i − x̄)²`.

**Q33. Why divide by `n−1`?**
Bessel's correction makes the sample variance unbiased.

**Q34. What is the IQR?**
`Q3 − Q1`, the range of the middle 50% of data.

**Q35. IQR outlier rule?**
Outside `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`.

**Q36. State the Central Limit Theorem.**
The sample mean of i.i.d. variables with finite variance approaches `N(μ, σ²/n)` as `n` grows.

**Q37. What is standard error?**
The standard deviation of a statistic's sampling distribution; for a mean, `σ/√n`.

**Q38. What is a 95% confidence interval?**
An interval that would contain the true parameter in 95% of repeated samples.

**Q39. What is a p-value?**
The probability of data at least as extreme as observed, assuming `H₀` is true.

**Q40. What is a Type I error?**
Rejecting a true null hypothesis (false positive), rate `α`.

**Q41. What is a Type II error?**
Failing to reject a false null (false negative), rate `β`.

**Q42. What is statistical power?**
`1 − β`, the probability of detecting a true effect.

**Q43. What increases power?**
Larger effect size, larger sample, lower variance, higher `α`.

**Q44. When use a paired t-test?**
When the same units are measured twice (before/after).

**Q45. When use Welch's t-test?**
For two independent samples with possibly unequal variances.

**Q46. What does chi-square test?**
Association between categorical variables, or goodness of fit to expected frequencies.

**Q47. What does ANOVA test?**
Whether at least one of three or more group means differs.

**Q48. Pearson vs Spearman correlation?**
Pearson measures linear association; Spearman measures monotonic association using ranks.

**Q49. Does zero correlation imply independence?**
No, except for jointly normal variables.

**Q50. What is Simpson's paradox?**
A trend present in subgroups reverses when groups are combined.

#### Classical ML (Q51–Q75)

**Q51. Supervised vs unsupervised learning?**
Supervised uses labelled targets; unsupervised finds structure without labels.

**Q52. What is overfitting?**
Low training error but high validation error; the model memorises noise.

**Q53. What is underfitting?**
High error on both training and validation; the model is too simple.

**Q54. Bias–variance trade-off?**
Simple models have high bias; complex models have high variance; total error is bias² + variance + noise.

**Q55. What is the closed-form solution for linear regression?**
`β̂ = (XᵀX)⁻¹Xᵀy`.

**Q56. What does the logistic function output?**
A probability in `(0, 1)`.

**Q57. What loss does logistic regression minimise?**
Binary cross-entropy (log loss).

**Q58. What does an odds ratio `exp(w_j)` mean?**
The multiplicative change in odds for a one-unit increase in feature `j`.

**Q59. Ridge vs Lasso?**
Ridge (L2) shrinks coefficients; Lasso (L1) can set them exactly to zero.

**Q60. Why scale features before regularisation?**
Penalties are scale-dependent; unscaled features distort the penalty.

**Q61. What does `C` control in an SVM?**
The inverse regularisation strength: small `C` = stronger regularisation.

**Q62. What is the kernel trick?**
Computing dot products in a high-dimensional feature space without explicitly mapping.

**Q63. How does a decision tree choose a split?**
By maximising information gain or minimising Gini impurity (or MSE for regression).

**Q64. Gini impurity formula?**
`1 − Σ p_i²`.

**Q65. Entropy formula?**
`−Σ p_i log₂ p_i`.

**Q66. What is bagging?**
Training models on bootstrap samples and averaging, reducing variance.

**Q67. What makes random forest different from bagging?**
Random feature subsets at each split, which decorrelates the trees.

**Q68. Does adding trees to a random forest cause overfitting?**
No; it stabilises predictions, with diminishing returns.

**Q69. What is boosting?**
Sequentially fitting models to correct the errors of previous ones.

**Q70. What is the learning rate in gradient boosting?**
The shrinkage applied to each new tree's contribution.

**Q71. How does k-means work?**
Alternate assigning points to the nearest centroid and recomputing centroids until convergence.

**Q72. How to choose `k` in k-means?**
Elbow method, silhouette score, or domain knowledge.

**Q73. What is PCA?**
An orthogonal linear projection onto directions of maximum variance.

**Q74. Why is accuracy a bad metric for imbalanced data?**
A majority-class predictor achieves high accuracy while detecting nothing.

**Q75. Precision vs recall?**
Precision = `TP/(TP+FP)` (quality of positive predictions); recall = `TP/(TP+FN)` (coverage of actual positives).

#### Metrics and evaluation (Q76–Q85)

**Q76. F1 formula?**
`2PR/(P+R)`, the harmonic mean of precision and recall.

**Q77. Macro vs weighted F1?**
Macro averages classes equally; weighted averages by class support.

**Q78. What is ROC-AUC?**
The probability that a random positive is ranked above a random negative.

**Q79. When prefer PR-AUC over ROC-AUC?**
Under severe class imbalance, because ROC can look optimistic.

**Q80. What is specificity?**
`TN/(TN+FP)`, the true negative rate.

**Q81. What is the false positive rate?**
`FP/(FP+TN)`.

**Q82. What is the false negative rate?**
`FN/(FN+TP)`.

**Q83. RMSE vs MAE?**
RMSE penalises large errors more; MAE is more robust and in the same units.

**Q84. Can R² be negative?**
Yes, on unseen data when predictions are worse than the mean.

**Q85. What is data leakage?**
Using information unavailable at prediction time, producing optimistic evaluation.

#### NLP (Q86–Q92)

**Q86. What does `word_tokenize` return?**
A list of word tokens.

**Q87. Stemming vs lemmatization?**
Stemming chops suffixes heuristically; lemmatization uses a dictionary and POS to return a valid base form.

**Q88. Porter stem of "studies"?**
`studi`.

**Q89. Lemma of "better" as an adjective?**
`good`.

**Q90. What is TF-IDF?**
Term frequency multiplied by inverse document frequency; rewards terms frequent in a document but rare in the corpus.

**Q91. What is the naive Bayes assumption?**
Features are conditionally independent given the class.

**Q92. Rasa NLU vs Core?**
NLU does intent classification and entity extraction; Core manages dialogue.

#### Deep learning and Transformers (Q93–Q98)

**Q93. Why are non-linear activations necessary?**
Without them, stacked linear layers collapse into a single linear transformation.

**Q94. What is the gradient of softmax + cross-entropy with respect to logits?**
`p − y_onehot`.

**Q95. Why scale attention by `√d_k`?**
To keep dot-product variance near 1 and avoid softmax saturation.

**Q96. What does the causal mask do?**
Prevents a token from attending to future tokens during autoregressive training.

**Q97. What is the purpose of LayerNorm in Transformers?**
It stabilises activations across features per token, independent of batch size.

**Q98. What is the KV cache?**
Stored past keys and values that avoid recomputation during generation.

#### MLOps and systems (Q99–Q100)

**Q99. What is data drift?**
A change in the input distribution `P(X)` between training and production.

**Q100. What does DDP all-reduce?**
It averages gradients across processes so every replica applies the same update.

---

### 13.5 Mock exam

**Time:** 90 minutes. **Total:** 40 marks.
Do it closed-book, then mark yourself against the answers below.

#### Section A — MCQ (10 × 1 = 10 marks)

1. Which metric is most appropriate for a rare-disease detector?
   a) accuracy b) precision/recall c) R² d) MAE

2. `np.arange(6).reshape(2, 3).sum(axis=0)` equals:
   a) `[3, 5, 7]` b) `[3, 12]` c) `[0, 1, 2]` d) `21`

3. Which is a view?
   a) `a[[0, 1]]` b) `a[a > 0]` c) `a[0:2]` d) `a.copy()`

4. L1 regularisation can:
   a) only shrink b) set weights to zero c) increase variance d) remove bias

5. A p-value is:
   a) `P(H₀ | data)` b) `P(data or more extreme | H₀)` c) power d) `1 − α`

6. Random forest primarily reduces:
   a) bias b) variance c) noise d) labels

7. Scaling before train-test split causes:
   a) underfitting b) leakage c) class imbalance d) overfitting only

8. The gradient of softmax + cross-entropy w.r.t. logits is:
   a) `p − y` b) `y − p` c) `p·y` d) `log p`

9. `pd.concat([a, b], axis=1)`:
   a) stacks rows b) joins columns c) merges on index only d) sorts

10. In DDP, gradients are synchronised by:
    a) broadcast b) all-reduce c) all-to-all d) shuffle

#### Section B — Short answer (5 × 2 = 10 marks)

11. Explain why accuracy is misleading for a 99:1 imbalanced dataset.
12. State two differences between stemming and lemmatization.
13. Why must a scaler be fit on the training set only?
14. What is the difference between data drift and concept drift?
15. Why does attention need positional information?

#### Section C — Coding (2 × 5 = 10 marks)

16. Given `df` with `age`, `city`, and `churn`, write code to: split the data, impute and encode, train a random forest, and print a classification report.
17. Write a function that computes precision, recall, F1, FPR, and FNR from a binary confusion matrix, and state which metric you would optimise if false negatives are costly.

#### Section D — Analysis (1 × 10 = 10 marks)

18. A model reports 92% accuracy, but the positive class is 4% of the data. The confusion matrix is `TN=880, FP=40, FN=60, TP=20`.
    a) Compute precision, recall, F1, FPR, FNR.
    b) Is the model useful? Justify.
    c) Propose two improvements and the metric you would track.

#### Answer key

**Section A:** 1-b, 2-a, 3-c, 4-b, 5-b, 6-b, 7-b, 8-a, 9-b, 10-b.

**Section B (model answers):**

11. A predictor that always says "negative" gets 99% accuracy while catching zero positives; accuracy ignores the cost of false negatives. Use precision, recall, F1, or PR-AUC.
12. Stemming is rule-based and may output non-words; lemmatization is dictionary/morphology-based and uses POS to output valid words. Stemming is faster.
13. The test set must remain unseen; fitting the scaler on all data leaks the test mean and variance into training, inflating performance.
14. Data drift is a change in `P(X)`; concept drift is a change in `P(y|X)`. The second breaks the learned relationship even if inputs look normal.
15. Self-attention is permutation-invariant; without positional encoding, "dog bites man" and "man bites dog" are identical to the model.

**Section C (16):**

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

X = df.drop(columns=["churn"])
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), ["age"]),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ]), ["city"]),
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", RandomForestClassifier(n_estimators=300, random_state=42)),
])
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test), zero_division=0))
```

**(17):**

```python
def binary_metrics(cm):
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "fpr": fpr, "fnr": fnr}

# If false negatives are costly, maximise recall (and watch precision).
```

**Section D (18):**

```
precision = 20 / (20 + 40) = 0.333
recall    = 20 / (20 + 60) = 0.250
f1        = 2·0.333·0.25 / (0.333+0.25) = 0.286
FPR       = 40 / (40 + 880) = 0.0435
FNR       = 60 / (60 + 20)  = 0.75
```

a) As above.
b) Not useful for detecting positives: it misses 75% of them and only a third of its positive predictions are correct. The 92% accuracy is an artefact of the 4% base rate.
c) Improve with class weights or resampling, threshold tuning, better features, or more positive data. Track recall and PR-AUC, plus precision to control alert volume.

#### Marking guide

| Band | Score | Characteristics |
|------|-------|-----------------|
| Excellent | 34–40 | correct formulas, leakage-aware, interprets results |
| Good | 26–33 | minor errors, decent interpretation |
| Pass | 20–25 | correct basics, weak analysis |
| Needs work | <20 | metric confusion, leakage, no interpretation |

---

### 13.6 Last-week plan

#### Seven days out

| Day | Focus | Deliverable |
|-----|-------|-------------|
| −7 | Re-read Parts 2 and 4; rerun the 11-question workflow | working notebook |
| −6 | Statistics: formulas, tests, CI, A/B | one-page formula sheet |
| −5 | Metrics: confusion matrix, ROC/PR, regression | solve 20 metric questions |
| −4 | NLP: tokenization, stemming, TF-IDF, Rasa | run each snippet once |
| −3 | DL/Transformers: attention, backprop, softmax gradient | derive on paper |
| −2 | Full mock exam under time | score and review errors |
| −1 | Light review of mistakes; sleep early | no new topics |

#### The morning of the exam

- Review the formula sheet only.
- Re-read the metric table (precision/recall/F1/FPR/FNR).
- Remember the two golden rules: **split before fit**, **match metric to task**.
- Bring: ID, allowed materials, water.

#### During the exam

1. Read the whole paper first; note mark values.
2. Do MCQs in one pass; flag uncertain ones.
3. For coding, write the skeleton first (imports, split, pipeline, fit, evaluate), then fill in.
4. Label every plot.
5. State assumptions in analysis questions.
6. If time is short, write the approach in words — partial marks are common.
7. Reserve 10 minutes to check for leakage, shape errors, and missing labels.

#### The ten facts most likely to be tested

1. Split before scaling; fit transforms on train only.
2. Accuracy is misleading under imbalance; use precision/recall/F1/PR-AUC.
3. Precision = `TP/(TP+FP)`; recall = `TP/(TP+FN)`.
4. L1 selects features; L2 shrinks.
5. Random forest reduces variance; boosting reduces bias.
6. A p-value is not `P(H₀ | data)`.
7. Stemming vs lemmatization: heuristic vs dictionary.
8. Non-linearity is what makes depth useful.
9. Softmax + cross-entropy gradient is `p − y`.
10. Attention is `softmax(QKᵀ/√d_k)V`.

#### After the exam

- Write down every question you were unsure about.
- Rebuild weak areas within 48 hours while memory is fresh.
- Add the mistakes to a personal error log.

---

## Appendices

---

## Appendix A — Glossary

| Term | Definition |
|------|------------|
| **Accuracy** | Fraction of predictions that are correct; misleading under class imbalance. |
| **Activation function** | Non-linear function applied to a layer's output (ReLU, GELU, sigmoid). |
| **Adam / AdamW** | Adaptive optimizers using first and second moment estimates; AdamW decouples weight decay. |
| **All-reduce** | Collective operation that combines values across processes and distributes the result. |
| **Attention** | Weighted aggregation where each query attends to keys and retrieves values. |
| **AUC** | Area under the ROC curve; probability a positive ranks above a negative. |
| **Autograd** | Automatic differentiation engine that records operations and computes gradients. |
| **Bagging** | Bootstrap aggregating; trains models on resamples and averages. |
| **Batch norm** | Normalisation across the batch per channel; speeds training, batch-dependent. |
| **Bias–variance** | Decomposition of error into bias², variance, and irreducible noise. |
| **BLEU** | N-gram precision metric for translation with a brevity penalty. |
| **Boosting** | Sequential ensemble that fits each model to previous errors. |
| **Broadcasting** | NumPy rule for combining arrays of different shapes. |
| **Calibration** | Agreement between predicted probabilities and observed frequencies. |
| **Causal mask** | Mask preventing attention to future tokens. |
| **Chinchilla** | Compute-optimal scaling result: balance parameters and tokens (~20 tokens/param). |
| **CLV** | Closing line value; whether your odds beat the final market odds. |
| **Confusion matrix** | Table of TP, FP, FN, TN counts. |
| **Constitutional AI** | Alignment method using written principles and AI feedback. |
| **Cross-entropy** | `−Σ p log q`; standard classification loss. |
| **Cross-validation** | Resampling procedure that averages performance across folds. |
| **DDP** | Distributed Data Parallel; replicates the model and all-reduces gradients. |
| **Decimal odds** | Stake 1 returns `o` on a win; implied probability `1/o`. |
| **Dimensionality reduction** | Mapping data to fewer dimensions (PCA, t-SNE, UMAP). |
| **DPO** | Direct Preference Optimization; preference learning without a reward model or RL loop. |
| **Dropout** | Randomly zeroing activations during training as regularisation. |
| **Embedding** | Dense vector representation of a token, item, or entity. |
| **Entropy** | `−Σ p log p`; measure of uncertainty. |
| **Epoch** | One full pass over the training dataset. |
| **EV** | Expected value; for a unit stake, `p·o − 1`. |
| **F1** | Harmonic mean of precision and recall. |
| **False negative** | A positive the model predicted as negative. |
| **False positive** | A negative the model predicted as positive. |
| **Feature engineering** | Creating informative inputs from raw data. |
| **Fine-tuning** | Further training a pretrained model on task data. |
| **FlashAttention** | IO-aware exact attention that avoids materialising the full score matrix. |
| **FSDP** | Fully Sharded Data Parallel; shards parameters, gradients, optimizer states. |
| **Gini impurity** | `1 − Σ p_i²`; split criterion for classification trees. |
| **Gradient accumulation** | Summing gradients over micro-batches to simulate a larger batch. |
| **Gradient checkpointing** | Recomputing activations in backward to save memory. |
| **GQA** | Grouped-query attention; shares K/V heads across query heads. |
| **Hallucination** | Fluent but false model output. |
| **Hinge loss** | `max(0, 1 − y·score)`; SVM loss. |
| **Hyperparameter** | Configuration set before training (learning rate, depth). |
| **Imputation** | Filling missing values with estimates. |
| **Induction head** | Attention circuit that copies patterns and supports in-context learning. |
| **Information gain** | Entropy reduction from a split. |
| **IQR** | Interquartile range, `Q3 − Q1`. |
| **Kelly criterion** | Optimal bankroll fraction `(p·o − 1)/(o − 1)`. |
| **KL divergence** | `Σ p log(p/q)`; asymmetric measure of distribution difference. |
| **k-means** | Centroid clustering minimising within-cluster squared distance. |
| **KV cache** | Cached past keys/values to avoid recomputation during generation. |
| **Label encoding** | Mapping categories to integers; implies order, so only for ordinal targets. |
| **Leakage** | Using information unavailable at prediction time. |
| **Lemmatization** | Dictionary-based reduction to a valid base form. |
| **Learning rate** | Step size for parameter updates. |
| **Log loss** | Binary cross-entropy; rewards calibrated probabilities. |
| **LoRA** | Low-rank adapters for parameter-efficient fine-tuning. |
| **Macro average** | Unweighted mean of per-class metrics. |
| **Max pooling** | Downsampling by taking the maximum in each window. |
| **MLE** | Maximum likelihood estimation. |
| **Mixed precision** | Training with fp16/bf16 compute and fp32 master weights. |
| **MLP** | Multilayer perceptron; stacked fully connected layers with non-linearities. |
| **Model registry** | Versioned store of trained models with metadata. |
| **Momentum** | Optimizer that accumulates past gradients. |
| **N-gram** | Contiguous sequence of `n` tokens. |
| **Naive Bayes** | Classifier assuming conditional independence of features given the class. |
| **NER** | Named entity recognition. |
| **NCCL** | NVIDIA collective communication library. |
| **Normalisation** | Rescaling activations or features to a standard range/distribution. |
| **Odds ratio** | `exp(w_j)`; multiplicative change in odds per unit of a feature. |
| **One-hot encoding** | Binary columns for each category; avoids false ordering. |
| **Overfitting** | Fitting noise; low train error, high validation error. |
| **PagedAttention** | Block-based KV cache management used by vLLM. |
| **PCA** | Projection onto directions of maximum variance. |
| **Perplexity** | `exp(cross-entropy)`; language-model uncertainty. |
| **Pipeline** | Composed preprocessing and model steps fitted as one object. |
| **PPO** | Proximal Policy Optimization; clipped policy-gradient RL algorithm. |
| **Precision** | `TP/(TP+FP)`; fraction of positive predictions that are correct. |
| **PR-AUC** | Area under the precision–recall curve; better under imbalance. |
| **Quantization** | Reducing numeric precision of weights/activations (INT8, INT4, FP8). |
| **R²** | Fraction of variance explained; can be negative out of sample. |
| **Recall** | `TP/(TP+FN)`; fraction of actual positives found. |
| **Regularisation** | Penalty on model complexity to reduce overfitting. |
| **ReLU** | `max(0, z)`; cheap, sparse activation. |
| **RLHF** | Reinforcement learning from human feedback. |
| **RMSNorm** | LayerNorm without mean centring. |
| **ROC curve** | TPR vs FPR across thresholds. |
| **RoPE** | Rotary positional embedding; encodes relative position by rotation. |
| **ROUGE** | Recall-oriented n-gram overlap for summarisation. |
| **SAE** | Sparse autoencoder; decomposes activations into sparse features. |
| **Scaling law** | Power-law relationship between loss and model/data/compute. |
| **Self-attention** | Attention of a sequence on itself. |
| **SFT** | Supervised fine-tuning. |
| **Silhouette** | Clustering cohesion/separation score in `[−1, 1]`. |
| **SMOTE** | Synthetic minority oversampling. |
| **Softmax** | `exp(z_i)/Σexp(z_j)`; converts logits to probabilities. |
| **Stemming** | Heuristic suffix removal. |
| **Stratified split** | Split preserving class proportions. |
| **Superposition** | Representing more features than dimensions using near-orthogonal directions. |
| **SVD** | `A = UΣVᵀ`; factorisation used for PCA and low-rank approximation. |
| **Tensor parallelism** | Sharding weight matrices across devices. |
| **TF-IDF** | Term frequency × inverse document frequency. |
| **TimeSeriesSplit** | Cross-validation that always trains on the past. |
| **Tokenization** | Splitting text into tokens/ids. |
| **Transfer learning** | Reusing a pretrained model for a new task. |
| **Transformer** | Attention-based architecture with residual blocks and feed-forward layers. |
| **True negative rate** | Specificity, `TN/(TN+FP)`. |
| **Type I error** | False positive; rejecting a true null. |
| **Type II error** | False negative; failing to reject a false null. |
| **Underfitting** | Model too simple; high error on train and validation. |
| **Vanishing gradient** | Gradients shrink through many layers, slowing learning. |
| **Vig / overround** | Bookmaker margin; implied probabilities sum above 1. |
| **Weight decay** | L2 penalty on weights. |
| **ZeRO** | DeepSpeed memory optimisation that shards optimizer state, gradients, parameters. |

---

## Appendix B — Formula sheet

### Linear algebra

```
Matrix multiply:      (m×n)(n×p) = (m×p)
Transpose:            (AB)ᵀ = BᵀAᵀ
Inverse:              (AB)⁻¹ = B⁻¹A⁻¹
Rank:                 rank(A) = rank(Aᵀ) = rank(AᵀA)
Eigen:                Av = λv,  det(A − λI) = 0
Trace/det:            Σλ_i = tr(A),  Πλ_i = det(A)
SVD:                  A = UΣVᵀ,  A_k = Σ_{i≤k} σ_i u_i v_iᵀ
Pseudoinverse:        A⁺ = VΣ⁺Uᵀ
```

### Norms and similarity

```
L1:        ‖x‖₁ = Σ|x_i|
L2:        ‖x‖₂ = √(Σx_i²)
L∞:        ‖x‖∞ = max|x_i|
Cosine:    cos θ = (x·y)/(‖x‖‖y‖)
Projection: proj_u(x) = (x·u)u
```

### Calculus

```
Chain rule:        d/dx f(g(x)) = f'(g(x))g'(x)
Gradient:          ∇f = [∂f/∂x₁, ..., ∂f/∂x_n]ᵀ
Jacobian:          J_ij = ∂f_i/∂x_j
Hessian:           H_ij = ∂²f/∂x_i∂x_j
∂(aᵀx)/∂x = a
∂(xᵀAx)/∂x = (A + Aᵀ)x
∂‖x‖²/∂x = 2x
```

### Backprop (2-layer network)

```
z1 = W1x + b1
h  = σ(z1)
z2 = W2h + b2
L  = ½‖z2 − y‖²

dL/dz2 = z2 − y
dL/dW2 = dL/dz2 · hᵀ
dL/dh  = W2ᵀ · dL/dz2
dL/dz1 = dL/dh ⊙ σ'(z1)
dL/dW1 = dL/dz1 · xᵀ
```

### Probability

```
P(A|B) = P(A∩B)/P(B)
Bayes:  P(A|B) = P(B|A)P(A)/P(B)
E[aX+b] = aE[X]+b
Var(X) = E[X²] − E[X]²
Var(aX+b) = a²Var(X)
Cov(X,Y) = E[XY] − E[X]E[Y]
Corr = Cov/(σ_X σ_Y)
Var(X+Y) = Var(X)+Var(Y)+2Cov(X,Y)
```

### Distributions

```
Bernoulli(p):  mean p,        var p(1−p)
Binomial(n,p): mean np,       var np(1−p)
Poisson(λ):    mean λ,        var λ
Uniform(a,b):  mean (a+b)/2,  var (b−a)²/12
Normal(μ,σ²):  mean μ,        var σ²
Exponential(λ):mean 1/λ,      var 1/λ²
Beta(α,β):     mean α/(α+β)
```

### Information theory

```
Entropy:        H(X) = −Σp log p
Cross-entropy:  H(p,q) = −Σp log q
KL:             KL(p‖q) = Σp log(p/q)
Mutual info:    I(X;Y) = H(X) − H(X|Y)
```

### Statistics

```
SE(mean) = σ/√n
CI       = x̄ ± t_{1−α/2,n−1}·s/√n
t        = (x̄ − μ₀)/(s/√n)
Welch t  = (x̄₁−x̄₂)/√(s₁²/n₁ + s₂²/n₂)
χ²       = Σ(O−E)²/E
F        = between-group variance / within-group variance
Cohen's d = (x̄₁−x̄₂)/s_pooled
n ≈ 16σ²/Δ²   (80% power, α=0.05, two-sided)
```

### Regression

```
Simple:   β̂₁ = Cov(x,y)/Var(x),  β̂₀ = ȳ − β̂₁x̄
Multiple: β̂ = (XᵀX)⁻¹Xᵀy
R²      = 1 − SS_res/SS_tot
Adj R²  = 1 − (1−R²)(n−1)/(n−p−1)
MAE     = (1/n)Σ|y−ŷ|
RMSE    = √((1/n)Σ(y−ŷ)²)
MAPE    = (100/n)Σ|(y−ŷ)/y|
```

### Classification metrics

```
Accuracy    = (TP+TN)/(TP+TN+FP+FN)
Precision   = TP/(TP+FP)
Recall      = TP/(TP+FN)
Specificity = TN/(TN+FP)
F1          = 2PR/(P+R)
FPR         = FP/(FP+TN)
FNR         = FN/(FN+TP)
Log loss    = −(1/n)Σ[y log p + (1−y)log(1−p)]
Brier       = (1/n)Σ(p−y)²
```

### Trees and ensembles

```
Entropy:    H(S) = −Σp_i log₂ p_i
Gini:       G(S) = 1 − Σp_i²
Info gain:  H(parent) − Σ(|S_v|/|S|)H(S_v)
Boosting:   F_m = F_{m−1} + η·h_m
```

### Clustering

```
k-means objective: Σ_k Σ_{x∈C_k} ‖x − μ_k‖²
Silhouette:        (b−a)/max(a,b)
```

### Optimisation

```
SGD:       θ ← θ − η∇L
Momentum:  v ← βv + (1−β)∇L;  θ ← θ − ηv
Adam:      m ← β₁m + (1−β₁)g
           v ← β₂v + (1−β₂)g²
           m̂ = m/(1−β₁ᵗ),  v̂ = v/(1−β₂ᵗ)
           θ ← θ − η·m̂/(√v̂ + ε)
```

### Neural networks

```
Linear:        y = Wx + b
ReLU:          max(0,z)
Sigmoid:       1/(1+e^{−z})
Tanh:          (e^z − e^{−z})/(e^z + e^{−z})
GELU:          z·Φ(z)
Softmax:       e^{z_i}/Σe^{z_j}
BCE:           −[y log p + (1−y)log(1−p)]
CE:            −Σ y_k log p_k
∂CE/∂z = p − y
```

### Attention and Transformers

```
Q = XW_Q,  K = XW_K,  V = XW_V
Attention = softmax(QKᵀ/√d_k)V
MHA = Concat(head_1..head_h)W_O
FFN = W₂·act(W₁x + b₁) + b₂
LayerNorm = γ(x−μ)/√(σ²+ε) + β
RMSNorm   = γx/√(mean(x²)+ε)
RoPE: rotate q,k by position angle; score depends on (m−n)
```

### Positional encoding

```
PE(pos,2i)   = sin(pos/10000^{2i/d})
PE(pos,2i+1) = cos(pos/10000^{2i/d})
```

### Distributed training

```
Effective batch = per_gpu × world_size × accum_steps
Training FLOPs  ≈ 6ND
Inference FLOPs ≈ 2N per token
MFU = achieved FLOPs/s ÷ peak FLOPs/s
GPU-hours = FLOPs / (peak × MFU × 3600)
Pipeline bubble ≈ (p−1)/(m+p−1)
```

### Alignment

```
Bradley–Terry: P(y_w ≻ y_l) = σ(r_w − r_l)
RM loss:       −log σ(r_w − r_l)
PPO clip:      min(rA, clip(r,1−ε,1+ε)A)
GAE:           δ_t = r_t + γV(s_{t+1}) − V(s_t)
               A_t = Σ(γλ)^k δ_{t+k}
DPO loss:      −log σ(β[(log π(y_w)/π_ref(y_w))
                        −(log π(y_l)/π_ref(y_l))])
```

### Betting

```
Implied prob = 1/o
Vig-free p_i = (1/o_i)/Σ_j(1/o_j)
EV           = p·o − 1
Kelly f*     = (p·o − 1)/(o − 1)
```

### Scaling and cost

```
Loss ≈ aN^{−α}
Chinchilla: ~20 tokens per parameter
Cost = GPU-hours × price per GPU-hour
```

---

## Appendix C — Cheat sheets

### NumPy

```python
import numpy as np

# Creation
np.array([1,2,3])
np.zeros((2,3)); np.ones((2,3)); np.full((2,3), 7)
np.eye(3); np.arange(0,10,2); np.linspace(0,1,5)
np.random.default_rng(42).normal(0,1,(2,3))

# Attributes
a.shape; a.ndim; a.size; a.dtype; a.itemsize

# Reshape / transpose
a.reshape(3,4); a.reshape(-1,1); a.T
np.expand_dims(a,0); np.squeeze(a)
np.vstack([a,b]); np.hstack([a,b]); np.column_stack([a,b])
np.concatenate([a,b],axis=0)

# Indexing
a[0]; a[-1]; a[2:5]; a[::2]
a[a>5]; a[[1,3,5]]
b[0:2,1:3]

# Aggregation
a.sum(); a.sum(axis=0); a.sum(axis=1)
a.mean(); a.std(); a.min(); a.max()
a.argmax(); a.argmin()
np.median(a); np.percentile(a,[25,50,75])

# Linear algebra
A @ B; A.T; np.linalg.inv(A); np.linalg.solve(A,b)
np.linalg.det(A); np.linalg.eig(A); np.linalg.svd(A)
np.linalg.norm(b); np.linalg.matrix_rank(A)

# Elementwise
np.exp(a); np.log(a); np.sqrt(a); np.abs(a)
np.where(cond, x, y); np.clip(a, 0, 1)

# Random
rng = np.random.default_rng(42)
rng.random((2,3)); rng.normal(0,1,100)
rng.integers(0,10,5); rng.choice([1,2,3], size=5, p=[.2,.5,.3])
rng.shuffle(a)
```

### Pandas

```python
import pandas as pd

# Load / save
df = pd.read_csv("f.csv")
df = pd.read_csv("f.csv", usecols=["a","b"])
df.to_csv("out.csv", index=False)
pd.read_excel("f.xlsx"); df.to_parquet("f.parquet")

# Inspect
df.head(); df.tail(); df.shape; df.columns; df.dtypes
df.info(); df.describe(); df.describe(include="object")
df.isna().sum(); df.nunique(); df["col"].value_counts()

# Select
df["col"]; df[["a","b"]]
df.loc[0,"col"]; df.loc[df["a"]>1, ["b"]]
df.iloc[0,1]; df.iloc[0:2, 0:3]
df.at[0,"col"]; df.iat[0,1]

# Filter
df[df["a"] > 1]
df[(df["a"]>1) & (df["b"]=="x")]
df[df["a"].isin([1,2])]
df.query("a > 1 and b == 'x'")

# Missing
df.isna(); df.dropna(); df.dropna(subset=["a"])
df.fillna(0); df["a"].fillna(df["a"].median())
df.ffill(); df.bfill(); df.interpolate()

# Transform columns
df["c"] = df["a"] + df["b"]
df["c"] = df["a"].astype("category")
df["c"] = pd.to_numeric(df["a"], errors="coerce")
df["c"] = pd.to_datetime(df["a"], errors="coerce")
df["c"] = df["a"].apply(lambda x: x*2)

# Sort / rank
df.sort_values("a", ascending=False)
df.sort_values(["a","b"], ascending=[True,False])
df["r"] = df["a"].rank(ascending=False, method="dense")

# Group
df.groupby("g")["a"].mean()
df.groupby("g").agg(avg=("a","mean"), n=("b","count"))
df.groupby(["g","h"])["a"].sum()
df.groupby("g")["a"].transform("mean")
df.groupby("g").filter(lambda x: len(x) > 1)

# Merge / concat
df.merge(other, on="id", how="left")
df.merge(other, left_on="a", right_on="b", how="inner")
pd.concat([df1, df2], axis=0, ignore_index=True)
pd.concat([df1, df2], axis=1)

# Reshape
df.pivot_table(index="g", columns="h", values="a", aggfunc="mean")
df.pivot(index="d", columns="p", values="s")
df.melt(id_vars=["id"], value_vars=["a","b"],
        var_name="var", value_name="val")

# Time series
df["date"] = pd.to_datetime(df["date"])
df.set_index("date", inplace=True)
df.resample("M")["s"].sum()
df.rolling(7)["s"].mean()
df.shift(1); df.pct_change()

# Misc
df.duplicated().sum(); df.drop_duplicates()
df.sample(5, random_state=42)
df.memory_usage(deep=True)
df["c"] = pd.cut(df["a"], bins=[0,18,60,100], labels=["y","a","s"])
df["c"] = pd.qcut(df["a"], q=4, labels=["Q1","Q2","Q3","Q4"])
```

### Scikit-learn

```python
# Split
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, TimeSeriesSplit)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Preprocessing
from sklearn.preprocessing import (StandardScaler, MinMaxScaler,
                                   RobustScaler, OneHotEncoder,
                                   OrdinalEncoder, LabelEncoder,
                                   PolynomialFeatures)
from sklearn.impute import SimpleImputer, KNNImputer

# Pipelines
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer

preprocess = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
pipe = Pipeline([("prep", preprocess), ("clf", RandomForestClassifier())])

# Models
from sklearn.linear_model import (LinearRegression, Ridge, Lasso,
                                  ElasticNet, LogisticRegression)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor,
                              AdaBoostClassifier, VotingClassifier, StackingClassifier)
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# Metrics — classification
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve, average_precision_score,
                             log_loss, brier_score_loss)

# Metrics — regression
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, mean_absolute_percentage_error)

# Metrics — clustering
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

# Calibration and inspection
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance

# Tuning
search = GridSearchCV(pipe, {"clf__n_estimators":[200,400]},
                      cv=StratifiedKFold(5), scoring="f1_weighted", n_jobs=-1)
search.fit(X_train, y_train)
search.best_params_; search.best_score_; search.best_estimator_

# Persist
import joblib
joblib.dump(pipe, "model.joblib")
pipe = joblib.load("model.joblib")
```

### PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Tensors
x = torch.tensor([[1.,2.],[3.,4.]])
x.shape; x.dtype; x.device
x.to("cuda"); x.float(); x.reshape(4); x.T
x @ x.T; x.sum(dim=0); x.mean()

# Autograd
w = torch.randn(3, requires_grad=True)
loss = (w**2).sum()
loss.backward()
w.grad

# Module
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 3),
        )
    def forward(self, x):
        return self.net(x)

# Dataset / loader
from torch.utils.data import Dataset, DataLoader
loader = DataLoader(ds, batch_size=64, shuffle=True,
                    num_workers=4, pin_memory=True)

# Train loop
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Net().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
crit = nn.CrossEntropyLoss()

for xb, yb in loader:
    xb, yb = xb.to(device), yb.to(device)
    opt.zero_grad(set_to_none=True)
    loss = crit(model(xb), yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

# Eval
model.eval()
with torch.no_grad():
    preds = model(xb).argmax(1)

# Save / load
torch.save(model.state_dict(), "m.pt")
model.load_state_dict(torch.load("m.pt", map_location=device))

# Mixed precision
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
with autocast(dtype=torch.bfloat16):
    loss = crit(model(xb), yb)
scaler.scale(loss).backward()
scaler.step(opt); scaler.update()

# SDPA
F.scaled_dot_product_attention(q, k, v, is_causal=True)

# DDP
from torch.nn.parallel import DistributedDataParallel as DDP
model = DDP(model, device_ids=[local_rank])
```

---

## Appendix D — Project ideas

Projects are grouped by the skill they prove. Each entry states the question, the build, and the evidence of competence.

### Foundations

**D1. PCA and SVD from scratch**
- *Question:* how much variance do the top components capture, and do NumPy and scikit-learn agree?
- *Build:* centre data, compute covariance, eigen-decompose, compare with SVD; reconstruct rank-k approximations; plot explained variance.
- *Proves:* linear algebra, numerical care, derivation ability.

**D2. Backprop by hand**
- *Question:* can I derive and implement gradients that match autograd?
- *Build:* 2-layer MLP in NumPy; numerical gradient check; train on a small dataset.
- *Proves:* calculus, debugging, understanding of autograd.

**D3. Statistical experiment analysis**
- *Question:* is the observed lift real, and how large is it?
- *Build:* power analysis, sample-size calculation, A/B test with CI and effect size; simulate under the null to check false-positive rate.
- *Proves:* statistics, rigour, communication.

### Classical ML

**D4. End-to-end tabular pipeline**
- *Question:* which model wins on a real dataset, and why?
- *Build:* EDA, leakage-safe preprocessing, CV, tuning for logistic regression, random forest, XGBoost; error analysis.
- *Proves:* the exact skills the 40-mark exam tests.

**D5. Imbalanced classification**
- *Question:* how do class weights, SMOTE, and threshold tuning compare?
- *Build:* PR curves, cost-sensitive evaluation, calibration plots.
- *Proves:* metric judgement, not just model fitting.

**D6. Customer segmentation**
- *Question:* what natural groups exist, and are they actionable?
- *Build:* scaling, k-means vs hierarchical vs DBSCAN, silhouette analysis, PCA visualisation, business interpretation.
- *Proves:* unsupervised learning and communication.

**D7. Time-series forecasting**
- *Question:* can I beat a naive seasonal baseline?
- *Build:* lag features, rolling statistics, `TimeSeriesSplit`, compare linear regression, gradient boosting, and a seasonal baseline.
- *Proves:* temporal validation and leakage awareness.

### NLP

**D8. Text classifier from TF-IDF to Transformer**
- *Question:* how much does a transformer buy over TF-IDF on this dataset?
- *Build:* TF-IDF + logistic regression baseline, then fine-tune a small transformer; compare macro F1 and cost.
- *Proves:* baselines, cost-awareness, modern NLP.

**D9. Aspect-based sentiment**
- *Question:* which product aspects drive sentiment?
- *Build:* extract aspects, classify sentiment per aspect, visualise trends.
- *Proves:* nuanced NLP beyond document-level labels.

**D10. Rasa support bot**
- *Question:* can a small bot handle the top intents with a custom action?
- *Build:* NLU training data, stories, rules, custom action calling an API, evaluation of intent accuracy.
- *Proves:* the Rasa topic in the syllabus.

### Deep learning and Transformers

**D11. CIFAR-10 CNN**
- *Question:* how far can a small CNN get with augmentation and a good schedule?
- *Build:* residual blocks, OneCycle LR, label smoothing, test-time augmentation.
- *Proves:* training discipline and empirical iteration.

**D12. GPT from scratch**
- *Question:* can I implement and train a decoder-only Transformer with no Hugging Face?
- *Build:* tokenizer, attention, blocks, training loop, sampling; ablate position encoding and depth.
- *Proves:* the central `Roadmap.md` requirement.

**D13. LoRA fine-tuning**
- *Question:* how close is a LoRA adapter to full fine-tuning at a fraction of the cost?
- *Build:* fine-tune a small model on an instruction dataset; compare loss, task accuracy, trainable parameters, memory.
- *Proves:* parameter-efficient fine-tuning.

**D14. Inference optimisation**
- *Question:* how much faster is vLLM with continuous batching and prefix caching?
- *Build:* benchmark TTFT, TPOT, throughput; compare naive HF generation vs vLLM; add quantization.
- *Proves:* systems + ML.

### MLOps

**D15. Deployed model with monitoring**
- *Question:* can the model be served, observed, and rolled back?
- *Build:* FastAPI + Docker + Kubernetes, health checks, Prometheus metrics, drift report, canary deploy.
- *Proves:* production readiness.

**D16. Reproducible training pipeline**
- *Question:* can someone else reproduce my result from a commit hash?
- *Build:* DVC data versioning, pinned environment, config files, seeds, experiment tracking, CI.
- *Proves:* engineering discipline.

### Research

**D17. Paper reproduction**
- *Question:* does the claimed effect hold at reduced scale?
- *Build:* pick LoRA, DPO, or FlashAttention; reimplement, match a baseline, run ≥3 seeds, report deviations.
- *Proves:* research rigour.

**D18. Induction heads**
- *Question:* which heads implement in-context copying in GPT-2?
- *Build:* repeated-sequence task, attention inspection, ablation, patching.
- *Proves:* mechanistic interpretability.

**D19. Reward model + DPO**
- *Question:* can preference optimisation change behaviour without RL?
- *Build:* collect or use a preference dataset, train a reward model, run DPO, evaluate with a held-out judge.
- *Proves:* alignment fundamentals.

**D20. Open-source contribution**
- *Question:* can I land a reviewed change in a real project?
- *Build:* start with docs/tests, then a small feature or performance fix in vLLM, Transformers, or a serving framework.
- *Proves:* collaboration and code quality.

### How to present any project

```markdown
# Title
One-line question.

## Result
- Metric: X vs baseline Y
- Compute: Z GPU-hours / $W
- Key finding: ...

## Method
3–5 bullets.

## Reproduce
commands.

## What didn't work
honest list.

## Limitations
honest list.
```

**What separates strong from weak portfolios:** a clear question, a real baseline, measured results with uncertainty, reproducibility, and honest limitations. Three such projects beat twenty tutorial notebooks.

---

## Appendix E — Source resource list

This book is a self-contained expansion of four files. The table maps each source to the parts that cover it.

### Source files

| File | Original content | Covered in |
|------|------------------|------------|
| `Roadmap.md` | OpenAI/Anthropic 12-month first-principles roadmap: math, Transformer from scratch, distributed training, FlashAttention, RLHF, interpretability, research | Parts 1, 7, 9, 10, 11 |
| `module0001-0001.md` | ML course list, 40-mark exam pattern, hands-on topics, MCQs, Azure ML, YouTube channels | Parts 2, 3, 4, 5, 8, 13 |
| `module0002-0001.md` | Cricket betting XGBoost case with odds and EV | Part 12 |
| `module0002-0002.md` | 19 basic ML Q&A with pandas/sklearn code | Parts 2, 4, 13 |
| `genai-engineering-interview-roadmap.md` | GenAI interview roadmap (companion volume) | `GenAI-Engineering-Learning-Book.md` |

### What each source asked for, and where it is answered

**`Roadmap.md`**

| Roadmap item | Answer location |
|--------------|-----------------|
| Linear algebra (SVD, eigenvalues) | 1.3–1.4 |
| Calculus and chain rule for backprop | 1.5–1.6 |
| Transformer from scratch in pure PyTorch | 7.7 |
| Python async and memory management | 2.11, 8.4 |
| Data parallelism (DDP) | 9.2 |
| Pipeline parallelism | 9.4 |
| FlashAttention | 9.10 |
| FP8 / INT8 quantization | 9.11 |
| Kubernetes GPU clusters | 8.8, 9.12 |
| RLHF and Constitutional AI | 10.2, 10.6 |
| Mechanistic interpretability | 10.8–10.10 |
| Paper reproduction and open source | 11.2, 11.6 |

**`module0001-0001.md`**

| Syllabus item | Answer location |
|---------------|-----------------|
| NumPy, pandas | Part 2 |
| Matplotlib, Seaborn | 2.6–2.7 |
| scikit-learn | 4.1, 4.16, Appendix C |
| Statistics foundations | Part 3 |
| Hypothesis testing, chi-square, ANOVA | 3.3–3.4 |
| Apriori | 3.8 |
| NLP libraries | Part 5 |
| NLTK tokenization, stemming | 5.2–5.3 |
| Rasa | 5.9 |
| Deep learning | Part 6 |
| Azure ML | 8.6 |
| MCQs | 5.11, 13.4 |
| 40-mark exam pattern | 13.1 |
| Hands-on data analysis and visualization | 2.8, 13.3 |

**`module0002-0001.md`**

| Case-study element | Answer location |
|--------------------|-----------------|
| Data collection and merge | 12.2 |
| XGBoost model | 12.4 |
| K-Fold cross-validation | 12.5, 12.6 |
| Implied odds | 12.3 |
| Expected value | 12.3 |
| Betting strategy | 12.6 |
| Profit calculation | 12.7 |
| JavaScript request | 12.9 |
| Critique and ethics | 12.5, 12.10 |

**`module0002-0002.md`**

| Question | Answer location |
|----------|-----------------|
| Q1 target counts | 4.16 |
| Q2 null values | 2.4, 4.16 |
| Q3 scatter plot | 2.6, 4.16 |
| Q4 discretization | 2.9, 4.16 |
| Q5 preprocessing | 2.9, 4.16 |
| Q6 train-test split | 4.16 |
| Q7 logistic regression | 4.3, 4.16 |
| Q8 random forest | 4.9, 4.16 |
| Q9 gradient boosting | 4.9, 4.16 |
| Q10 best model | 4.16 |
| Q11 retrain | 4.16 |
| Q12–Q17 confusion-matrix metrics | 4.13, 4.16 |
| Q18 regression with weighted F1 | 4.16 |
| Q19 sample dataset | 4.16 |

### Recommended external references

These are optional. This book covers the material; the references are for depth and for following the field.

#### Mathematics

- 3Blue1Brown, *Essence of Linear Algebra* and *Essence of Calculus* (video).
- Gilbert Strang, *Linear Algebra and Its Applications*.
- Deisenroth, Faisal, Ong, *Mathematics for Machine Learning* (free PDF).
- Boyd & Vandenberghe, *Convex Optimization*.

#### Statistics

- Wasserman, *All of Statistics*.
- Casella & Berger, *Statistical Inference*.
- Kohavi, Tang, Xu, *Trustworthy Online Controlled Experiments*.

#### Machine learning

- Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning* (free PDF).
- Bishop, *Pattern Recognition and Machine Learning*.
- Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*.
- scikit-learn user guide.

#### Deep learning

- Goodfellow, Bengio, Courville, *Deep Learning* (free HTML).
- Prince, *Understanding Deep Learning* (free PDF).
- PyTorch tutorials and documentation.
- Karpathy, *Neural Networks: Zero to Hero* (video series).

#### Transformers and LLMs

- Vaswani et al., *Attention Is All You Need* (2017).
- Radford et al., GPT-2 and GPT-3 papers.
- Kaplan et al., *Scaling Laws for Neural Language Models*.
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla).
- Touvron et al., LLaMA and LLaMA 2.
- Dao et al., *FlashAttention* and *FlashAttention-2*.
- Kwon et al., *PagedAttention* / vLLM.
- Hu et al., *LoRA*; Dettmers et al., *QLoRA*.

#### Alignment and interpretability

- Ouyang et al., *InstructGPT*.
- Christiano et al., *Deep RL from Human Preferences*.
- Rafailov et al., *Direct Preference Optimization*.
- Bai et al., *Constitutional AI*.
- Elhage et al., *A Mathematical Framework for Transformer Circuits*.
- Olsson et al., *In-context Learning and Induction Heads*.
- Elhage et al., *Toy Models of Superposition*.
- Bricken et al., *Towards Monosemanticity*; Templeton et al., *Scaling Monosemanticity*.
- Nanda, *TransformerLens* documentation and tutorials.

#### Distributed training

- Shoeybi et al., *Megatron-LM*.
- Rajbhandari et al., *ZeRO*.
- Huang et al., *GPipe*.
- PyTorch FSDP documentation.
- NVIDIA NCCL documentation.

#### MLOps and cloud

- Azure Machine Learning documentation.
- Google, *Rules of Machine Learning*.
- Sculley et al., *Hidden Technical Debt in Machine Learning Systems*.
- Breck et al., *The ML Test Score*.

#### Practice

- Kaggle competitions and notebooks.
- Papers with Code.
- LeetCode / NeetCode for coding interviews.
- The companion volume `GenAI-Engineering-Learning-Book.md` for RAG, agents, MCP, and LLMOps.

### A note on using these sources

The four source files are notes and prompts, not a validated curriculum. This book corrected their methodological errors (especially in the cricket case), expanded their abbreviations, and supplied the missing derivations, code, and evaluation discipline. Where a source made a claim that is not generally true — for example that cross-validation proves betting profitability, or that a regression model should be scored with weighted F1 — this book says so explicitly.

### Final checklist

Before you consider the material learned, you should be able to:

- [ ] Derive PCA from the covariance matrix and from the SVD.
- [ ] Derive and implement backprop for a 2-layer network.
- [ ] Build a leakage-free scikit-learn pipeline with `ColumnTransformer`.
- [ ] Compute and interpret precision, recall, F1, FPR, FNR, ROC-AUC, PR-AUC.
- [ ] Design and analyse an A/B test with a power calculation.
- [ ] Explain stemming vs lemmatization and build a TF-IDF classifier.
- [ ] Implement scaled dot-product attention and a full GPT block.
- [ ] Train with DDP and explain ZeRO/FSDP, mixed precision, and FlashAttention.
- [ ] Explain RLHF, reward modelling, PPO, DPO, and Constitutional AI.
- [ ] Read a paper with the three-pass method and reproduce a small result.
- [ ] Deploy a model with Docker, Kubernetes, monitoring, and a rollback plan.
- [ ] Critique a leaky ML pipeline and state the correct evaluation.

If you can do all twelve, you have covered everything the source files asked for — and considerably more.

*End of book.*
