# Chapter 1 — The Machine Learning Landscape

---

## Types of ML Systems

ML systems can be classified along three independent axes. These criteria are not mutually exclusive — a system can combine them in any way.

---

### 1. Supervision During Training

#### Supervised Learning
- Training data includes **labels** (desired output values)
- The algorithm learns to map inputs to outputs
- Two primary tasks:
  - **Classification** — predicting a discrete category (e.g., spam vs ham)
  - **Regression** — predicting a continuous numeric value (e.g., price)
- Common algorithms: k-Nearest Neighbors, Linear Regression, Logistic Regression, SVMs, Decision Trees, Random Forests, Neural Networks

#### Unsupervised Learning
- Training data has **no labels** — the system learns structure on its own
- Key tasks:
  - **Clustering** — grouping similar instances (k-Means, HCA, Expectation Maximization)
  - **Dimensionality Reduction** — simplifying data while retaining information (PCA, Kernel PCA, LLE, t-SNE)
  - **Anomaly Detection** — identifying unusual instances
  - **Association Rule Learning** — discovering relationships between attributes (Apriori, Eclat)
- Dimensionality reduction before feeding data to another ML algorithm can improve speed and performance

#### Semisupervised Learning
- Uses **mostly unlabeled data with a small amount of labeled data**
- Most algorithms are combinations of supervised and unsupervised methods
- Example: deep belief networks (DBNs) — pretrained unsupervised (RBMs), then fine-tuned supervised

#### Reinforcement Learning
- A learning system called an **agent** observes the environment, takes actions, and receives **rewards or penalties**
- The agent learns the optimal **policy** — the strategy that maximizes cumulative reward over time
- No labeled data — feedback comes purely from interaction with the environment

---

### 2. Learning Incrementally (Batch vs Online)

#### Batch Learning
- Trained on the **entire dataset at once** — called offline learning
- Cannot learn incrementally from new data
- To incorporate new data: retrain from scratch on the full dataset
- Drawbacks: computationally expensive, slow to adapt, impractical when data is huge or a system has limited resources

#### Online Learning
- Trained **incrementally** — data is fed sequentially, individually or in mini-batches
- Each learning step is fast and cheap
- Suitable for: continuous data streams, limited memory, rapidly changing environments
- **Out-of-core learning**: using online learning to train on datasets that don't fit in memory — data is loaded in parts, processed, then discarded
- **Learning rate**: controls how fast the system adapts to new data
  - High learning rate → fast adaptation, quickly forgets old data
  - Low learning rate → more inertia, less sensitive to noise
- Risk: performance degrades if bad/noisy data is fed — requires monitoring

---

### 3. How Generalization Works (Instance-Based vs Model-Based)

#### Instance-Based Learning
- The system **memorizes training examples** and generalizes using a **similarity measure**
- No explicit model is built — new instances are compared directly to stored ones
- Simple but can be slow at prediction time for large datasets

#### Model-Based Learning
- Builds a **model** from training data and uses it to make predictions
- Involves:
  1. **Model selection** — choosing the type of model (e.g., linear)
  2. **Training** — finding parameter values that minimize a cost function
  3. **Inference** — applying the trained model to new instances
- Requires defining a performance measure: a **utility function** (higher = better) or a **cost function** (lower = better)

---

## Main Challenges of Machine Learning

Two root causes of failure: **bad data** and **bad algorithms**.

### Bad Data

**Insufficient Quantity of Training Data**
- Most ML algorithms need large amounts of data to work properly
- Even simple problems require thousands of examples; complex ones may need millions
- Data quantity can matter more than algorithm choice for complex problems

**Nonrepresentative Training Data**
- Training data must be representative of the cases the model will generalize to
- **Sampling noise** — small samples may not represent the population by chance
- **Sampling bias** — even large samples can be nonrepresentative if the sampling method is flawed

**Poor-Quality Data**
- Errors, outliers, and noise make it harder for the system to detect patterns
- Data cleaning strategies:
  - Discard or fix outliers
  - Handle missing features: ignore the attribute, ignore affected instances, fill in missing values (e.g., with median), or train separate models

**Irrelevant Features**
- "Garbage in, garbage out" — too many irrelevant features degrade performance
- **Feature engineering** involves:
  - **Feature selection** — picking the most useful existing features
  - **Feature extraction** — combining features to create more useful ones (dimensionality reduction)
  - Creating new features by gathering new data

### Bad Algorithms

**Overfitting**
- Model performs well on training data but **fails to generalize** to new instances
- Happens when the model is too complex relative to the size and noisiness of the data
- The model detects patterns in noise rather than true signal
- Solutions:
  1. Simplify the model — fewer parameters, fewer attributes, or apply **regularization**
  2. Gather more training data
  3. Reduce noise in training data (fix errors, remove outliers)
- **Regularization**: constraining the model to reduce complexity and overfitting risk
- **Hyperparameter**: a parameter of the learning algorithm (not the model) — set before training, not learned. Controls the degree of regularization

**Underfitting**
- Model is too simple to capture the underlying structure of the data
- High error on both training data and new instances
- Solutions:
  1. Select a more powerful model with more parameters
  2. Feed better features (feature engineering)
  3. Reduce regularization constraints

---

## Testing and Validation

### Train/Test Split
- Data is split into a **training set** and a **test set**
- The model is trained on the training set and evaluated on the test set
- **Generalization error** (out-of-sample error): the error rate on the test set — estimates how well the model performs on unseen data
- Common split: 80% training / 20% test
- Low training error + high generalization error → overfitting

### Validation Set
- Used to **tune hyperparameters** and **compare models** without touching the test set
- Tuning hyperparameters directly on the test set causes the model to overfit the test set — it will perform worse on truly new data
- Workflow:
  1. Train multiple models with various hyperparameters on the **training set**
  2. Select the best model using the **validation set**
  3. Evaluate the final model once on the **test set**

### Cross-Validation
- Technique to avoid "wasting" training data on a validation set
- The training set is split into complementary subsets (folds)
- Each model is trained on a different combination of folds and validated on the remaining ones
- Results are averaged across folds for a reliable performance estimate
- After selecting model type and hyperparameters, final model is trained on the full training set and evaluated on the test set

### No Free Lunch (NFL) Theorem
- No single ML model is universally best for all problems
- Without assumptions about the data, there is no reason to prefer one model over another
- In practice: make reasonable assumptions about the data and evaluate a small set of suitable models
- For simple tasks: try linear models with various regularization levels
- For complex tasks: evaluate various neural network architectures