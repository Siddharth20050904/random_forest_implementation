# Decision Tree Classifier from Scratch

This project implements a simple **Decision Tree Classifier** in Python using **NumPy**.  
The implementation builds the tree recursively based on **information gain** using **entropy** as the splitting criterion.  
It supports both **numerical** and **categorical** features.

## 🧩 How the Algorithm Works

The decision tree is built recursively:
- At each node, the algorithm evaluates all possible splits for each feature.
- It calculates **entropy** for the current node and for each possible split.
- **Information gain** is computed as the reduction in entropy after a split.
- The split with the highest information gain is chosen.
- This process repeats for each child node until all samples are pure or another stopping criterion is met.

**Entropy formula:**

$$
\text{Entropy}(S) = -\sum_{i=1}^{c} p_i \log_2 p_i
$$
where $p_i$ is the proportion of class $i$ in set $S$.

**Information Gain:**

$$
IG(S, A) = \text{Entropy}(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} \text{Entropy}(S_v)
$$
where $A$ is the feature, and $S_v$ is the subset for value $v$.

## 📂 Project Structure

```
├── buildTree.py       # Core decision tree implementation
├── model.ipynb        # Jupyter notebook for training & testing
├── train.csv          # Sample dataset
└── README.md          # Project documentation
```

## 🚀 Features
- Builds a decision tree from scratch without scikit-learn.
- Supports both numerical and categorical features.
- Uses **entropy** and **information gain** for splitting.
- Predicts output for unseen data points.

## 🏗️ Main Classes & Functions

- `Tree`: Main class to build and manage the decision tree.
  - `fit(X, y)`: Trains the tree on features `X` and labels `y`.
  - `root`: The root node of the tree, which can be used for prediction.
- `Node`: Represents a node in the tree (internal or leaf).
  - `predict(sample)`: Predicts the class for a single data point.

The implementation is in `buildTree.py`.

## 📦 Requirements

Install dependencies with:
```bash
pip install numpy pandas
```

## 🛠 Usage

### 1️⃣ Load and Train the Model
Example:
```python
import pandas as pd
import numpy as np
from buildTree import Tree

# Load dataset
df = pd.read_csv("train.csv")

# Separate features and target
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Create and train the tree
tree = Tree()
tree.fit(X, y)
```

### 2️⃣ Make Predictions
```python
sample = X[0]  # Example input
prediction = tree.root.predict(sample)
print("Predicted:", prediction)
```


### 🖨️ Example Output
```
Predicted: 1
Accuracy: 0.81
```

## ⚙️ Customization
- You can modify the tree to set a maximum depth, minimum samples per leaf, or add pruning (not included by default).
- To handle missing values, preprocess your data before fitting.
- Categorical features are supported natively; ensure your data is properly encoded if needed.

## 🚦 Performance & Limitations
- This implementation is for educational purposes and may not be optimized for large datasets.
- No pruning or regularization is included, so the tree may overfit on small datasets.
- For production use or large datasets, consider using libraries like scikit-learn.
```

## 📊 Example Dataset Format (`train.csv`)
| Name                                   | Age | Target |
|----------------------------------------|-----|--------|
| Braund, Mr. Owen Harris                | 22  | 0      |
| Cumings, Mrs. John Bradley (Florence Briggs Thayer) | 38  | 1      |

- **Features** can be integers or strings (categorical).
- **Target** should be a single column of class labels.

## 📓 Running the Notebook
To run the `model.ipynb` example:
```bash
jupyter notebook model.ipynb
```

## 🧠 What I Learned
- How to preprocess datasets for machine learning models.
- How to **qualitize** (convert categorical/numerical data into meaningful categories) certain features.
- The step-by-step process of implementing a **Decision Tree** from scratch.
- Understanding how decision trees work internally and how they split data using **entropy** and **information gain**.
- How to extend the decision tree concept to implement a **Random Forest** algorithm.

## 📜 License
This project is open-source and free to use.
