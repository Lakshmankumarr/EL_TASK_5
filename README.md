# Task 5: Decision Trees and Random Forests

**Elevate Labs — AI & ML Internship**

## Objective
Learn and implement tree-based models (`DecisionTreeClassifier` and `RandomForestClassifier`) on the Heart Disease dataset, visualize the decision tree, analyze overfitting by controlling tree depth, compare model accuracy, interpret feature importances, and evaluate with 5-fold cross-validation.

## Tools & Libraries
- **Python 3**
- **Scikit-learn** (`DecisionTreeClassifier`, `RandomForestClassifier`, `cross_val_score`, `export_graphviz`, `plot_tree`)
- **Graphviz** (DOT export in `outputs/decision_tree.dot`)
- **Pandas, NumPy & Matplotlib** — Data inspection, metrics, and visualizations

## Repository Structure
```
EL_TASK_5/
├── data/
│   └── heart.csv
├── outputs/
│   ├── decision_tree.dot
│   ├── model_comparison.csv
│   ├── cross_validation_results.csv
│   └── feature_importances.csv
├── screenshots/
│   ├── decision_tree_viz.png
│   ├── overfitting_depth_curve.png
│   ├── model_comparison.png
│   ├── feature_importances.png
│   └── cross_validation_scores.png
├── src/
│   └── decision_tree_random_forest.py
├── requirements.txt
└── README.md
```

## Key Findings & Results

### 1. Dataset Overview (`data/heart.csv`)
- **Shape:** `1,025` rows × `14` columns (`0` missing values).
- **Target balance:** `526` Disease (`1`) vs. `499` No Disease (`0`).
- **Data quality note:** The raw file contains **`723` duplicate rows** (common in the Kaggle Heart Disease dataset), which causes identical patient records to appear in both training and test/CV splits—explaining why unconstrained deep trees and the Random Forest achieve near-100% validation accuracy.

### 2. Decision Tree Visualization & Depth Control
- Visualized a pruned tree (`max_depth = 3`, Test Accuracy = `78.05%`) both as `screenshots/decision_tree_viz.png` and as a Graphviz DOT file (`outputs/decision_tree.dot`).
- The root split is on **`cp <= 0.50`** (chest pain type), followed by **`ca`** (number of major vessels) and **`thal`** (thalassemia status).

![Decision Tree Visualization](screenshots/decision_tree_viz.png)

### 3. Overfitting Analysis & Model Comparison

| Model | Train Accuracy | Test Accuracy | 5-Fold CV Mean ± Std |
| :--- | :---: | :---: | :---: |
| **Decision Tree (Unlimited, depth=10)** | `100.00%` | `98.54%` | `99.71% ± 0.59%` |
| **Decision Tree (`max_depth=5`)** | `92.93%` | `84.39%` | `89.76% ± 3.15%` |
| **Random Forest (100 trees)** | `100.00%` | `98.54%` | `99.71% ± 0.59%` |

![Overfitting Depth Curve](screenshots/overfitting_depth_curve.png)
![Model Comparison](screenshots/model_comparison.png)

### 4. Random Forest Feature Importances
The top 5 clinical predictors driving heart disease classification are:
1. **`ca`** (`0.1338`) — Number of major vessels colored by fluoroscopy
2. **`cp`** (`0.1306`) — Chest pain type
3. **`oldpeak`** (`0.1225`) — ST depression induced by exercise relative to rest
4. **`thal`** (`0.1157`) — Thalassemia test result
5. **`thalach`** (`0.1150`) — Maximum heart rate achieved

![Feature Importances](screenshots/feature_importances.png)

### 5. 5-Fold Cross-Validation
![Cross-Validation Scores](screenshots/cross_validation_scores.png)

## How to Run
```bash
pip install -r requirements.txt
python src/decision_tree_random_forest.py
```

---

## Interview Questions & Answers

1. **How does a decision tree work?**
   - It recursively splits the dataset into subsets based on feature thresholds that maximize node purity (minimizing Gini impurity or entropy), stopping when a max depth, minimum sample count, or pure leaf is reached.

2. **What is entropy and information gain?**
   - **Entropy** measures impurity/disorder in a node ($-\sum p_i \log_2 p_i$). **Information Gain** is the reduction in entropy achieved by splitting on a particular feature ($H_{\text{parent}} - \sum \frac{n_k}{n} H_k$).

3. **How is random forest better than a single tree?**
   - A single deep tree has high variance and overfits easily. A **Random Forest** averages predictions across many decorrelated trees trained on bootstrapped subsets and random feature subsets, significantly lowering variance and improving generalization.

4. **What is overfitting and how do you prevent it?**
   - Overfitting occurs when a model memorizes training noise and performs poorly on unseen data. In trees, prevent it by tuning `max_depth`, `min_samples_split`, `min_samples_leaf`, cost-complexity pruning (`ccp_alpha`), or using ensemble methods like Random Forests.

5. **What is bagging?**
   - **Bagging (Bootstrap Aggregating)** trains multiple base models independently on random subsets of training data sampled *with replacement* and aggregates their predictions (majority vote for classification, average for regression) to reduce variance.

6. **How do you visualize a decision tree?**
   - Use **`sklearn.tree.plot_tree()`** with Matplotlib for quick inline diagrams, or export a DOT file via **`sklearn.tree.export_graphviz()`** and render it with **Graphviz** (`dot -Tpng decision_tree.dot -o tree.png`).

7. **How do you interpret feature importance?**
   - Gini/MDI feature importance measures the normalized total reduction in impurity contributed by splits on each feature across all trees. Higher scores indicate stronger relative influence, though permutation importance is preferred when features have high cardinality or collinearity.

8. **What are the pros/cons of random forests?**
   - **Pros:** High accuracy, handles non-linearities and feature interactions well, requires no feature scaling, provides built-in feature importance, and resists overfitting better than single trees.
   - **Cons:** Slower inference and larger memory footprint than a single tree, less interpretable than a shallow tree, and does not extrapolate well beyond training ranges in regression.
