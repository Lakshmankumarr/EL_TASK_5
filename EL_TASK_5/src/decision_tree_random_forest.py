"""
Elevate Labs AI & ML Internship - Task 5: Decision Trees and Random Forests
Dataset: Heart Disease Dataset (data/heart.csv)
Tools: Scikit-learn, Graphviz, Pandas, NumPy, Matplotlib
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_graphviz, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "heart.csv")
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def main() -> None:
    # 1. Load & inspect dataset
    df = pd.read_csv(DATA_PATH)
    print("=" * 65)
    print("STEP 1: DATASET OVERVIEW")
    print("=" * 65)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("Target distribution:\n", df["target"].value_counts().sort_index().to_string())

    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    # 2. Train Decision Tree & visualize (max_depth=3 for readability)
    print("\n" + "=" * 65)
    print("STEP 2: DECISION TREE CLASSIFIER & VISUALIZATION")
    print("=" * 65)
    dt_viz = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt_viz.fit(X_train, y_train)
    viz_acc = accuracy_score(y_test, dt_viz.predict(X_test))
    print(f"Decision Tree (max_depth=3) Test Accuracy: {viz_acc:.4f}")

    # Matplotlib tree plot
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(
        dt_viz,
        feature_names=X.columns,
        class_names=["No Disease (0)", "Disease (1)"],
        filled=True,
        rounded=True,
        fontsize=8.5,
        ax=ax,
    )
    ax.set_title(
        f"Decision Tree Classifier Visualization (max_depth = 3 | Test Accuracy = {viz_acc*100:.2f}%)",
        fontweight="bold",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "decision_tree_viz.png"))
    plt.close()

    # Export Graphviz DOT file
    dot_path = os.path.join(OUTPUTS_DIR, "decision_tree.dot")
    export_graphviz(
        dt_viz,
        out_file=dot_path,
        feature_names=X.columns,
        class_names=["No Disease (0)", "Disease (1)"],
        filled=True,
        rounded=True,
        special_characters=True,
    )
    print(f"Exported Graphviz DOT file to: {dot_path}")

    # 3. Analyze overfitting & control tree depth
    print("\n" + "=" * 65)
    print("STEP 3: OVERFITTING ANALYSIS (TREE DEPTH 1 TO 15)")
    print("=" * 65)
    depths = list(range(1, 16))
    train_accs, test_accs = [], []
    for d in depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
        train_accs.append(accuracy_score(y_train, dt.predict(X_train)))
        test_accs.append(accuracy_score(y_test, dt.predict(X_test)))

    dt_unlim = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
    dt_pruned = DecisionTreeClassifier(max_depth=5, random_state=42).fit(X_train, y_train)
    print(
        f"Unlimited DT (depth={dt_unlim.get_depth()}): "
        f"Train={accuracy_score(y_train, dt_unlim.predict(X_train)):.4f}, "
        f"Test={accuracy_score(y_test, dt_unlim.predict(X_test)):.4f}"
    )
    print(
        f"Pruned DT (max_depth=5): "
        f"Train={accuracy_score(y_train, dt_pruned.predict(X_train)):.4f}, "
        f"Test={accuracy_score(y_test, dt_pruned.predict(X_test)):.4f}"
    )

    fig, ax = plt.subplots(figsize=(8.2, 5))
    ax.plot(depths, [a * 100 for a in train_accs], marker="o", linewidth=2.2, color="#4C72B0", label="Training Accuracy")
    ax.plot(depths, [a * 100 for a in test_accs], marker="s", linewidth=2.2, color="#C44E52", label="Test Accuracy")
    ax.axvline(5, color="#55A868", linestyle="--", linewidth=1.6, label="Controlled Depth (max_depth = 5)")
    ax.set_title("Decision Tree Overfitting Analysis: Accuracy vs. Max Depth", fontweight="bold")
    ax.set_xlabel("Max Tree Depth")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(depths)
    ax.set_ylim(62, 103)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "overfitting_depth_curve.png"))
    plt.close()

    # 4. Train Random Forest & compare accuracy
    print("\n" + "=" * 65)
    print("STEP 4: RANDOM FOREST CLASSIFIER & COMPARISON")
    print("=" * 65)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    print(
        f"Random Forest (100 trees): "
        f"Train={accuracy_score(y_train, rf.predict(X_train)):.4f}, "
        f"Test={accuracy_score(y_test, rf_pred):.4f}"
    )
    print("\nRandom Forest Classification Report:\n", classification_report(y_test, rf_pred))

    # 5. Feature Importances
    print("=" * 65)
    print("STEP 5: FEATURE IMPORTANCES")
    print("=" * 65)
    fi_df = (
        pd.DataFrame({"Feature": X.columns, "Importance": rf.feature_importances_})
        .sort_values("Importance", ascending=False)
        .round(4)
    )
    fi_df.to_csv(os.path.join(OUTPUTS_DIR, "feature_importances.csv"), index=False)
    print(fi_df.to_string(index=False))

    fi_plot = fi_df.sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.5))
    colors = ["#4C72B0" if i >= len(fi_plot) - 5 else "#8DA6CC" for i in range(len(fi_plot))]
    bars = ax.barh(fi_plot["Feature"], fi_plot["Importance"], color=colors)
    for bar, val in zip(bars, fi_plot["Importance"]):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)
    ax.set_title("Random Forest Feature Importances (Gini Importance)", fontweight="bold")
    ax.set_xlabel("Relative Importance Score")
    ax.set_xlim(0, fi_plot["Importance"].max() * 1.18)
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(SCREENSHOTS_DIR, "feature_importances.png"))
    plt.close()

    # 6. 5-Fold Cross-Validation
    print("\n" + "=" * 65)
    print("STEP 6: 5-FOLD CROSS-VALIDATION")
    print("=" * 65)
    cv_unlim = cross_val_score(DecisionTreeClassifier(random_state=42), X, y, cv=5, scoring="accuracy")
    cv_d5 = cross_val_score(DecisionTreeClassifier(max_depth=5, random_state=42), X, y, cv=5, scoring="accuracy")
    cv_rf = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=42), X, y, cv=5, scoring="accuracy")

    print(f"DT (Unlimited):   Mean={cv_unlim.mean():.4f} (+/- {cv_unlim.std():.4f})")
    print(f"DT (max_depth=5): Mean={cv_d5.mean():.4f} (+/- {cv_d5.std():.4f})")
    print(f"Random Forest:    Mean={cv_rf.mean():.4f} (+/- {cv_rf.std():.4f})")

    pd.DataFrame({
        "Fold": [1, 2, 3, 4, 5],
        "DT_Unlimited": np.round(cv_unlim, 4),
        "DT_Depth5": np.round(cv_d5, 4),
        "Random_Forest": np.round(cv_rf, 4),
    }).to_csv(os.path.join(OUTPUTS_DIR, "cross_validation_results.csv"), index=False)

    print("\nTASK 5 PIPELINE COMPLETE!")


if __name__ == "__main__":
    main()
