import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC

from reglog import LogisticRegressionGD


def plot_decision_boundary(ax, model, X, y, title, resolution=250):
    x1_min, x1_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    x2_min, x2_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx1, xx2 = np.meshgrid(
        np.linspace(x1_min, x1_max, resolution),
        np.linspace(x2_min, x2_max, resolution)
    )

    grid = np.c_[xx1.ravel(), xx2.ravel()]
    Z = model.predict(grid)
    Z = Z.reshape(xx1.shape)

    ax.contourf(xx1, xx2, Z, alpha=0.3)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=10, label="klasa 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=10, label="klasa 1")
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


X, y = make_moons(n_samples=10000, noise=0.25, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("Rozmiar X_train:", X_train.shape)
print("Rozmiar X_test :", X_test.shape)
print("-" * 50)


custom_lr = LogisticRegressionGD(eta=0.001, n_iter=1000, random_state=1)
custom_lr.fit(X_train, y_train)

custom_lr_acc = accuracy_score(y_test, custom_lr.predict(X_test))
print("Custom Logistic Regression:", custom_lr_acc)

print("\nPrzykładowe predict_proba dla 5 próbek:")
print(custom_lr.predict_proba(X_test[:5]))
print("-" * 50)


tree_gini = DecisionTreeClassifier(
    criterion="gini",
    max_depth=8,
    random_state=42
)

tree_entropy = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=8,
    random_state=42
)

tree_gini.fit(X_train, y_train)
tree_entropy.fit(X_train, y_train)

tree_gini_acc = accuracy_score(y_test, tree_gini.predict(X_test))
tree_entropy_acc = accuracy_score(y_test, tree_entropy.predict(X_test))

print("Tree Gini:", tree_gini_acc)
print("Tree Entropy:", tree_entropy_acc)
print("-" * 50)

depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
gini_scores = []
entropy_scores = []

for d in depths:
    t_gini = DecisionTreeClassifier(criterion="gini", max_depth=d, random_state=42)
    t_entropy = DecisionTreeClassifier(criterion="entropy", max_depth=d, random_state=42)

    t_gini.fit(X_train, y_train)
    t_entropy.fit(X_train, y_train)

    gini_scores.append(accuracy_score(y_test, t_gini.predict(X_test)))
    entropy_scores.append(accuracy_score(y_test, t_entropy.predict(X_test)))


n_trees = [5, 10, 20, 50, 100, 150, 200]
rf_scores = []

for n in n_trees:
    rf = RandomForestClassifier(
        n_estimators=n,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_scores.append(accuracy_score(y_test, rf.predict(X_test)))

rf_best = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf_best.fit(X_train, y_train)

rf_acc = accuracy_score(y_test, rf_best.predict(X_test))
print("Random Forest:", rf_acc)
print("-" * 50)


svm = SVC(
    kernel="rbf",
    probability=True,
    random_state=42
)
svm.fit(X_train, y_train)

svm_acc = accuracy_score(y_test, svm.predict(X_test))
print("SVM:", svm_acc)
print("-" * 50)


voting = VotingClassifier(
    estimators=[
        ("svm", SVC(kernel="rbf", probability=True, random_state=42)),
        ("lr", LogisticRegressionGD(eta=0.001, n_iter=1000, random_state=1)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ],
    voting="soft"
)

voting.fit(X_train, y_train)
voting_acc = accuracy_score(y_test, voting.predict(X_test))
print("Voting:", voting_acc)
print("-" * 50)


print("\nPORÓWNANIE MODELI")
print("=" * 50)
print(f"Custom Logistic Regression : {custom_lr_acc:.4f}")
print(f"Decision Tree (Gini)       : {tree_gini_acc:.4f}")
print(f"Decision Tree (Entropy)    : {tree_entropy_acc:.4f}")
print(f"Random Forest              : {rf_acc:.4f}")
print(f"SVM                        : {svm_acc:.4f}")
print(f"VotingClassifier           : {voting_acc:.4f}")


fig, axes = plt.subplots(2, 3, figsize=(16, 10))

plot_decision_boundary(axes[0, 0], custom_lr, X_test, y_test, "Custom Logistic Regression")
plot_decision_boundary(axes[0, 1], tree_gini, X_test, y_test, "Decision Tree - Gini")
plot_decision_boundary(axes[0, 2], tree_entropy, X_test, y_test, "Decision Tree - Entropy")
plot_decision_boundary(axes[1, 0], rf_best, X_test, y_test, "Random Forest")
plot_decision_boundary(axes[1, 1], svm, X_test, y_test, "SVM")
plot_decision_boundary(axes[1, 2], voting, X_test, y_test, "VotingClassifier")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right")
plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 6))
plt.plot(depths, gini_scores, marker="o", label="Gini")
plt.plot(depths, entropy_scores, marker="s", label="Entropy")
plt.title("Wpływ głębokości drzewa na accuracy")
plt.xlabel("max_depth")
plt.ylabel("accuracy")
plt.legend()
plt.grid(True)
plt.show()


plt.figure(figsize=(10, 6))
plt.plot(n_trees, rf_scores, marker="o")
plt.title("Wpływ liczby drzew w Random Forest na accuracy")
plt.xlabel("n_estimators")
plt.ylabel("accuracy")
plt.grid(True)
plt.show()


plt.figure(figsize=(10, 6))
plt.plot(range(1, len(custom_lr.cost_) + 1), custom_lr.cost_)
plt.title("Funkcja kosztu - własna regresja logistyczna")
plt.xlabel("epoka")
plt.ylabel("koszt")
plt.grid(True)
plt.show()