# Comparison of Machine Learning Classification Models

## Project Description

This project demonstrates and compares several machine learning classification algorithms using the synthetic `make_moons` dataset from scikit-learn.

The main goal of the project is to analyze how different classifiers handle a nonlinear classification problem and compare their accuracy and decision boundaries.

The project includes:

- a custom implementation of logistic regression trained with gradient descent,
- Decision Tree classifiers using Gini and Entropy criteria,
- Random Forest classifier,
- Support Vector Machine classifier with RBF kernel,
- soft Voting Classifier combining multiple models,
- accuracy comparison of all models,
- visualization of decision boundaries,
- analysis of tree depth influence on accuracy,
- analysis of the number of trees in Random Forest,
- visualization of the cost function for custom logistic regression.

---

## Technologies Used

- Python
- NumPy
- Matplotlib
- scikit-learn

---

## Project Structure

Example project structure:

```text
project/
│
├── main.py
├── reglog.py
└── README.md
