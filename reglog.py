import numpy as np
from sklearn.base import ClassifierMixin, BaseEstimator


class LogisticRegressionGD(ClassifierMixin, BaseEstimator):

    def __init__(self, eta=0.001, n_iter=1000, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)

        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=1 + X.shape[1])
        self.cost_ = []

        for _ in range(self.n_iter):
            z = self.net_input(X)
            output = self.activation(z)

            errors = y - output

            self.w_[1:] += self.eta * X.T.dot(errors)
            self.w_[0] += self.eta * errors.sum()

            output_clipped = np.clip(output, 1e-10, 1 - 1e-10)
            cost = -y.dot(np.log(output_clipped)) - (1 - y).dot(np.log(1 - output_clipped))
            self.cost_.append(cost)

        return self

    def net_input(self, X):
        X = np.asarray(X)
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def activation(self, z):
        z = np.clip(z, -250, 250)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_proba(self, X):
        X = np.asarray(X)
        prob_1 = self.activation(self.net_input(X))
        prob_0 = 1.0 - prob_1
        return np.column_stack((prob_0, prob_1))

    def predict(self, X):
        X = np.asarray(X)
        prob_1 = self.activation(self.net_input(X))
        return np.where(prob_1 >= 0.5, 1, 0)