import numpy as np

def entropy(data):
    count = np.bincount(data)
    probabilities = count/len(data)
    return -np.sum([p*np.log2(p) for p in probabilities if p > 0])

def split_data(X, y, feature, value):
    if isinstance(value, int):
        true_indices= np.where(X[:, feature] <= value)[0]
        false_indices= np.where(X[:, feature] > value)[0]
        true_X, true_y = X[true_indices], y[true_indices]
        false_X, false_y = X[false_indices], y[false_indices]
        return true_X, true_y, false_X, false_y
    else:
        true_indices= np.where(X[:, feature] == value)[0]
        false_indices= np.where(X[:, feature] != value)[0]
        true_X, true_y = X[true_indices], y[true_indices]
        false_X, false_y = X[false_indices], y[false_indices]
        return true_X, true_y, false_X, false_y
    

        

class Node:
    def __init__(self, feature=None, value=None, result=None, true_branch=None, false_branch=None):
        self.feature = feature
        self.value=value
        self.result=result
        self.true_branch=true_branch
        self.false_branch=false_branch
    
    def predict(self, X_test):
        if self.result is not None:
            return self.result
        else:
            branch = self.false_branch
            if isinstance(X_test[self.feature], int):
                if X_test[self.feature] <= self.value:
                    branch = self.true_branch
            else:
                if X_test[self.feature] == self.value:
                    branch = self.true_branch
            return branch.predict(X_test)
        
class Tree:
    def __init__(self):
        self.root = None
        
    def fit(self, X, y):
        self.root = self.buildTree(X, y)
        
    def buildTree(self, X, y):
        if len(np.unique(y)) == 1:
            return Node(result=y[0])

        max_gain = 0
        best_set = None
        best_criteria = None
        current_entropy = entropy(y)

        for feature in range(X.shape[1]):
            feature_values = set(X[:, feature])
            for value in feature_values:
                true_X, true_y, false_X, false_y = split_data(X, y, feature, value)
                true_entropy = entropy(true_y)
                false_entropy = entropy(false_y)
                p = len(true_y) / len(y)
                gain = current_entropy - (p * true_entropy + (1 - p) * false_entropy)

                if gain > max_gain:
                    max_gain = gain
                    best_set = (true_X, true_y, false_X, false_y)
                    best_criteria = (feature, value)

        if max_gain > 0:
            true_branch = self.buildTree(best_set[0], best_set[1])
            false_branch = self.buildTree(best_set[2], best_set[3])

            return Node(best_criteria[0], best_criteria[1], true_branch=true_branch, false_branch=false_branch)

        return Node(result=y[0])