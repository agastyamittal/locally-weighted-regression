import numpy as np

def kernel(point, xmat, k):
    m,n = np.shape(xmat)
    weights = np.eye(m)
    for j in range (m):
        diff = point - xmat[j]
        weights [j, j] = np.exp(float(diff @ diff.T) / (-2.0 * k **2))
    
    return weights

def localWeight(point, xmat, ymat, k):
    wt = kernel(point, xmat, k)
    X_arr = np.asarray(xmat)
    y_arr = np.asarray(ymat).reshape(-1, 1)
    W = np.linalg.inv(X_arr.T @ wt @ X_arr) @ (X_arr.T @ wt @ y_arr)
    return W

class LocallyWeightedRegession():
    def __init__(self, X, mTC, K):
        self.X = X
        self.mTC = mTC
        self.k = K

    def locallyWeightedRegression(xmat, ymat, k):
        m,n = np.shape(xmat)
        ypred = np.zeros(m)
        for i in range (m):
            ypred[i] = float(xmat[i] @ localWeight(xmat[i], xmat, ymat, k))
        return ypred