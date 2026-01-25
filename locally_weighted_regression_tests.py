import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from locally_weighted_regression import LocallyWeightedRegession

data = pd.read_csv("tips.csv")
totalBillCol = np.array(data.total_bill)
tipCol = np.array(data.tip)

mTBC = totalBillCol.reshape(-1, 1)
mTC = tipCol

m = np.shape(mTC)[0]
one = np.ones((m, 1), dtype = int)
X = np.hstack((one, mTBC))
print(X.shape)

ypred = LocallyWeightedRegession.locallyWeightedRegression(X, mTC, 0.5)

xsort = X.copy()
xsort.sort(axis=0)
plt.scatter(mTBC, mTC, color="blue")
plt.plot(xsort[:, 1], ypred[X[:, 1].argsort(0).flatten()], color="yellow", linewidth = 3)
plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.show()