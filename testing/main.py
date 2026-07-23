import numpy as np

from Framework.models.linear_regression import LinearRegression

X = np.array([[1], [2], [3], [4], [5]])
Y = np.array([[3], [5], [7], [9], [11]])

model = LinearRegression(new_features=1)
loss = model.forward_loss(X, Y)

print(loss)