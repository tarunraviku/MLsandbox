from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(1)


X = np.array([[1],[2],[3],[4],[5]])
Y = np.array([52,60,68,77,85])


def linregex1(X,Y):
    model = LinearRegression()
    model.fit(X,Y)

    prediction = model.predict([[6],[7],[100]])
    print(prediction)