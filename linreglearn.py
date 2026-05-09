from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(1)


X = np.array([[1], [2], [3], [4], [5]])
Y = np.array([52, 60, 68, 77, 85])


def true_target(x):
    return 2 * x + 7


def fit_model(x_values, y_values):
    model = LinearRegression()
    model.fit(x_values, y_values)
    return model


def print_model_info(model):
    slope = model.coef_[0]
    intercept = model.intercept_

    print("Model equation:")
    print(f"y = {slope:.2f}x + {intercept:.2f}")


def predict_values(model, values):
    values = np.array(values).reshape(-1, 1)
    predictions = model.predict(values)

    print("\nPredictions:")
    for value, prediction in zip(values.flatten(), predictions):
        print(f"x={value:>5} -> predicted y={prediction:.2f}")

    return predictions


def score_model(model, x_values, y_values):
    r_squared = model.score(x_values, y_values)
    predictions = model.predict(x_values)
    errors = y_values - predictions
    mean_absolute_error = np.mean(np.abs(errors))

    print("\nModel score:")
    print(f"R^2: {r_squared:.3f}")
    print(f"Mean absolute error: {mean_absolute_error:.2f}")


def show_training_predictions(model, x_values, y_values):
    predictions = model.predict(x_values)

    print("\nTraining data vs predictions:")
    for x, actual, predicted in zip(x_values.flatten(), y_values, predictions):
        error = actual - predicted
        print(f"x={x} actual={actual:.2f} predicted={predicted:.2f} error={error:.2f}")


def plot_regression_line(model, x_values, y_values):
    line_x = np.linspace(x_values.min(), x_values.max(), 100).reshape(-1, 1)
    line_y = model.predict(line_x)

    plt.scatter(x_values, y_values, label="Actual data")
    plt.plot(line_x, line_y, label="Regression line")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Linear Regression")
    plt.legend()
    plt.show()


def make_noisy_line_data(count=30, slope=2, intercept=7, noise=4):
    x_values = np.arange(1, count + 1).reshape(-1, 1)
    clean_y = slope * x_values.flatten() + intercept
    noisy_y = clean_y + np.random.normal(0, noise, count)

    return x_values, noisy_y


def run_basic_demo():
    model = fit_model(X, Y)

    print_model_info(model)
    show_training_predictions(model, X, Y)
    score_model(model, X, Y)
    predict_values(model, [6, 7, 100])


def run_noisy_data_demo():
    noisy_x, noisy_y = make_noisy_line_data()
    model = fit_model(noisy_x, noisy_y)

    print("\nNoisy generated data demo:")
    print_model_info(model)
    score_model(model, noisy_x, noisy_y)
    predict_values(model, [10, 20, 40])
    plot_regression_line(model, noisy_x, noisy_y)


def linregex1(x_values, y_values):
    model = fit_model(x_values, y_values)
    prediction = model.predict([[6], [7], [100]])
    print(prediction)


if __name__ == "__main__":
    run_basic_demo()
    # Uncomment this when you want to see a graph with messier sample data.
    # run_noisy_data_demo()
