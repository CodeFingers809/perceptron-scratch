import numpy as np

class Perceptron:
    def __init__(self, input_size: int) -> None:
        self.weights = np.random.rand(input_size)
        self.bias = np.random.rand(1)

    def forward(self, X: np.ndarray) -> np.ndarray:
        return np.dot(X, self.weights) + self.bias
