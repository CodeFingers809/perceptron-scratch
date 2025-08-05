import numpy as np
from Perceptron import Perceptron

class Layer:
    def __init__(self, input_size: int, dim: int, activation: str = 'relu') -> None:
        self.layer = [Perceptron(input_size) for _ in range(dim)]
        self.activation = activation
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        # shape X to input size and dim
        X = X.reshape(-1, len(self.layer[0].weights))
        output = np.array([perceptron.forward(X) for perceptron in self.layer])
        if self.activation == 'relu':
            return np.maximum(0, output)
        elif self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-output))
        else:
            raise ValueError(f"Unsupported activation function: {self.activation}")