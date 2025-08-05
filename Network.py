import numpy as np
from Layer import Layer

class Network:
    def __init__(self, layers: list[Layer]) -> None:
        self.layers = layers
        
    def forward(self, X: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            X = layer.forward(X)
        return X