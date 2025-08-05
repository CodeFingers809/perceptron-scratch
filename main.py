from Network import Network
from Perceptron import Perceptron
from Layer import Layer
import numpy as np

# test_per = Perceptron(input_size=3)
# print("Perceptron output:", test_per.forward(np.array([1, 2, 3])))

# test_lay = Layer(input_size=3, dim=2, activation='relu')
# print("Layer output with ReLU activation:", test_lay.forward(np.array([1, 2, 3])))

test_net = Network(layers=[Layer(input_size=3, dim=12, activation='relu'), Layer(input_size=12, dim=6, activation='sigmoid'), Layer(input_size=6, dim=1, activation='relu')])
print("Network output:", test_net.forward(np.array([1, 2, 3])))