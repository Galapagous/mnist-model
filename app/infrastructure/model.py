import numpy as np
import scipy.special
from pathlib import Path


class NeuralNet:
    """
    The same network from the notebook, now living in the infrastructure layer.
    Weights are loaded from a .npz file rather than trained from scratch.
    """

    def __init__(self, wih: np.ndarray, who: np.ndarray) -> None:
        self.wih = wih
        self.who = who
        self.activation_function = scipy.special.expit

    def query(self, inputs_list: np.ndarray) -> np.ndarray:
        inputs = np.array(inputs_list, ndmin=2).T

        hidden_inputs  = np.dot(self.wih, inputs)
        hidden_outputs = self.activation_function(hidden_inputs)

        final_inputs  = np.dot(self.who, hidden_outputs)
        final_outputs = self.activation_function(final_inputs)

        return final_outputs


class ModelLoader:
    """
    Loads trained weights from disk and returns a ready-to-use NeuralNet.
    Called once at application startup — not on every request.
    """

    def __init__(self, weights_path: str = "weights/trained_weights.npz") -> None:
        self.weights_path = Path(weights_path)

    def load(self) -> NeuralNet:
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Weights file not found at '{self.weights_path}'. "
                "Run the training notebook and save weights first."
            )
        data = np.load(self.weights_path)
        return NeuralNet(wih=data["wih"], who=data["who"])
