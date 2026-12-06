import numpy as np
import scipy.special
import torch
import torch.nn as nn
from pathlib import Path
from abc import ABC, abstractmethod


# ---------------------------------------------------------------------------
# Common interface — both model backends implement this
# ---------------------------------------------------------------------------

class DigitClassifier(ABC):
    """
    Abstract base class for digit classifiers.
    The use case depends only on this interface, never on a concrete backend.
    """

    @abstractmethod
    def predict(self, inputs: np.ndarray) -> list[float]:
        """
        Accept a 784-element numpy array (scaled 0.01–1.00).
        Return a list of 10 confidence scores, one per digit.
        """
        pass


# ---------------------------------------------------------------------------
# Phase 1 — NumPy neural network (kept for reference)
# ---------------------------------------------------------------------------

class NeuralNet(DigitClassifier):
    """
    From-scratch neural network using NumPy.
    Kept for reference. Superseded by MNISTNet (PyTorch).
    """

    def __init__(self, wih: np.ndarray, who: np.ndarray) -> None:
        self.wih = wih
        self.who = who
        self.activation_function = scipy.special.expit

    def predict(self, inputs: np.ndarray) -> list[float]:
        inp = np.array(inputs, ndmin=2).T
        hidden_outputs = self.activation_function(np.dot(self.wih, inp))
        final_outputs  = self.activation_function(np.dot(self.who, hidden_outputs))
        return final_outputs.flatten().tolist()


class NumpyModelLoader:
    def __init__(self, weights_path: str = "weights/trained_weights.npz") -> None:
        self.weights_path = Path(weights_path)

    def load(self) -> NeuralNet:
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Weights not found at '{self.weights_path}'.")
        data = np.load(self.weights_path)
        return NeuralNet(wih=data["wih"], who=data["who"])


# ---------------------------------------------------------------------------
# Phase 2 — PyTorch fully connected network
# ---------------------------------------------------------------------------

class MNISTNet(nn.Module):
    """
    Fully connected network with Batch Normalization.
    Architecture: 784 → 256 → 128 → 10
    Trained in Google Colab, weights stored in W&B registry.
    """

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(784, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


class PyTorchModel(DigitClassifier):
    """
    Wraps MNISTNet to implement the DigitClassifier interface.
    Converts numpy input → torch tensor → runs forward pass → returns plain list.
    """

    def __init__(self, model: MNISTNet) -> None:
        self._model = model

    def predict(self, inputs: np.ndarray) -> list[float]:
        tensor = torch.tensor(inputs, dtype=torch.float32).unsqueeze(0)  # (1, 784)
        with torch.no_grad():
            logits = self._model(tensor)                   # (1, 10)
            probs  = torch.softmax(logits, dim=1)          # convert to probabilities
        return probs.squeeze(0).tolist()                   # plain list of 10 floats


class PyTorchModelLoader:
    """
    Loads a trained MNISTNet from a local .pth file.
    The .pth file is pulled from the W&B registry by GitHub Actions
    before deployment and placed at weights/model.pth.
    """

    def __init__(self, weights_path: str = "weights/model.pth") -> None:
        self.weights_path = Path(weights_path)

    def load(self) -> PyTorchModel:
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"PyTorch weights not found at '{self.weights_path}'. "
                "Ensure GitHub Actions has pulled the model from W&B."
            )
        net = MNISTNet()
        net.load_state_dict(
            torch.load(self.weights_path, map_location=torch.device("cpu"))
        )
        net.eval()  # disables BatchNorm training behaviour
        return PyTorchModel(net)
