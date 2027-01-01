import numpy as np
from numpy.typing import NDArray
from collections.abc import Callable
from typing import Any

class RandomInput:
    """Basic class for representing random variables""" 
    def sample(self, rng: np.random.Generator, n_samples: int) -> Any:
        raise NotImplementedError
    
class Constant(RandomInput):
    """Constant sample (always draws the given value)

    Attributes:
        value (float): The constant value
    """
    
    def __init__(self, value: float) -> None:
        self.value = value

    def sample(self, rng: np.random.Generator, n_samples: int) -> NDArray:
        return np.full(n_samples, self.value)

class Empirical(RandomInput):
    """Bootstrapping (sampling input dataset with replacement)

    Attributes:
        data (NDArray): The input empirical data we want to bootstrap 
    """

    def __init__(self, data: NDArray) -> None:
        self.data = data

    def sample(self, rng: np.random.Generator, n_samples: int) -> NDArray:
        return rng.choice(self.data, replace=True, size=n_samples)

class Model(RandomInput):
    """Custom sampling function (e.g. for distributions not defined in standards.py)

    Attributes:
        model (Callable): The function we want to generate a sample from
    """
    
    def __init__(self, model: Callable[[np.random.Generator], Any]) -> None:
        self.model = model

    def sample(self, rng: np.random.Generator, n_samples: int) -> list[Any]:
        return np.array([self.model(rng) for _ in range(0, n_samples)])