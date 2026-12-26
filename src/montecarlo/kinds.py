import numpy as np
from numpy.typing import NDArray
from collections.abc import Callable
from typing import Any

class RandomInput:
    """Basic class for representing random variables""" 
    def sample(self, rng: np.random.Generator, n_samples: int) -> Any:
        raise NotImplementedError
    
class Constant(RandomInput):
    def __init__(self, value: float) -> None:
        self.value = value

    def sample(self, rng: np.random.Generator, n_samples: int) -> NDArray:
        return np.full(n_samples, self.value)

class Empirical(RandomInput):
    def __init__(self, data: NDArray) -> None:
        self.data = data

    def sample(self, rng: np.random.Generator, n_samples: int) -> NDArray:
        return rng.choice(self.data, replace=True, size=n_samples)

class Model(RandomInput):
    def __init__(self, model: Callable[[np.random.Generator], Any]) -> None:
        self.model = model

    def sample(self, rng: np.random.Generator, n_samples: int) -> list[Any]:
        return [self.model(rng) for _ in range(0, n_samples)]