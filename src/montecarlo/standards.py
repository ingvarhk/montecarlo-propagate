import numpy as np
from numpy.typing import NDArray

from kinds import RandomInput

class Normal(RandomInput):
    def __init__(self, mean: float, std: float) -> None:
        self.mean = mean 
        self.std = std

    def sample(self, rng: np.random.Generator, n_samples: int) -> NDArray:
        return rng.normal(self.mean, self.std, size=n_samples)

