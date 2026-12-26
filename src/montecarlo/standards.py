import numpy as np
from numpy.typing import NDArray

from montecarlo.kinds import RandomInput

class Normal(RandomInput):
    def __init__(self, mean: float, std: float) -> None:
        self.mean = mean
        self.std = std

    def sample(self, rng: np.random.Generator, n_samples: int) -> NDArray:
        return rng.normal(self.mean, self.std, size=n_samples)

class Poisson(RandomInput):
    def __init__(self, lam: float) -> None:
        self.lam = lam

    def sample(self, rng: np.random.Generator, n_samples: int) -> NDArray:
        return rng.poisson(self.lam, size=n_samples)

class Uniform(RandomInput):
    def __init__(self, low: float, high: float) -> None:
        self.low = low
        self.high = high

    def sample(self, rng: np.random.Generator, n_samples: int) -> NDArray:
        return rng.uniform(self.low, self.high, size=n_samples)