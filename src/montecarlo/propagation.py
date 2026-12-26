import numpy as np
from numpy.typing import NDArray
from collections.abc import Callable

from montecarlo.kinds import RandomInput

def propagate(rng: np.random.Generator, inputs: list[RandomInput], function: Callable, n_samples: int = 10_000) -> tuple[NDArray, ...]:
    """Propagate uncertainties using monte carlo simulation

    Args:
        rng: Random number generator.
        inputs: List containing the input distributions (of type RandomInput as defined in kinds.py).
        function: Function that the generated samples are passed through.
        n_samples: Number of samples to generate.

    Returns:
        A tuple containing the result distribution and the generated input samples.
    """

    samples = []
    for input in inputs:
        sample = input.sample(rng, n_samples)
        samples.append(sample)

    # Passing it through the given function
    result_dist = function(*samples)

    return result_dist, *sample