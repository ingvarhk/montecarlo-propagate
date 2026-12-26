import numpy as np
from numpy.typing import NDArray
from collections.abc import Callable
from typing import Any

def propagate(rng: np.random.Generator, inputs: list[tuple], function: Callable, n_samples: int = 10_000) -> tuple[NDArray, ...]:
    """Propagate uncertainties using monte carlo simulation

    Args:
        rng: Random number generator.
        inputs: List containing the input distributions and their parameters.
        function: Function that the generated samples are passed through.
        n_samples: Number of samples to generate.

    Returns:
        A tuple containing the result distribution and the generated input samples.
    """

    samples = []

    for variable in inputs:
        match variable[0]:
            case "normal":
                assert len(variable) == 3, "Normal distribution requires two parameters (mean, sigma)"
                sample = rng.normal(loc=variable[1], scale=variable[2], size=n_samples)
            case "poisson":
                assert len(variable) == 2, "Poisson distribution requires one parameter (lambda)"
                sample = rng.poisson(lam=variable[1], size=n_samples)
            case "constant":
                assert len(variable) == 2, "Constant distribution returns sample of the input number (constant)"
                sample = np.full(n_samples, variable[1])
            case "empirical":
                assert len(variable) == 2, "Bootstrapping requires input sample data (data)"
                sample = rng.choice(variable[1], replace=True, size=n_samples)
            case "uniform":
                assert len(variable) == 3, "The uniform distribution requires two parameters (low, high)"
                sample = rng.uniform(variable[1], variable[2], size=n_samples)
            case _: raise Exception(f"Input sample type '{variable[0]}' is not defined")
            
        samples.append(sample)

    # Passing it through the given function
    result_dist = function(*samples)

    return result_dist, *samples



# in our package:
def propagate(inputs, rng):
    ...
    for input in inputs:
        sample = input.sample(rng)  # <-- GENERATING RANDOM NUMBERS LOOK THE SAME _REGARDLESS_ OF THE INPUT TYPE!!
    ...

