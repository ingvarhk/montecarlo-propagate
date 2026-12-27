# A Python Package for Ease-of-use Uncertainty Propagation

## Why this exists
Propagating uncertainties using Monte Carlo simulation has a few advantages:
- We do not require our model to have a good first-order linear approximation.
- We can inspect the actual output distribution instead of relying on descriptors like mean and variance.

## Installation
- Clone the repository (`git clone https://github.com/ingvarhk/montecarlo-propagate.git`)
- Activate your conda environment (`conda activate datf`)
- Go to project (`cd montecarlo-propagate`) and install with `pip install .`

## Main API
- Distributions and sample generators inherit the `RandomInput` type. This object requires a `sample()` method to be present (with arguments `rng` and `n_samples`).
- The package includes some pre-defined distributions like `Normal`, `Poisson` and `Uniform`. Other sample generators include `Constant`, `Empirical`, and `Model` (the last can be used to create custom distribution, by passing a callable when initialising).
- Finally, the samples can be passed through a model using the `propagate` function.

## Minimal Example
```python
import numpy as np
from montecarlo import Normal, Uniform, propagate

inputs = [
    Normal(0, 1),
    Uniform(-1, 1)
]

def model(x, y):
    return x**2 + y

n_samples = 20_000
rng = np.random.default_rng(42)

result, *samples = propagate(rng, inputs, model, n_samples)

# The 'result' can now be plotted, analysed (mean, std), etc.
```