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