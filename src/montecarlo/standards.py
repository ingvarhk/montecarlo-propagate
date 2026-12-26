import numpy as np

# definition of a Normal class - think of the class as a blue print for _any_ normal distribution
class Normal:
    def __init__(self, mean: float, std: float) -> None:
        # store mean and std as attributes
        self.mean = mean 
        self.std = std

    def sample(self, rng: np.random.Generator) -> float:
        # draw random numbers using the provided mean and std by calling the `sample` method
        return rng.normal(self.mean, self.std)

# declare a variable X to be a normal distributed input:
X = Normal(0.0, 1.0) # stores 0.0 and 1.0 as the self.mean and self.std attributes
# X is an "instance" of the class, made using the blue print we defined above

# Ask for a random number from the distribution:
x = X.sample(rng) # provide an rng and get a number back


inputs = [
    Normal(0.0, 1.0),
    Uniform(-1.0, 1.0),
]