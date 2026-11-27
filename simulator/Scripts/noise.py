import numpy as np

def quantize(
        input_values: np.ndarray, 
        num_bits: int | None, 
        max_value: float
    ) -> np.ndarray:
    """
    Rounds values to the nearest available level.
    Precision is limited during conversions in DACs and ADCs.
    Hardware can only represent values in steps (based on step-size)

    Args:
        input_values (Numpy Array) : The values to be quantized.
        num_bits (int) : Number of bits available to represent each value (precision).
        max_value (float) : Maximum allowed magnitude of the values (Range).

    Local Var:
        num_levels (int) : Calculates the number of levels.
        step_size (float) : Difference between two quantization levels.
        clipped_values (Numpy array) : 
            Limits each value of input_values array within a specified range

    Returns:
        quantized_values (Numpy array) : 
            Holds the quantized values of each corresponding input value
    """
    if num_bits is None:
        return input_values
    num_levels = 2**num_bits - 1
    step_size = 2*max_value/(num_levels-1)

    clipped_values = np.clip(input_values, -max_value, max_value)
    quantized_values = np.round(clipped_values/step_size)*step_size

    return quantized_values

def add_readout_noise(
        input_values: np.ndarray, 
        noise_std: float, 
        rng:np.random.Generator
    )->np.ndarray:
    """
    Simulates noise being introduced when measuring a signal.
    Readout noise in an analog device generally follow Gaussian Noise.

    Args:
        input_values (Numpy Array) : Original values that noise is added to.
        noise_std (Float) : How much noise is to be introduced.
        rng : Random Number Generator used to produce random noise.

    Local Var:
        noise_values (Numpy Array -> same shape as input_values) : 
            Generates random errors following a Gaussian distribution.
    
    Returns:
        input_values + noise_values : 
            Returns an array with noise added to each individual input value.
    """
    noise_values=rng.normal(
        loc=0.0, scale=noise_std, size=input_values.shape
    )

    return input_values+noise_values

def add_fabrication_variation(
        weight_matrix:np.ndarray, 
        relative_std:float, 
        chip_seed:int
    )->np.ndarray:
    """
    Simulates imperfections introduced during the manufacturing of a photonic chip.

    Args:
        weight_matrix (Numpy array) : Original weights used in the computation.
        relative_std (Float) : Amount of fabrication variation.
        chip_seed (int) : 
            Seed used to generate repeatable variations for a particular chip (Frozen Error).
            Calling this twice with the same chip_seed gives the same chip.


    Local Var:
        rng : Random number generator initialized with chip_seed.
        relative_errors (Numpy array -> same shape as weight_matrix) : 
            Generates random errors following a Gaussian distribution.

    Returns:
        weight_matrix*(1+relative_errors) -> Multiplicative noise :
            Alters each element in the weight_matrix by a specified percentage to simulate real-world hardware variations.
    """
    rng = np.random.default_rng(chip_seed)
    relative_errors = rng.normal(
        loc=0.0, scale=relative_std, size=weight_matrix.shape
    )
    return weight_matrix*(1+relative_errors)

def add_thermal_crosstalk(weight_matrix: np.ndarray, leak_fraction: float)->np.ndarray:
    """
    Simulates thermal crosstalk between neighbouring components in a photonic chip.

    Args:
        weight_matrix (Numpy array) : Original matrix of computational weights.
        leak_fraction (float) : 
            Determines how much influence leaks from neighbouring weights 
            as heat from one weight spills into the cells next to it.

    Local Var:
        leaked_values (Numpy array -> same shape as weight_matrix) :
            Accumulates the sum of immediate left and right neighbors.
    
    Returns:
        weight_matrix+leaked_values*leak_fraction (Numpy array -> same shape as weight_matrix) :
            Returns a Numpy array simulating thermal crosstalk from adjacent elements.

    """
    leaked_values = np.zeros_like(weight_matrix)
    leaked_values[:, 1:]+=weight_matrix[:,:-1]
    leaked_values[:, :-1]+=weight_matrix[:,1:]

    return weight_matrix+leaked_values*leak_fraction

def add_drift(
        weight_matrix: np.ndarray, 
        drift_rate: float, 
        hours_since_calibration: float, 
        drift_seed: int
    ) -> np.ndarray:
    """
    Simulates drift in a photonic chip over time.

    Args:
        weight_matrix (Numpy array) : Original matrix of computational weights.
        drift_rate (float) : How quickly the values drift.
        hours_since_calibration (float) : Time elapsed since the last calibration.
        drift_seed (int) : Seed for generating repeatable drift directions.

    Local Var:
        rng : Random number generator initialized with drift_seed.
        drift_directions (Numpy array -> same shape as weight_matrix) :
            Determines whether each weight increases or decreases. 
            Positive value -> Weight increases.
            Negative value -> Weight decreases.
            Zero -> No change.
            Generates random drift following a Gaussian distribution with mean = 0.0, std = 1.0
    
    Returns:
        weight_matrix + drift_rate * hours_since_calibration * drift_directions 
        (Numpy array -> same shape as weight_matrix) :
            Returns a weight matrix with simulated drift applied.
    """
    rng = np.random.default_rng(drift_seed)
    drift_directions = rng.normal(
        loc=0.0, scale=1.0, size=weight_matrix.shape
    )

    return weight_matrix+drift_rate*hours_since_calibration*drift_directions

default_chip_settings = {
    "num_bits_dac": 6,
    "num_bits_adc": 6,
    "max_input": 1.0,
    "max_output": 5.0,
    "readout_noise_std": 0.02,
    "relative_std": 0.03,
    "leak_fraction": 0.02,
    "drift_rate": 0.001,
    "hours_since_calibration": 10.0,
    "chip_seed": 1,
}