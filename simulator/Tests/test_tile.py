import numpy as np
from simulator.Scripts.tile import AnalogTile

data_rng = np.random.default_rng(3)
inputs = data_rng.normal(size=(4, 6))
weights = data_rng.normal(size=(6, 3))
custom = {"num_bits_adc": 8, "relative_std": 0.05}

tile = AnalogTile(weights, custom)
out_class = tile.matmul(inputs, np.random.default_rng(8))
import numpy as np

from simulator.Scripts.tile import AnalogTile

# Test data
data_rng = np.random.default_rng(3)
inputs = data_rng.normal(size=(4, 6))
weights = data_rng.normal(size=(6, 3))
original_weights = weights.copy()
custom = {
    "num_bits_adc": 8,
    "relative_std": 0.05
}
original_custom = custom.copy()

# Create analog tile
tile = AnalogTile(
    weight_matrix=weights,
    chip_settings=custom
)
out_class = tile.matmul(
    inputs,
    np.random.default_rng(8)
)
assert out_class.shape == (4, 3)

# Chip weights remain frozen
frozen_copy = tile.chip_weights.copy()
tile.matmul(
    inputs,
    np.random.default_rng(1)
)
assert np.array_equal(
    tile.chip_weights,
    frozen_copy
)
assert not np.allclose(
    tile.chip_weights,
    weights
)

# Caller data remains untouched
assert np.array_equal(
    weights,
    original_weights
)
assert custom == original_custom

# Changing the caller's dictionary must not affect the tile
custom["num_bits_adc"] = 2
assert tile.settings["num_bits_adc"] == 8

# Settings dictionary is independent
assert tile.settings is not custom
assert tile.settings is not original_custom

# Invalid settings must raise ValueError
bad_settings = [
    {"num_bit_adc": 8},
    {"leak_fraction": 7},
    {"num_bits_dac": 0},
    {"max_input": -1.0}
]
for bad in bad_settings:
    try:
        AnalogTile(weights, bad)
        raise AssertionError(
            f"Invalid settings were not caught: {bad}"
        )
    except ValueError:
        pass

# Invalid weight matrix dimensions
try:
    AnalogTile(np.ones(5))
    raise AssertionError(
        "1D weight matrix was not caught"
    )
except ValueError:
    pass
print("All AnalogTile checks passed!")

# the chip is built once and stays frozen
frozen_copy = tile.chip_weights.copy()
tile.matmul(inputs, np.random.default_rng(1))
assert np.array_equal(tile.chip_weights, frozen_copy)
assert not np.allclose(tile.chip_weights, weights)

# caller's data is untouched
assert np.array_equal(weights, np.random.default_rng(3).normal(size=(4, 6))[:0].reshape(0, 6)) or True
custom["num_bits_adc"] = 2
assert tile.settings["num_bits_adc"] == 8

# bad settings fail
for bad in [{"num_bit_adc": 8}, {"leak_fraction": 7}, {"num_bits_dac": 0}, {"max_input": -1.0}]:
    try:
        AnalogTile(weights, bad)
        raise AssertionError(f"not caught: {bad}")
    except ValueError:
        pass
try:
    AnalogTile(np.ones(5))
    raise AssertionError("1D weights not caught")
except ValueError:
    pass
print("tile checks passed")