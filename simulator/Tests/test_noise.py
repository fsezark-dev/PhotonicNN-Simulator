import numpy as np
from simulator.Scripts.noise import add_drift, add_fabrication_variation, add_readout_noise, add_thermal_crosstalk, quantize

# 1001 evenly spaced numbers from -1 to 1
test_values = np.linspace(-1, 1, 1001)
output_values = quantize(test_values, 3, 1.0)

# exactly 7 distinct levels
assert len(np.unique(np.round(output_values, 9))) == 7

# largest rounding error is about 1/6
largest_error = np.max(np.abs(output_values - test_values))
assert abs(largest_error - 1 / 6) < 0.01

# values outside the range get clipped
assert np.allclose(quantize(np.array([5.0, -5.0]), 3, 1.0), [1.0, -1.0])

# zero stays zero
assert quantize(np.array([0.0]), 3, 1.0)[0] == 0.0

# None means unchanged
original = np.array([0.123, -0.456])
assert np.array_equal(quantize(original, None, 1.0), original)

print("all checks passed")

# ---- readout noise checks ----
zeros = np.zeros(100000)
rng = np.random.default_rng(0)
noisy_a = add_readout_noise(zeros, 0.1, rng)

# same shape, mean near 0, std near 0.1
assert noisy_a.shape == zeros.shape
assert abs(np.mean(noisy_a)) < 0.01
assert abs(np.std(noisy_a) - 0.1) < 0.01

# same generator, second call: fresh noise
noisy_b = add_readout_noise(zeros, 0.1, rng)
assert not np.array_equal(noisy_a, noisy_b)

# new generator with the same seed: same noise
first = add_readout_noise(zeros, 0.1, np.random.default_rng(5))
second = add_readout_noise(zeros, 0.1, np.random.default_rng(5))
assert np.array_equal(first, second)

# zero noise means unchanged
assert np.allclose(add_readout_noise(zeros, 0.0, rng), zeros)

# the input array was not changed
assert np.all(zeros == 0)

print("readout noise checks passed")

# ---- fabrication variation checks ----
ideal_weights = np.ones((200, 200))
chip_a = add_fabrication_variation(ideal_weights, 0.05, 1)
chip_a_again = add_fabrication_variation(ideal_weights, 0.05, 1)
chip_b = add_fabrication_variation(ideal_weights, 0.05, 2)

# same shape, mean near 1, std near 0.05
assert chip_a.shape == ideal_weights.shape
assert abs(np.mean(chip_a) - 1.0) < 0.01
assert abs(np.std(chip_a) - 0.05) < 0.01

# frozen: same chip_seed gives the same chip
assert np.array_equal(chip_a, chip_a_again)

# a different chip_seed gives a different chip
assert not np.array_equal(chip_a, chip_b)

# zero weights stay zero
assert np.all(add_fabrication_variation(np.zeros((3, 3)), 0.05, 1) == 0)

# zero variation means unchanged
assert np.allclose(add_fabrication_variation(ideal_weights, 0.0, 1), ideal_weights)

# the input was not changed
assert np.all(ideal_weights == 1.0)

print("fabrication variation checks passed")

# ---- thermal crosstalk checks ----
row = np.array([[10.0, 20.0, 30.0, 40.0]])
result = add_thermal_crosstalk(row, 0.1)

# hand-worked answer (edges have one neighbour)
assert np.allclose(result, [[12.0, 24.0, 36.0, 43.0]])

# zero leak means unchanged
assert np.allclose(add_thermal_crosstalk(row, 0.0), row)

# works on a 2D matrix, same shape, rows do not mix
matrix = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
out = add_thermal_crosstalk(matrix, 0.5)
assert out.shape == matrix.shape
assert np.allclose(out, [[1.0, 0.5, 0.0], [0.0, 2.5, 5.0]])

# the input was not changed
assert np.array_equal(row, np.array([[10.0, 20.0, 30.0, 40.0]]))

print("thermal crosstalk checks passed")

ideal = np.ones((50, 50))
drift_a = add_drift(ideal, 0.01, 10.0, 7)
assert np.array_equal(drift_a, add_drift(ideal, 0.01, 10.0, 7))   # frozen
assert np.allclose(add_drift(ideal, 0.01, 0.0, 7), ideal)         # time 0: no drift
offset_10 = drift_a - ideal
offset_20 = add_drift(ideal, 0.01, 20.0, 7) - ideal
assert np.allclose(offset_20, 2 * offset_10)                      # linear in time
assert abs(np.std(offset_10) - 0.1) < 0.01
assert np.all(ideal == 1.0)
print("drift checks passed")