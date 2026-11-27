import math
from simulator.Scripts.tolerance import find_tolerance, min_bits_within_budget

assert math.isclose(find_tolerance([0.1, 0.2, 0.3], [0.002, 0.008, 0.02], 0.01), 0.2 + 0.1 / 6)
assert find_tolerance([0.1, 0.2], [0.001, 0.002], 0.01) is None
assert find_tolerance([0.1, 0.2], [0.05, 0.1], 0.01) == 0.0
assert math.isclose(find_tolerance([0.1, 0.2, 0.3, 0.4], [0.0, 0.02, 0.005, 0.03], 0.01), 0.15)

assert min_bits_within_budget([2, 3, 4, 5, 6], [0.46, 0.03, 0.005, 0.0, -0.001], 0.01) == 4
assert min_bits_within_budget([2, 3, 4, 5, 6], [0.46, 0.005, 0.03, 0.002, 0.0], 0.01) == 5
assert min_bits_within_budget([2, 3], [0.5, 0.4], 0.01) is None
print("tolerance checks passed")