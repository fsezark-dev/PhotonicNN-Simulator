import numpy as np
from simulator.Scripts.baseline import (load_digits_split, train_baseline, forward_digital,
                      forward_analog, measure_layer_ranges)
from simulator.Scripts.experiments import make_single_effect_settings, build_experiment_tiles, run_sweep

train_x, test_x, train_y, test_y = load_digits_split(0)
model = train_baseline(train_x, train_y, 0)
w, b = model.coefs_, model.intercepts_

s = make_single_effect_settings("readout_noise", 0.01, max_output=5.0, weight_std=1.0)
assert abs(s["readout_noise_std"] - 0.05) < 1e-12
assert s["relative_std"] == 0.0 and s["num_bits_adc"] is None and s["leak_fraction"] == 0.0
d = make_single_effect_settings("drift", 0.1, max_output=5.0, weight_std=2.0)
assert abs(d["drift_rate"] * d["hours_since_calibration"] - 0.2) < 1e-12
try:
    make_single_effect_settings("magic", 1.0, 5.0, 1.0)
    raise AssertionError("unknown effect not caught")
except ValueError:
    pass

# no noisy layers = digital
ranges = measure_layer_ranges(w, b, train_x, 1.1)
tiles = build_experiment_tiles(w, ranges, (), "fabrication", 0.4, 0)
assert np.allclose(forward_analog(tiles, b, test_x, np.random.default_rng(0)),
                   forward_digital(w, b, test_x), atol=1e-5)

args = (w, b, train_x, test_x, test_y)
assert abs(run_sweep(*args, "readout_noise", [0.0], [(0, 1)], 3)[0]["mean_drop"]) < 1e-9
low_bits, high_bits = run_sweep(*args, "adc_bits", [2, 8], [(0, 1)], 10)
assert low_bits["mean_drop"] > high_bits["mean_drop"]
assert run_sweep(*args, "crosstalk", [0.1], [(0,)], 4) == run_sweep(*args, "crosstalk", [0.1], [(0,)], 4)
print("experiment checks passed")