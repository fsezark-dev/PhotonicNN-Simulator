import numpy as np
from simulator.Scripts.baseline import build_tiles, forward_analog, load_digits_split, measure_layer_ranges, train_baseline, forward_digital, accuracy

train_x, test_x, train_y, test_y = load_digits_split(0)
assert train_x.shape[1] == 64 and 0.0 <= train_x.min() and train_x.max() <= 1.0

model = train_baseline(train_x, train_y, 0)
assert [w.shape for w in model.coefs_] == [(64, 32), (32, 10)]

logits = forward_digital(model.coefs_, model.intercepts_, test_x)
assert logits.shape == (len(test_x), 10)
assert np.array_equal(np.argmax(logits, axis=1), model.predict(test_x))
assert accuracy(logits, test_y) > 0.9
print("baseline checks passed, accuracy:", accuracy(logits, test_y))

quiet = {"num_bits_dac": None, "num_bits_adc": None, "readout_noise_std": 0.0,
         "relative_std": 0.0, "leak_fraction": 0.0, "drift_rate": 0.0}
ranges = measure_layer_ranges(model.coefs_, model.intercepts_, train_x, 1.1)
assert len(ranges) == 2
tiles = build_tiles(model.coefs_, ranges, quiet)
analog_logits = forward_analog(tiles, model.intercepts_, test_x, np.random.default_rng(0))
assert np.allclose(analog_logits, logits)            # all effects off = digital

noisy_tiles = build_tiles(model.coefs_, ranges, {})  # default chip settings
noisy_logits = forward_analog(noisy_tiles, model.intercepts_, test_x, np.random.default_rng(0))
print("digital:", accuracy(logits, test_y), "noisy chip:", accuracy(noisy_logits, test_y))