import numpy as np

DETERMINISTIC_EFFECTS = ("adc_bits", "dac_bits", "crosstalk")

import numpy as np

from simulator.Scripts.baseline import (
    load_digits_split,
    train_baseline,
    accuracy,
    forward_analog,
    forward_digital,
    measure_layer_ranges
)

from simulator.Scripts.tile import AnalogTile
from simulator.Scripts.noise import default_chip_settings


def make_single_effect_settings(
        effect_name: str | None,
        strength: float,
        max_output: float,
        weight_std: float
    ) -> dict:
    """
    Creates chip settings with exactly one hardware effect enabled.

    Args:
        effect_name: Name of the effect to activate, or None.
        strength: Strength of the selected effect.
        max_output: ADC output range of the layer.
        weight_std: Standard deviation of the layer weights.

    Returns:
        A chip settings dictionary.
    """

    settings = {
        **default_chip_settings,
        "num_bits_dac": None,
        "num_bits_adc": None,
        "readout_noise_std": 0.0,
        "relative_std": 0.0,
        "leak_fraction": 0.0,
        "drift_rate": 0.0,
        "hours_since_calibration": 0.0,
        "max_output": max_output
    }

    if effect_name is None:
        return settings

    if effect_name == "adc_bits":
        settings["num_bits_adc"] = strength

    elif effect_name == "dac_bits":
        settings["num_bits_dac"] = strength

    elif effect_name == "readout_noise":
        settings["readout_noise_std"] = strength * max_output

    elif effect_name == "fabrication":
        settings["relative_std"] = strength

    elif effect_name == "crosstalk":
        settings["leak_fraction"] = strength

    elif effect_name == "drift":
        settings["hours_since_calibration"] = 1.0
        settings["drift_rate"] = strength * weight_std

    else:
        raise ValueError(
            f"Unknown effect_name: {effect_name!r}"
        )

    return settings


def build_experiment_tiles(
        layer_weights: list[np.ndarray],
        layer_ranges: list[tuple[float, float]],
        noisy_layers: tuple,
        effect_name: str,
        strength: float,
        chip_seed: int
    ) -> list[AnalogTile]:
    """
    Builds analog tiles with a selected hardware effect applied
    only to specified layers.

    Args:
        layer_weights: List of trained layer weight matrices.
        layer_ranges: List of (max_input, max_output) pairs.
        noisy_layers: Indices of layers receiving the selected effect.
        effect_name: Name of the hardware effect.
        strength: Strength of the selected effect.
        chip_seed: Base random seed for chip imperfections.

    Returns:
        List of initialized AnalogTile objects.
    """

    tiles = []

    for i, (weights, (max_input, max_output)) in enumerate(
        zip(layer_weights, layer_ranges)
    ):

        weight_std = float(np.std(weights))

        if i in noisy_layers:
            settings = make_single_effect_settings(
                effect_name=effect_name,
                strength=strength,
                max_output=max_output,
                weight_std=weight_std
            )
        else:
            settings = make_single_effect_settings(
                effect_name=None,
                strength=0.0,
                max_output=max_output,
                weight_std=weight_std
            )

        settings["max_input"] = max_input
        settings["max_output"] = max_output
        settings["chip_seed"] = chip_seed + 2 * i

        tile = AnalogTile(
            weight_matrix=weights,
            chip_settings=settings
        )

        tiles.append(tile)

    return tiles

def _run_single_experiment(
        layer_weights: list[np.ndarray],
        layer_biases: list[np.ndarray],
        layer_ranges: list[tuple[float, float]],
        test_inputs: np.ndarray,
        test_labels: np.ndarray,
        digital_accuracy: float,
        effect_name: str | None,
        strength: float,
        noisy_layers: tuple[int, ...],
        seed: int
    ) -> float:
    """
    Runs one analog experiment using a single random seed.

    Returns:
        Accuracy drop relative to the digital baseline.
    """

    tiles = build_experiment_tiles(
        layer_weights=layer_weights,
        layer_ranges=layer_ranges,
        noisy_layers=noisy_layers,
        effect_name=effect_name,
        strength=strength,
        chip_seed=seed
    )

    rng = np.random.default_rng(seed)

    analog_logits = forward_analog(
        tiles=tiles,
        layer_biases=layer_biases,
        input_values=test_inputs,
        rng=rng
    )

    analog_accuracy = accuracy(
        analog_logits,
        test_labels
    )

    return float(digital_accuracy - analog_accuracy)

def run_sweep(
        layer_weights: list[np.ndarray],
        layer_biases: list[np.ndarray],
        train_inputs: np.ndarray,
        test_inputs: np.ndarray,
        test_labels: np.ndarray,
        effect_name: str | None,
        strengths: list[float],
        layer_choices: list[tuple[int, ...]],
        num_seeds: int
    ) -> list[dict]:
    """
    Runs experiments measuring hardware effects on analog accuracy.

    Digital accuracy is measured once because the trained digital
    model remains unchanged throughout the sweep.

    Deterministic effects are evaluated using one chip seed because
    repeating the same configuration produces identical results.
    Other effects are evaluated using num_seeds independent seeds.

    Args:
        layer_weights: Trained weight matrices.
        layer_biases: Trained bias vectors.
        train_inputs: Training inputs used to measure layer ranges.
        test_inputs: Test inputs used for evaluation.
        test_labels: True test labels.
        effect_name: Hardware effect to investigate, or None.
        strengths: Effect strengths to test.
        layer_choices: Tuples specifying noisy layer indices.
        num_seeds: Number of seeds for stochastic effects.

    Returns:
        List of dictionaries containing:
        effect_name, strength, noisy_layers, digital_accuracy,
        accuracy_drops, mean_drop, std_drop, standard_error,
        and mean_analog_accuracy.
    """

    layer_ranges = measure_layer_ranges(
        layer_weights,
        layer_biases,
        train_inputs,
        margin=1.1
    )

    digital_logits = forward_digital(
        layer_weights,
        layer_biases,
        test_inputs
    )

    digital_accuracy = accuracy(digital_logits, test_labels)

    # Deterministic effects need only one seed
    seeds_to_run = (
        1 if effect_name in DETERMINISTIC_EFFECTS
        else num_seeds
    )

    results = []

    for strength in strengths:
        for layers in layer_choices:

            drops = [
                _run_single_experiment(
                    layer_weights=layer_weights,
                    layer_biases=layer_biases,
                    layer_ranges=layer_ranges,
                    test_inputs=test_inputs,
                    test_labels=test_labels,
                    digital_accuracy=digital_accuracy,
                    effect_name=effect_name,
                    strength=strength,
                    noisy_layers=layers,
                    seed=seed
                )
                for seed in range(seeds_to_run)
            ]

            mean_drop = float(np.mean(drops))

            # A single deterministic result has exactly zero variation
            if len(drops) == 1:
                std_drop = 0.0
                standard_error = 0.0
            else:
                std_drop = float(np.std(drops, ddof=1))
                standard_error = float(
                    std_drop / np.sqrt(len(drops))
                )

            record = {
                "effect_name": effect_name,
                "strength": strength,
                "noisy_layers": layers,
                "digital_accuracy": digital_accuracy,
                "accuracy_drops": drops,
                "mean_drop": mean_drop,
                "std_drop": std_drop,
                "standard_error": standard_error,
                "mean_analog_accuracy": float(
                    digital_accuracy - mean_drop
                )
            }

            results.append(record)

    return results


def run_sweep_over_models(
        effect_name: str | None,
        strengths: list[float],
        layer_choices: list[tuple[int, ...]],
        num_seeds: int,
        model_seeds: list[int]
    ) -> list[dict]:
    """
    Runs the same hardware experiment sweep across independently
    trained models using different data-split and training seeds.

    Error bars are calculated from the model-to-model spread rather
    than from all individual chip runs. This measures how sensitive
    the observed hardware effect is to the choice of trained model.

    Args:
        effect_name: Hardware effect to investigate, or None.
        strengths: Effect strengths to test.
        layer_choices: Tuples specifying which layers receive the effect.
        num_seeds: Number of chip seeds per model.
        model_seeds: Seeds used for data splitting and model training.

    Returns:
        List of dictionaries containing:
        effect_name, strength, noisy_layers, model_mean_drops,
        mean_drop, and standard_error.

    Raises:
        ValueError: If fewer than two model seeds are provided.
    """

    if len(model_seeds) < 2:
        raise ValueError(
            "At least two model seeds are required to calculate "
            "the standard error across models."
        )

    all_runs = []

    # 1. Train each model and run its experiment sweep
    for m in model_seeds:

        train_x, test_x, train_y, test_y = load_digits_split(
            split_seed=m
        )

        model = train_baseline(
            train_inputs=train_x,
            train_labels=train_y,
            train_seed=m
        )

        model_results = run_sweep(
            layer_weights=model.coefs_,
            layer_biases=model.intercepts_,
            train_inputs=train_x,
            test_inputs=test_x,
            test_labels=test_y,
            effect_name=effect_name,
            strengths=strengths,
            layer_choices=layer_choices,
            num_seeds=num_seeds
        )

        all_runs.append(model_results)

    # 2. Combine corresponding records across models
    results = []

    for k in range(len(all_runs[0])):

        first_record = all_runs[0][k]

        model_mean_drops = [
            all_runs[model_index][k]["mean_drop"]
            for model_index in range(len(model_seeds))
        ]

        # 3. Calculate statistics across models
        mean_drop = float(np.mean(model_mean_drops))

        standard_error = float(
            np.std(model_mean_drops, ddof=1)
            / np.sqrt(len(model_mean_drops))
        )

        record = {
            "effect_name": first_record["effect_name"],
            "strength": first_record["strength"],
            "noisy_layers": first_record["noisy_layers"],
            "model_mean_drops": model_mean_drops,
            "mean_drop": mean_drop,
            "standard_error": standard_error
        }

        results.append(record)

    return results
