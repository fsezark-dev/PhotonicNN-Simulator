import numpy as np

from simulator.Scripts.tile import AnalogTile
from simulator.Scripts.noise import default_chip_settings

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import load_digits


def load_digits_split(split_seed: int):
    """
    Loads the handwritten digits dataset, normalizes pixel values
    and splits it into training and testing sets.

    Args:
        split_seed (int) : Random seed for reproducible splitting.

    Returns:
        train_inputs, test_inputs, train_labels, test_labels.
    """

    digits = load_digits()

    inputs = digits.data.astype(np.float64) / 16.0
    labels = digits.target

    train_inputs, test_inputs, train_labels, test_labels = train_test_split(
        inputs,
        labels,
        test_size=0.25,
        random_state=split_seed,
        stratify=labels
    )

    return train_inputs, test_inputs, train_labels, test_labels


def train_baseline(
        train_inputs: np.ndarray,
        train_labels: np.ndarray,
        train_seed: int
    ) -> MLPClassifier:
    """
    Trains a baseline multilayer perceptron classifier.

    Args:
        train_inputs: Training images.
        train_labels: Training labels.
        train_seed: Random seed for reproducibility.

    Returns:
        A trained MLPClassifier.
    """

    model = MLPClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        max_iter=500,
        random_state=train_seed
    )

    model.fit(train_inputs, train_labels)

    return model


def forward_digital(
        layer_weights: list[np.ndarray],
        layer_biases: list[np.ndarray],
        input_values: np.ndarray
    ) -> np.ndarray:
    """
    Performs a digital forward pass through the trained MLP.

    Args:
        layer_weights : List of layer weight matrices.
        layer_biases : List of layer bias vectors.
        input_values : Input batch.

    Returns:
        Logits with shape (batch, 10).
    """

    output = input_values

    for i, (weights, biases) in enumerate(
        zip(layer_weights, layer_biases)
    ):
        output = output @ weights + biases

        if i < len(layer_weights) - 1:
            output = np.maximum(0, output)

    return output


def accuracy(
        logits: np.ndarray,
        labels: np.ndarray
    ) -> float:
    """
    Calculates classification accuracy.

    Args:
        logits : Model output scores.
        labels : True digit labels.

    Returns:
        Classification accuracy between 0 and 1.
    """

    predictions = np.argmax(logits, axis=1)

    return float(np.mean(predictions == labels))


def measure_layer_ranges(
        layer_weights: list[np.ndarray],
        layer_biases: list[np.ndarray],
        input_values: np.ndarray,
        margin: float
    ) -> list[tuple[float, float]]:
    """
    Measures suitable input and output ranges for each analog layer.

    Args:
        layer_weights : List of trained weight matrices.
        layer_biases : List of trained bias vectors.
        input_values : Input data used to estimate activation ranges.
        margin : Multiplicative safety margin.

    Returns:
        List of (max_input, max_output) pairs.
    """

    layer_ranges = []
    output = input_values

    for i, (weights, biases) in enumerate(
        zip(layer_weights, layer_biases)
    ):
        max_input = float(np.max(np.abs(output)) * margin)

        product = output @ weights

        max_output = float(np.max(np.abs(product)) * margin)

        layer_ranges.append((max_input, max_output))

        output = product + biases

        if i < len(layer_weights) - 1:
            output = np.maximum(0, output)

    return layer_ranges


def build_tiles(
        layer_weights: list[np.ndarray],
        layer_ranges: list[tuple[float, float]],
        chip_settings: dict | None = None
    ) -> list[AnalogTile]:
    """
    Builds one AnalogTile for each neural network layer.

    Each tile receives an independent chip seed.

    Args:
        layer_weights : List of trained weight matrices.
        layer_ranges : List of (max_input, max_output) pairs.
        chip_settings : Shared chip configuration.

    Returns:
        List of initialized AnalogTile objects.
    """

    tiles = []

    base_seed = (chip_settings or {}).get(
        "chip_seed",
        default_chip_settings["chip_seed"]
    )

    for i, (weights, (max_input, max_output)) in enumerate(
        zip(layer_weights, layer_ranges)
    ):
        settings = {
            **(chip_settings or {}),
            "max_input": max_input,
            "max_output": max_output,
            "chip_seed": base_seed + 2 * i
        }

        tile = AnalogTile(
            weight_matrix=weights,
            chip_settings=settings
        )

        tiles.append(tile)

    return tiles


def forward_analog(
        tiles: list[AnalogTile],
        layer_biases: list[np.ndarray],
        input_values: np.ndarray,
        rng: np.random.Generator
    ) -> np.ndarray:
    """
    Performs a forward pass through the analog neural network.

    Args:
        tiles : List of initialized AnalogTile objects.
        layer_biases : List of trained bias vectors.
        input_values : Input batch.
        rng : Random number generator for reproducible readout noise.

    Returns:
        Logits with shape (batch, 10).
    """

    output = input_values

    for i, (tile, biases) in enumerate(
        zip(tiles, layer_biases)
    ):
        output = tile.matmul(output, rng) + biases

        if i < len(tiles) - 1:
            output = np.maximum(0, output)

    return output
