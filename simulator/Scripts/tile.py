import numpy as np
from numbers import Integral

from simulator.Scripts.noise import (
    quantize,
    add_fabrication_variation,
    add_thermal_crosstalk,
    add_drift,
    add_readout_noise,
    default_chip_settings
)

class AnalogTile:
    """
    Represents an imperfect analog hardware tile with fixed chip weights.

    Hardware imperfections are applied once during initialization.
    Subsequent matrix multiplications reuse the same imperfect weights.
    """

    def __init__(
        self,
        weight_matrix: np.ndarray,
        chip_settings: dict | None = None
    ) -> None:
        """
        Initializes the analog tile, merges settings, validates them
        and constructs the imperfect chip weights.

        Args:
            weight_matrix (np.ndarray):
                Original matrix of computational weights.

            chip_settings (dict | None):
                Optional custom chip settings. Unspecified parameters
                use default_chip_settings.

        Attributes:
            self.settings (dict):
                Holds the merged chip settings.

            self.chip_weights (np.ndarray):
                Holds the weights after fabrication variation,
                thermal crosstalk and drift.
        """

        self.settings = {
            **default_chip_settings,
            **(chip_settings or {})
        }

        self._validate_settings(weight_matrix)

        self.chip_weights = add_fabrication_variation(
            weight_matrix=weight_matrix,
            relative_std=self.settings["relative_std"],
            chip_seed=self.settings["chip_seed"]
        )

        self.chip_weights = add_thermal_crosstalk(
            weight_matrix=self.chip_weights,
            leak_fraction=self.settings["leak_fraction"]
        )

        self.chip_weights = add_drift(
            weight_matrix=self.chip_weights,
            drift_rate=self.settings["drift_rate"],
            hours_since_calibration=self.settings["hours_since_calibration"],
            drift_seed=self.settings["chip_seed"] + 1
        )

    def _validate_settings(self, weight_matrix: np.ndarray) -> None:
        """
        Validates the chip settings and weight matrix.

        Raises:
            ValueError:
                If unknown settings, an invalid weight matrix,
                invalid bit precision or invalid parameter ranges
                are encountered.
        """

        # Check unknown keys first
        unknown_keys = (
            self.settings.keys() - default_chip_settings.keys()
        )

        if unknown_keys:
            raise ValueError(
                f"Unknown chip settings: {unknown_keys}"
            )

        # Check weight matrix dimensions
        if weight_matrix.ndim != 2:
            raise ValueError(
                f"weight_matrix must be 2D, got ndim={weight_matrix.ndim}."
            )

        # Check DAC and ADC bit precision
        for key in ("num_bits_dac", "num_bits_adc"):
            value = self.settings[key]

            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < 1
            ):
                raise ValueError(
                    f"{key} must be None or an integer >= 1, got {value!r}."
                )

        # Check positive input and output ranges
        for key in ("max_input", "max_output"):
            value = self.settings[key]

            if value <= 0:
                raise ValueError(
                    f"{key} must be greater than 0, got {value!r}."
                )

        # Check non-negative standard deviations, rates and hours
        for key in (
            "readout_noise_std",
            "relative_std",
            "drift_rate",
            "hours_since_calibration"
        ):
            value = self.settings[key]

            if value < 0:
                raise ValueError(
                    f"{key} must be non-negative, got {value!r}."
                )

        # Check thermal crosstalk
        value = self.settings["leak_fraction"]

        if not 0 <= value <= 0.5:
            raise ValueError(
                f"leak_fraction must be between 0 and 0.5, got {value!r}."
            )

    def matmul(
        self,
        input_values: np.ndarray,
        rng: np.random.Generator
    ) -> np.ndarray:
        """
        Performs matrix multiplication using the tile's fixed imperfect weights.

        Args:
            input_values (np.ndarray):
                Input data entering the analog tile.

            rng (np.random.Generator):
                Random number generator for reproducible readout noise.

        Returns:
            np.ndarray:
                Output after readout noise and ADC quantization.
        """

        quantized_inputs = quantize(
            input_values=input_values,
            num_bits=self.settings["num_bits_dac"],
            max_value=self.settings["max_input"]
        )

        product = quantized_inputs @ self.chip_weights

        noisy_output = add_readout_noise(
            input_values=product,
            noise_std=self.settings["readout_noise_std"],
            rng=rng
        )

        quantized_outputs = quantize(
            input_values=noisy_output,
            num_bits=self.settings["num_bits_adc"],
            max_value=self.settings["max_output"]
        )

        return quantized_outputs
