from scipy.stats import t

def find_tolerance(
        strengths: list,
        mean_drops: list,
        budget: float
    ) -> float | None:
    """
    Finds the strength at which the accuracy-drop curve first
    crosses the specified budget.

    Uses linear interpolation between adjacent measurements.

    Args:
        strengths: Tested effect strengths.
        mean_drops: Corresponding mean accuracy drops.
        budget: Maximum acceptable accuracy drop.

    Returns:
        Interpolated crossing strength, or None if no crossing occurs.
    """

    if mean_drops[0] >= budget:
        return 0.0

    for i in range(1, len(strengths)):

        if mean_drops[i] >= budget:

            x0 = strengths[i - 1]
            x1 = strengths[i]

            y0 = mean_drops[i - 1]
            y1 = mean_drops[i]

            if y1 == y0:
                return float(x1)

            tolerance = x0 + (
                (budget - y0) * (x1 - x0) / (y1 - y0)
            )

            return float(tolerance)

    return None


def min_bits_within_budget(
        bit_counts: list,
        mean_drops: list,
        budget: float
    ) -> int | None:
    """
    Finds the smallest bit count whose accuracy drop
    stays within the specified budget.

    Args:
        bit_counts: Tested ADC or DAC bit counts.
        mean_drops: Corresponding mean accuracy drops.
        budget: Maximum acceptable accuracy drop.

    Returns:
        Smallest acceptable bit count, or None if none qualify.
    """

    sorted_results = sorted(zip(bit_counts, mean_drops))

    for i, (bits, _) in enumerate(sorted_results):

        if all(
            higher_drop <= budget
            for _, higher_drop in sorted_results[i:]
        ):
            return int(bits)

    return None


def tolerance_table(
        records: list[dict],
        budget: float
    ) -> dict:
    """
    Calculates hardware tolerances for each effect and layer choice.

    Records are grouped by effect_name and noisy_layers.

    Bit-precision effects use min_bits_within_budget.
    Other effects use find_tolerance.

    Args:
        records: Results returned by run_sweep_over_models.
        budget: Maximum acceptable accuracy drop.

    Returns:
        Dictionary keyed by (effect_name, noisy_layers),
        containing the calculated tolerance.
    """

    grouped = {}

    for record in records:

        key = (
            record["effect_name"],
            record["noisy_layers"]
        )

        grouped.setdefault(key, []).append(record)

    tolerance_results = {}

    for key, group in grouped.items():

        group = sorted(
            group,
            key=lambda record: record["strength"]
        )

        strengths = [
            record["strength"]
            for record in group
        ]

        mean_drops = []

    for record in group:

        mean = record["mean_drop"]
        se = record["standard_error"]

        n_models = len(record["model_mean_drops"])

        critical_value = t.ppf(
            0.95,
            df=n_models - 1
        )

        conservative_drop = mean + critical_value * se

        mean_drops.append(conservative_drop)

        effect_name = key[0]

        if effect_name in ("adc_bits", "dac_bits"):

            tolerance = min_bits_within_budget(
                bit_counts=strengths,
                mean_drops=mean_drops,
                budget=budget
            )

        else:

            tolerance = find_tolerance(
                strengths=strengths,
                mean_drops=mean_drops,
                budget=budget
            )

        tolerance_results[key] = tolerance

    return tolerance_results
