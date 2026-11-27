import json
from pathlib import Path

def save_records(
        records: list[dict],
        path: str
    ) -> None:
    """
    Saves experiment records to a JSON file.

    Creates the parent directory if it does not exist.

    Args:
        records: Experiment result dictionaries.
        path: Destination JSON file path.
    """

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert tuples to lists because JSON does not support tuples
    serializable_records = []

    for record in records:
        saved_record = record.copy()

        if "noisy_layers" in saved_record:
            saved_record["noisy_layers"] = list(
                saved_record["noisy_layers"]
            )

        serializable_records.append(saved_record)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            serializable_records,
            file,
            indent=4
        )


def load_records(path: str) -> list[dict]:
    """
    Loads experiment records from a JSON file.

    Restores noisy_layers from lists to tuples.

    Args:
        path: JSON file path.

    Returns:
        List of experiment record dictionaries.
    """

    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    for record in records:
        if "noisy_layers" in record:
            record["noisy_layers"] = tuple(
                record["noisy_layers"]
            )

    return records

def plot_effect(
        records: list[dict],
        effect_name: str,
        path: str,
        budget: float = 0.01,
        num_models: int = 5
    ) -> None:
    """
    Creates a publication-quality figure with a full accuracy-drop
    plot and a zoomed panel around the acceptable-budget threshold.

    Error bars represent standard error across trained models.

    Args:
        records: Experiment records.
        effect_name: Hardware effect to plot.
        path: Destination image path.
        budget: Maximum acceptable accuracy drop.
        num_models: Number of independently trained models.
    """

    from pathlib import Path
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    effect_records = [
        r for r in records
        if r["effect_name"] == effect_name
    ]

    if not effect_records:
        raise ValueError(
            f"No records found for effect: {effect_name}"
        )

    # Display names
    effect_labels = {
        "adc_bits": "ADC",
        "dac_bits": "DAC",
        "readout_noise": "Readout noise",
        "fabrication": "Fabrication variation",
        "crosstalk": "Thermal crosstalk",
        "drift": "Hardware drift"
    }

    # X-axis descriptions
    x_units = {
        "adc_bits": "bits",
        "dac_bits": "bits",
        "readout_noise": "fraction of full scale",
        "fabrication": "relative standard deviation",
        "crosstalk": "leak fraction",
        "drift": "fraction of weight std per hour"
    }

    display_name = effect_labels.get(effect_name, effect_name)

    # Consistent order and colors across every figure
    layer_order = [
        (0,),
        (1,),
        (0, 1)
    ]

    layer_labels = {
        (0,): "Layer 0",
        (1,): "Layer 1",
        (0, 1): "Both layers"
    }

    layer_colors = {
        (0,): "tab:blue",
        (1,): "tab:orange",
        (0, 1): "tab:green"
    }

    fig, (ax_full, ax_zoom) = plt.subplots(
        1, 2,
        figsize=(13, 5.5),
        gridspec_kw={"width_ratios": [1.2, 1]}
    )

    all_drops = []

    # Draw the same curves on both panels
    for layers in layer_order:

        layer_records = sorted(
            [
                r for r in effect_records
                if r["noisy_layers"] == layers
            ],
            key=lambda r: r["strength"]
        )

        if not layer_records:
            continue

        strengths = [
            r["strength"] for r in layer_records
        ]

        mean_drops = [
            r["mean_drop"] * 100 for r in layer_records
        ]

        standard_errors = [
            r["standard_error"] * 100 for r in layer_records
        ]

        all_drops.extend(mean_drops)

        for ax in (ax_full, ax_zoom):

            ax.errorbar(
                strengths,
                mean_drops,
                yerr=standard_errors,
                color=layer_colors[layers],
                marker="o",
                markersize=6,
                linewidth=1.8,
                capsize=4,
                label=layer_labels[layers]
            )

    # Budget line on both panels
    for ax in (ax_full, ax_zoom):

        ax.axhline(
            y=budget * 100,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=f"{budget * 100:g}% budget"
        )

        ax.set_xlabel(
            f"{display_name} ({x_units[effect_name]})"
        )

        ax.grid(
            True,
            which="both",
            alpha=0.25
        )

    ax_full.set_ylabel(
        "Mean accuracy drop (percentage points)"
    )

    ax_zoom.set_ylabel(
        "Mean accuracy drop (percentage points)"
    )

    # Full plot
    if effect_name in ("adc_bits", "dac_bits"):

        actual_strengths = sorted({
            r["strength"] for r in effect_records
        })

        ax_full.set_xticks(actual_strengths)

        ax_full.set_yscale(
            "symlog",
            linthresh=1
        )

        # Plain-number ticks rather than powers of ten
        ax_full.set_yticks([0, 1, 10, 50])

        ax_full.yaxis.set_major_formatter(
            FuncFormatter(lambda value, position: f"{value:g}")
        )

        # Give large 2-bit drops some headroom
        maximum = max(all_drops)

        ax_full.set_ylim(
            -0.5,
            max(55, maximum * 1.15)
        )

    else:

        actual_strengths = sorted({
            r["strength"] for r in effect_records
        })

        ax_full.set_xscale("log")

        # Show every actual tested strength
        ax_full.set_xticks(actual_strengths)

        ax_full.xaxis.set_major_formatter(
            FuncFormatter(lambda value, position: f"{value:g}")
        )

        maximum = max(all_drops)

        ax_full.set_ylim(
            min(-0.5, min(all_drops) - 0.5),
            maximum * 1.15
        )

    ax_full.set_title("Full accuracy-drop curve")

    # --------------------------------------------------
    # Zoomed budget-crossing panel
    # --------------------------------------------------

    ax_zoom.set_ylim(-0.5, 3.0)

    if effect_name in ("adc_bits", "dac_bits"):

        ax_zoom.set_xticks(actual_strengths)

        ax_zoom.xaxis.set_major_formatter(
            FuncFormatter(lambda value, position: f"{value:g}")
        )

    else:

        ax_zoom.set_xscale("log")
        ax_zoom.set_xticks(actual_strengths)

        ax_zoom.xaxis.set_major_formatter(
            FuncFormatter(lambda value, position: f"{value:g}")
        )

    ax_zoom.set_title("Budget-crossing region")

    # --------------------------------------------------
    # Legends and title
    # --------------------------------------------------

    ax_full.legend(
        loc="best",
        fontsize=9
    )

    ax_zoom.legend(
        loc="best",
        fontsize=9
    )

    fig.suptitle(
        f"{display_name}\n"
        f"Error bars: standard error across "
        f"{num_models} independently trained models",
        fontsize=12
    )

    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


