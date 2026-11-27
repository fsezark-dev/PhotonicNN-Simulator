from pathlib import Path
import time

from simulator.Scripts.experiments import run_sweep_over_models
from simulator.Scripts.report import plot_effect, save_records

def main():
    """
    Runs all hardware experiments across multiple models.

    Saves experiment records as JSON and generates one plot
    for each hardware effect.
    """
    start_time = time.perf_counter()
    
    # 1. Experiment configuration
    effect_grid = {
        "adc_bits": [2, 3, 4, 5, 6],
        "dac_bits": [2, 3, 4, 5, 6],
        "readout_noise": [0.01, 0.02, 0.05, 0.1],
        "fabrication": [0.01, 0.03, 0.1, 0.2, 0.4],
        "crosstalk": [0.01, 0.05, 0.1, 0.2],
        "drift": [0.01, 0.1, 0.3, 0.6, 1.0]
    }

    layer_choices = [
        (0,),
        (1,),
        (0, 1)
    ]

    model_seeds = [0, 1, 2, 3, 4]

    num_seeds = 20

    results_dir = Path("./results")
    figures_dir = Path("./figures")

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 2. Run experiments
    for effect_name, strengths in effect_grid.items():

        print("\n")
        print("=" * 85)
        print(f"Effect: {effect_name}")
        print("=" * 85)

        results = run_sweep_over_models(
            effect_name=effect_name,
            strengths=strengths,
            layer_choices=layer_choices,
            num_seeds=num_seeds,
            model_seeds=model_seeds
        )

        # 3. Print results table
        print(
            f"{'Strength':<12}"
            f"{'Layer 0':>22}"
            f"{'Layer 1':>22}"
            f"{'Both layers':>22}"
        )

        print("-" * 78)

        for strength in strengths:

            row = [
                r for r in results
                if r["strength"] == strength
            ]

            print(f"{strength:<12}", end="")

            for layers in layer_choices:

                record = next(
                    r for r in row
                    if r["noisy_layers"] == layers
                )

                mean_drop = record["mean_drop"] * 100

                standard_error = (
                    record["standard_error"] * 100
                )

                print(
                    f"{mean_drop:>9.3f}% ± {standard_error:<8.3f}",
                    end=""
                )

            print()

        print("-" * 78)

        # 4. Save experiment records
        save_records(
            records=results,
            path=results_dir / f"{effect_name}.json"
        )

        # 5. Generate plots
        plot_effect(
            records=results,
            effect_name=effect_name,
            path=figures_dir / f"{effect_name}.png"
        )

        print(f"Saved results/{effect_name}.json")
        print(f"Saved figures/{effect_name}.png")

    elapsed_time = time.perf_counter() - start_time

    print("\n" + "=" * 60)
    print(f"Total runtime: {elapsed_time:.2f} seconds")
    print(f"Total runtime: {elapsed_time / 60:.2f} minutes")
    print("=" * 60)

if __name__ == "__main__":
    main()
