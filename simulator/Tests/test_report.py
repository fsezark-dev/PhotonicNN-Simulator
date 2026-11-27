from simulator.Scripts.report import save_records, load_records

records = [{"effect_name": "drift", "strength": 0.1, "noisy_layers": (0, 1),
            "mean_drop": 0.01, "standard_error": 0.002}]
save_records(records, "results/_test.json")
assert load_records("results/_test.json") == records
print("report checks passed")