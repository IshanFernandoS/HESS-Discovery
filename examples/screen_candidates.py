"""Predict EFA and screen real supported compositions with pretrained resources."""
from pathlib import Path
import argparse
import pandas as pd
from hess_discovery import HESSDiscovery

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--compositions", type=Path, default=Path(__file__).with_name("example_compositions.csv"))
    p.add_argument("--pool", choices=["reference", "custom"], default="reference")
    p.add_argument("--predictions", choices=["inference", "frozen"], default="inference")
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--output", type=Path, default=Path("screening_results.csv"))
    a = p.parse_args()
    model = HESSDiscovery.from_pretrained(a.data_root)
    candidates = pd.read_csv(a.compositions)
    if a.predict_only:
        candidates["Predicted_EFA"] = model.predict_efa(candidates)
        result = candidates
    else:
        result = model.screen(candidates, pool=a.pool, predictions=a.predictions)
    result.to_csv(a.output, index=False)
    print(result.to_string(index=False))

if __name__ == "__main__":
    main()
