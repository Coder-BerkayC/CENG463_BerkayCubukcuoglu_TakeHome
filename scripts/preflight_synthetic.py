"""Read approved configuration only. No dataset, estimator or test-set access."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from experiment_control import preflight


if __name__ == "__main__":
    print(json.dumps(preflight(ROOT), indent=2, sort_keys=True))
