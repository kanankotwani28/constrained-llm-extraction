"""Phase 3 entry point (see src/baseline.py for options).

  python experiments/run_baseline.py --split validation --select-prompt --limit 500
  python experiments/run_baseline.py --split validation
"""
import _common  # noqa: F401  (sys.path)
from src.baseline import main

if __name__ == "__main__":
    main()
