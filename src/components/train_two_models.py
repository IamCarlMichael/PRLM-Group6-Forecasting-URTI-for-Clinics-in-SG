"""Backward-compatible entrypoint: production retrain trains GBM only.

Prefer:
  python -m src.components.train_production_gbm
"""

from src.components.train_production_gbm import main

if __name__ == "__main__":
    main()
