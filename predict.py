"""Repository-root entry point for the finalized model_v1 submission."""
from pathlib import Path
import runpy
import sys

SOURCE = Path(__file__).resolve().parent/'src/short_horizon'
sys.path.insert(0, str(SOURCE))


def predict_day(data_dir, instrument, date, bundle_dir=None):
    """Return the daily grid and three finalized model_v1 predictions.

    Keep the same callable interface as src/short_horizon/predict.py, including
    positional bundle overrides. Model loading and causal preprocessing stay
    in model_v1 so imported evaluation and command-line inference agree.
    """
    from model_v1 import predict_day as predict_best
    return predict_best(data_dir, instrument, date, bundle_dir=bundle_dir)


def main():
    runpy.run_path(str(SOURCE/'predict.py'), run_name='__main__')


if __name__ == '__main__':
    main()
