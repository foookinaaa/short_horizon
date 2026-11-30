"""Address the evaluator's own model checkpoints from their experiment keys."""
import hashlib
import json
from pathlib import Path

MODEL_FIELDS = ('instrument', 'horizon', 'features', 'variant', 'cap', 'seed', 'confirmation', 'params')


def report_checkpoint(report_path, result, fold=3):
    token = hashlib.sha256(json.dumps({k: result[k] for k in MODEL_FIELDS}, sort_keys=True).encode()).hexdigest()[:20]
    return Path(report_path).parent/'models'/result['data_signature']/token/f'fold_{fold}.pkl'
