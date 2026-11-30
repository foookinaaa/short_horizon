"""Package our exact completed checkpoints; preserve their diagnostic status.

Run only after the finalization_plan.json has frozen the existing result/model
addresses. This never selects new models or bypasses the research 0.25 gate.
"""
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import pickle
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/short_horizon'))
import best_neural
from model_v1_best import schema_hash


class OwnCheckpointReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'neural_models' and name == 'NeuralReturnModel':
            return best_neural.NeuralReturnModel
        return super().find_class(module, name)


def training_rows(model):
    # Selected CatBoost components are unweighted; first-tree leaf weights
    # therefore count training rows. LightGBM stores the root row count.
    if hasattr(model, 'models'):
        model = model.models[0]
    if hasattr(model, 'estimator'):
        model = model.estimator
    if hasattr(model, 'get_leaf_weights'):
        leaves = int(model.get_tree_leaf_counts()[0])
        count = float(np.sum(model.get_leaf_weights()[:leaves]))
    else:
        tree = model.booster_.dump_model(num_iteration=1)['tree_info'][0]['tree_structure']
        count = float(tree.get('internal_count', tree.get('leaf_count')))
    if not np.isfinite(count) or count <= 0 or abs(count-round(count)) > 1e-6:
        raise ValueError('Cannot recover an exact training row count')
    return int(round(count))


def runtime_sources():
    names = ['model_v1.py', 'model_v1_best.py', 'model_v1_config.py', 'best_neural.py',
             'best_peer_features.py', 'best_adaptive_features.py', 'best_day_normalized.py',
             'quality_features.py', 'quality_models.py', 'quality_scoring.py', 'adaptive_linear.py',
             'common.py', 'experiments.py', 'kalman.py', 'regime_features.py', 'book_activity_features.py',
             'cross_asset_features.py', 'multitable_features.py', 'research_features.py', 'hawkes_features.py',
             'eth_500ms_features.py', 'sol_500ms_features.py', 'pepe_500ms_features.py', 'btc_2s_features.py', 'predict.py']
    return {name: hashlib.sha256((ROOT/'src/short_horizon'/name).read_bytes()).hexdigest() for name in names}


def main():
    folder = ROOT/'data/model_v1_best'
    plan = json.loads((folder/'finalization_plan.json').read_text())
    assert len(plan['cells']) == 12
    settings = {k: plan[k] for k in ('score', 'training_period', 'evaluation_period', 'evaluation_kind')}
    settings.update(format_version=1, target=.25, target_reached=plan['score'] >= .25,
                    counts_as_goal_confirmation=False, models={}, runtime_sources=runtime_sources(),
                    environment={n: importlib.metadata.version(n) for n in
                                 ('numpy', 'polars', 'catboost', 'scikit-learn', 'lightgbm')})
    (folder/'models').mkdir(exist_ok=True)
    for key, entry in plan['cells'].items():
        instrument, horizon = key.split('/')
        raw = Path(entry['checkpoint']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry['checkpoint_sha256']:
            raise ValueError('Original checkpoint changed after selection')
        model, clip = OwnCheckpointReader(io.BytesIO(raw)).load()
        rows = training_rows(model)
        config = entry['config']
        config['horizon'] = horizon
        from model_v1_config import model_config_for
        config['adaptive_reference_configs'] = {h: model_config_for(instrument, h)
                                                for h in ('y_500ms', 'y_2s', 'y_8s')}
        payload = dict(model=model, clip=clip, features=tuple(config['features']), config=config,
                       schema_sha256=schema_hash(config), fit_rows=rows)
        output = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        relative = 'models/'+instrument+'_'+horizon+'.pkl'
        (folder/relative).write_bytes(output)
        settings['models'].setdefault(instrument, {})[horizon] = dict(config=config, artifact=relative,
            sha256=hashlib.sha256(output).hexdigest(), score=entry['score'],
            fit_rows=rows,
            daily_scores=entry['result']['daily_scores'], metric_bounds=entry['result']['metric_clips'],
            original_checkpoint_sha256=entry['checkpoint_sha256'], source_result_id=entry['row']['result_id'],
            data_signature=entry['row']['data_signature'])
    output = json.dumps(settings, indent=2)+'\n'
    (folder/'manifest.json').write_text(output)
    (ROOT/'src/short_horizon/model_v1_best_config.json').write_text(output)
    print(f"Packaged12 frozen models: score={settings['score']:.9f}, target_reached={settings['target_reached']}")


if __name__ == '__main__':
    main()
