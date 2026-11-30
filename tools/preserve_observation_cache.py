"""Prove legacy feature generation is unchanged before registering new files.

The finalized runtime adds lazy best-profile routes. Existing raw observation
caches remain valid only if all original builders, imports and constants are
unchanged. This is an explicit audited migration, never blind cache reuse.
"""
import ast
import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'src/short_horizon'
CACHE = ROOT/'data/quality_research/9b216862fccc'
SNAPSHOT = ROOT/'data/quality_target/v2-9b216862fccc/source_snapshots/911d66c809a2ec642eaff78378eab5f736a1d76e1a0fbff030ab9309e2171a79'


def main():
    path = CACHE/'feature_provenance.json'
    backup = CACHE/'feature_provenance_before_model_v1_best.json'
    original = json.loads((backup if backup.exists() else path).read_text())
    current = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCE.glob('*.py')
               if p.name != 'run_quality_research.py'}
    changed = {n for n, digest in original['files'].items() if current.get(n) != digest}
    assert changed <= {'model_v1.py', 'predict.py'}, changed
    added = set(current)-set(original['files'])
    assert added <= {'model_v1_best.py', 'best_neural.py', 'best_peer_features.py',
                     'best_adaptive_features.py', 'best_day_normalized.py'}, added
    old_tree = ast.parse((SNAPSHOT/'model_v1.py').read_text())
    new_tree = ast.parse((SOURCE/'model_v1.py').read_text())
    functions = ['build_features', 'build_market_features', 'make_model', '_batches', 'features_for', 'FittedModel']
    def declarations(tree):
        return {n.name: ast.dump(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    old, new = declarations(old_tree), declarations(new_tree)
    assert all(old[n] == new[n] for n in functions)
    def imports_and_constants(tree):
        return [ast.dump(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign))]
    assert imports_and_constants(old_tree) == imports_and_constants(new_tree)
    hashes = {}
    for node in ast.parse((SOURCE/'run_quality_research.py').read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == 'fingerprint':
            hashes[node.name] = hashlib.sha256(ast.dump(node).encode()).hexdigest()
        if isinstance(node, ast.ClassDef) and node.name == 'Research':
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name in ('legacy_observations', 'observe', 'frame', 'pool'):
                    hashes['Research.'+fn.name] = hashlib.sha256(ast.dump(fn).encode()).hexdigest()
    assert hashes == original['feature_functions']
    verification = ROOT/'data/model_v1_best/verification.json'
    verified = json.loads(verification.read_text())
    assert len(verified['cells']) == 12 and all(r['features_exact'] and r['max_prediction_error'] == 0
                                               for r in verified['cells'].values())
    if not backup.exists():
        backup.write_text(json.dumps(original, indent=2)+'\n')
    updated = dict(original, files=current)
    new_tree.body = [n for n in new_tree.body if not isinstance(n, ast.FunctionDef) or n.name != 'fit']
    updated['model_v1_without_fit'] = hashlib.sha256(ast.dump(new_tree).encode()).hexdigest()
    updated['finalized_runtime_migration'] = dict(
        utc=dt.datetime.now(dt.timezone.utc).isoformat(), preserved_builders=functions,
        original_manifest=backup.name, verification_sha256=hashlib.sha256(verification.read_bytes()).hexdigest(),
        rationale='Legacy builders/imports/constants and Research observation functions are unchanged; new runtime routes are lazy and do not execute during observation generation.')
    pending = path.with_suffix('.tmp.json')
    pending.write_text(json.dumps(updated, indent=2)+'\n')
    pending.replace(path)
    print('Preserved compatible63GB observation cache with AST and exact raw-feature parity evidence')


if __name__ == '__main__':
    main()
