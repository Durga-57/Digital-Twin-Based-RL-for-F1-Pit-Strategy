"""Build and export Kernel SHAP for all four neural Q outputs.

python -m engine.explainability --model-dir models
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import joblib
import numpy as np
import shap
import torch

from engine.f1_env import FEATURE_NAMES
from engine.train_rl import load_model
from src.research.data import ROOT, write_json


def shap_values(explainer, states, nsamples=128):
    values = explainer.shap_values(np.asarray(states,dtype=np.float32),nsamples=nsamples,
                                  l1_reg=0.,silent=True)
    # SHAP <0.45 returns a list of outputs; newer versions return [N,F,A].
    if isinstance(values,list):
        values = np.stack(values,axis=-1)
    return np.asarray(values)


def export(model_dir, background_size=32, samples=8, seed=42):
    if background_size<1 or samples<1:
        raise ValueError('Background and explanation sample counts must be positive')
    torch.set_num_threads(1)
    np.random.seed(seed)
    directory = Path(model_dir)
    target = directory/'shap_explainer.joblib'
    if target.exists():
        raise FileExistsError(f'Refusing to replace {target}')
    checkpoint = directory/'f1_dqn_model.pth'
    predictor,metadata = load_model(checkpoint)
    feature_names=metadata['feature_names']
    pool = np.load(directory/'training_background.npy',allow_pickle=False)
    if pool.ndim!=2 or pool.shape[1]!=len(feature_names) or not np.isfinite(pool).all():
        raise ValueError('Invalid training background data')
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(pool))
    size=min(background_size,max(1,len(pool)-samples))
    background=pool[order[:size]].copy()
    states=pool[order[size:size+samples]].copy()
    if len(states)==0:
        raise ValueError('Need separate observed states for SHAP verification')
    explainer=shap.KernelExplainer(predictor,background,feature_names=feature_names)
    values=shap_values(explainer,states)
    q=predictor(states)
    residual=np.abs(np.asarray(explainer.expected_value)+values.sum(axis=1)-q)
    if not np.isfinite(values).all() or residual.max()>=1e-6:
        raise ValueError(f'SHAP reconstruction failed: {residual.max()}')
    # SHAP 0.49 leaves a Cython memoryview in `ey` after evaluation. Export a
    # fresh equivalent explainer, not transient solve caches that cannot pickle.
    serializable=shap.KernelExplainer(predictor,background,feature_names=feature_names)
    bundle=dict(schema_version=1,explainer=serializable,background=background,
                feature_names=feature_names,normalization=metadata['normalization'],
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                shap_version=shap.__version__,q_units=metadata['q_units'],seed=seed)
    # Save temporarily, prove reload works, then publish the requested artifact.
    temp=target.with_suffix('.tmp')
    joblib.dump(bundle,temp,compress=3)
    loaded=joblib.load(temp)
    np.testing.assert_allclose(loaded['explainer'].model.f(states),q,atol=1e-7)
    reloaded_values=shap_values(loaded['explainer'],states[:1])
    np.testing.assert_allclose(np.asarray(loaded['explainer'].expected_value)+reloaded_values.sum(axis=1),
                               q[:1],atol=1e-6,rtol=0.)
    temp.replace(target)
    np.save(directory/'shap_background.npy',background)
    write_json(directory/'shap_verification.json',dict(checkpoint_sha256=bundle['checkpoint_sha256'],
                background_rows=len(background),explained_rows=len(states),features=feature_names,
                states=states.tolist(),q_values=q.tolist(),shap_values=values.tolist(),
                expected_values=np.asarray(explainer.expected_value).tolist(),
                max_additivity_error=float(residual.max()),reload_verified=True,
                scope='Raw Q-value attribution, not explanation of legality masks or causal effects; marginal feature substitutions may be unreachable states.'))
    print(f'Exported {target}; max reconstruction error {residual.max():.3g}',flush=True)
    return bundle


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',default=str(ROOT/'models'))
    parser.add_argument('--background-size',type=int,default=32)
    parser.add_argument('--samples',type=int,default=8)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    export(args.model_dir,args.background_size,args.samples,args.seed)
