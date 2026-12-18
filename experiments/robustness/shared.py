"""Common experimental transformations. Labels are never passed to replacement functions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, recall_score
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
from eeg_project.models.classical import build_classical_model,fit_classical_model
from eeg_project.features.frequency import extract_bandpower_features
from eeg_project.preprocessing.noise import add_band_limited_gaussian_noise
out=root/'results/robustness_v2'
out.mkdir(parents=True,exist_ok=True)

def masks(seed,n,losses,count):
    rng=np.random.default_rng(seed)
    for k in losses:
        for i in range(count):
            yield k,i,np.sort(rng.choice(n,k,replace=False))

def missing_features(X,removed,fill):
    if X.ndim!=2 or X.shape[1]%2: raise ValueError('Expected paired mu and beta features')
    ix=np.asarray(removed,dtype=int)
    if np.any(ix<0) or np.any(ix>=X.shape[1]//2): raise ValueError('Unknown channel')
    cols=(2*ix[:,None]+np.arange(2)).ravel()
    result=X.copy()
    result[:,cols]=np.broadcast_to(fill,(X.shape[1],))[cols]
    return result

def bands(raw):
    x,names=extract_bandpower_features(raw,sfreq=250,nperseg=256,noverlap=128)
    assert names==[f'channel_{i}_{b}' for i in range(raw.shape[1]) for b in ('mu','beta')]
    return x

def fit(x,y):
    models={}
    for name in ['LDA','SVM_RBF']:
        m=build_classical_model(name,random_state=42)
        fit_classical_model(m,x,y)
        models[name]=m
    return models

def score(y,p):
    return dict(accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),
                macro_f1=f1_score(y,p,average='macro'),classes=len(np.unique(p)))

def recover(raw,removed,cov,alpha=.01):
    """Simultaneous linear prediction, uncentred second moment of filtered training samples."""
    ix=np.asarray(removed,dtype=int)
    keep=np.setdiff1d(np.arange(raw.shape[1]),ix)
    if not len(keep):raise ValueError('Need a retained electrode')
    if not len(ix):return raw.copy()
    gram=cov[np.ix_(keep,keep)]
    weight=np.linalg.solve(gram+alpha*np.eye(len(keep))*np.trace(gram)/len(keep),cov[np.ix_(keep,ix)]).T
    result=raw.copy()
    result[:,ix,:]=weight@raw[:,keep,:]
    return result
