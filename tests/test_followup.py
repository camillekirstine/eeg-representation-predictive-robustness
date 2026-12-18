"""Invariants for the follow-up, including equivalence of both degradation paths."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/robustness'))
from shared import masks, missing_features, recover, bands, add_band_limited_gaussian_noise

@pytest.fixture
def signal():
    return np.random.default_rng(42).normal(size=(6,6,675))

@pytest.mark.parametrize('snr',[None,5,20])
@pytest.mark.parametrize('replace',[True,False])
def test_masked_signal_and_masked_features_agree(signal,snr,replace):
    train=signal[:3]
    test=signal[3:]
    if snr is not None:
        test=add_band_limited_gaussian_noise(test,snr_db=snr,sfreq=250,random_state=42)
    zero=test.copy()
    zero[:,[1,4],:]=0
    direct=bands(zero)
    fill=bands(train).mean(axis=0) if replace else -12.
    if replace:
        direct[:,[2,3,8,9]]=fill[[2,3,8,9]]
    calculated=missing_features(bands(test),[1,4],fill)
    np.testing.assert_allclose(direct,calculated,atol=1e-10)

def test_reconstruction_uses_only_remaining_channels(signal):
    cov=np.eye(6)
    cov[0,1]=cov[1,0]=.7
    a=recover(signal,[0],cov)
    signal[:,0]=np.nan
    np.testing.assert_array_equal(a,recover(signal,[0],cov))
    np.testing.assert_array_equal(a[:,1:],signal[:,1:])
    np.testing.assert_allclose(a[:,0],signal[:,1]*.7/1.01)

def test_no_loss_is_identity(signal):
    x=bands(signal)
    np.testing.assert_array_equal(x,missing_features(x,[],np.inf))
    np.testing.assert_array_equal(signal,recover(signal,[],np.eye(6)))

def test_training_only_fill(signal):
    features=bands(signal)
    original=features.copy()
    actual=missing_features(features,[2],np.arange(12))
    np.testing.assert_array_equal(features,original)
    original[:,4:6]=[4,5]
    np.testing.assert_array_equal(actual,original)
    with pytest.raises(ValueError):missing_features(features,[-1],0)

def test_masks_reproduce_notebook_order():
    seq=list(masks(42,22,[5,11,16],5))
    assert len(seq)==15
    rng=np.random.default_rng(42)
    for k,i,ix in seq:
        np.testing.assert_array_equal(ix,np.sort(rng.choice(22,k,replace=False)))
