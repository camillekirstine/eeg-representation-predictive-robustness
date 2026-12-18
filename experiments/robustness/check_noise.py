"""Regression check of the noise generator and classifier against notebook 05."""
import bci as b
import numpy as np
import pandas as pd
original=pd.read_csv(b.ref/'bci_all_degradation_results.csv')
original=original[original.experiment=='band_limited_noise'].set_index(['model','snr_db'])
eps=b.add_band_limited_gaussian_noise(b.raw,snr_db=0,sfreq=250,frequency_range=(8.,30.),filter_order=4,random_state=42)-b.raw
for snr in [20,10,5,0]:
    b.evaluate(dict(condition='noise',level=snr,method='original'),b.raw+eps*10**(-snr/20))
for row in b.rows:
    ref=original.loc[(row['model'],row['level'])]
    for k in ['accuracy','balanced_accuracy','macro_f1']:
        np.testing.assert_allclose(row[k],ref[k],atol=1e-8)
print('All 20 original BCI noise scores matched on all three metrics.')
