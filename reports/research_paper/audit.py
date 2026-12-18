"""Recheck the project split, clean predictions and descriptive comparisons. Run with the project .venv."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
dest = Path(__file__).resolve().parent
root = dest.parents[1]
src = root / 'data/processed/bci_iv_2a'
tables = root / 'results/tables'
meta = pd.read_csv(src / 'metadata_BCI_epochs.csv')
ids = [train_test_split(g.index.to_numpy(),test_size=.2,stratify=g['class'],random_state=42)
       for _,g in meta.groupby('participant')]
for j,part in enumerate(['train','test']):
    saved = np.load(src / f'{part}_indices.npy')
    derived = np.concatenate([pair[j] for pair in ids])
    assert set(derived)==set(saved) and len(derived)==len(saved)
    print(part, len(saved), 'same order', np.array_equal(saved,derived))
    if part=='test': test=saved
a = pd.read_csv(tables/'bci_combined_model_comparison.csv').set_index('model')
rows = {}
for k in a.index:
    slug = 'eegnet_test' if k=='EEGNet' else 'matched_'+k.lower()
    df = pd.read_csv(tables/f'bci_{slug}_predictions.csv').set_index('trial_index').loc[test]
    assert np.array_equal(df.true_class,meta.loc[test,'class'])
    assert np.array_equal(df.participant,meta.loc[test,'participant'])
    assert np.isclose(f1_score(df.true_class,df.predicted_class,average='macro'),a.loc[k,'macro_f1'])
    rows[k] = (df.true_class==df.predicted_class).groupby(df.participant).sum()
pd.DataFrame(rows).to_csv(dest/'correct_by_participant.csv')
cal = pd.read_csv(root/'results/shu/tables/shu_calibration_paired_improvements.csv')
cal.groupby(['representation','participant','calibration_fraction']).macro_f1.mean().unstack().mul(100).to_csv(dest/'calibration_points.csv')
x = pd.read_csv(tables/'bci_channel_degradation_per_mask.csv')
p = x.pivot(index=['channel_loss','mask_number'],columns='model',values='macro_f1')*100
print((p.Frequency_SVM_RBF-p.EEGNet).groupby(level=0).agg(['min','max','mean']))
print(p.idxmax(axis=1).value_counts())
p.to_csv(dest/'mask_points.csv')
