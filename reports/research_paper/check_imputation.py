"""Run from project root with .venv/bin/python reports/research_paper/check_imputation.py."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
root = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
from eeg_project.models.classical import build_classical_model, fit_classical_model, predict_classical_model
from eeg_project.features.frequency import extract_bandpower_features
data = root/'data/processed/bci_iv_2a'
meta = pd.read_csv(data/'metadata_BCI_epochs.csv')
ids = np.load(data/'train_indices.npy')
test = np.load(data/'test_indices.npy')
train,_ = train_test_split(ids,test_size=.2,random_state=42,
    stratify=(meta.participant.astype(str)+'_'+meta['class'].astype(str)).iloc[ids])
y = np.load(data/'y_BCI_epochs.npy')
X = np.load(data/'X_BCI_frequency_features.npy')
raw = np.load(data/'X_BCI_epochs.npy', mmap_mode='r')[test]
reference = pd.read_csv(root/'results/tables/bci_channel_degradation_per_mask.csv').set_index(['model','channel_loss','mask_number'])
models = {}
for k in ['LDA','SVM_RBF']:
    model = build_classical_model(k,random_state=42)
    fit_classical_model(model,X[train],y[train])
    models['Frequency_'+k] = model
rows = []
rng = np.random.default_rng(42)
for loss,n in zip(['25%','50%','75%'],[5,11,16]):
    for mask in range(5):
        removed = np.sort(rng.choice(22,size=n,replace=False))
        epochs = raw.copy()
        epochs[:,removed,:] = 0
        features,names = extract_bandpower_features(epochs,sfreq=250,nperseg=256,noverlap=128)
        cols = [names.index(f'channel_{i}_{b}') for i in removed for b in ['mu','beta']]
        assert np.all(features[:,cols] == -12)
        for method in ['zeroed epochs','training mean']:
            if method == 'training mean':
                features[:,cols] = X[train][:,cols].mean(axis=0)
            for name,model in models.items():
                pred = predict_classical_model(model,features)
                f1 = f1_score(y[test],pred,average='macro')
                acc = accuracy_score(y[test],pred)
                if method=='training mean':
                    ref = reference.loc[(name,loss,mask)]
                    np.testing.assert_allclose([acc,f1],[ref.accuracy,ref.macro_f1],atol=1e-10)
                rows.append([name,loss,mask,method,acc,f1,len(np.unique(pred))])
scores = pd.DataFrame(rows,columns=['model','loss','mask','method','accuracy','macro_f1','classes_predicted'])
scores.to_csv(Path(__file__).with_name('imputation_check.csv'),index=False)
print(scores.groupby(['model','loss','method']).mean().to_string())
