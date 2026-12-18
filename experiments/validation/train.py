"""Repeat the original notebook's exact training cells under five new training seeds."""
import json,sys,torch,numpy as np,pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
data=root/'data/processed/bci_iv_2a'
ids=np.load(data/'train_indices.npy')
test_indices=np.load(data/'test_indices.npy')
meta=pd.read_csv(data/'metadata_BCI_epochs.csv')
eegnet_train_indices,eegnet_val_indices=train_test_split(ids,test_size=.2,random_state=42,stratify=(meta.participant+'_'+meta['class']).iloc[ids])
X_epochs=np.load(data/'X_BCI_epochs.npy',mmap_mode='r')
y_labels=np.load(data/'y_BCI_epochs.npy')
cells=json.loads(next((root/'notebooks').glob('04_*.ipynb')).read_text())['cells']
def display(*a):pass
for i in [22,23]:exec(''.join(cells[i]['source']))
for seed in range(43,48):
    METRICS_PATH=root/'results/validation'/str(seed)
    if (METRICS_PATH/'weights.pt').exists():continue
    print('Training seed',seed)
    for i in [24,25]:
        src=''.join(cells[i]['source'])
        if i==24:assert 'EEGNET_RANDOM_STATE = 42' in src
        exec(src.replace('EEGNET_RANDOM_STATE = 42',f'EEGNET_RANDOM_STATE = {seed}'))
    torch.save(eegnet_model.cpu().state_dict(),METRICS_PATH/'weights.pt')
    (METRICS_PATH/'selected.txt').write_text(str(best_epoch))
