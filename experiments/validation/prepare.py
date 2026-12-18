from pathlib import Path
import numpy as np,pandas as pd,sys,zipfile,io,hashlib
from scipy.io import loadmat
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
from eeg_project.data.loading import load_raw_recording
from eeg_project.preprocessing.discontinuities import detect_recording_discontinuities
from eeg_project.preprocessing.filtering import filter_valid_segments
from eeg_project.preprocessing.epoching import extract_eeg_epochs
from eeg_project.config import DATASETS
out=root/'results/validation'
z=out/'true_labels.zip'
print(hashlib.sha256(z.read_bytes()).hexdigest())
archive=zipfile.ZipFile(z)
mapping=DATASETS['BCI_IV_2a']['class_mapping']
t=pd.read_csv(root/'data/processed/bci_iv_2a/metadata_BCI_epochs.csv')
xx=[];mm=[]
for i in range(1,10):
    pid=f'A{i:02}'
    def labels(letter):
        a=loadmat(io.BytesIO(archive.read(pid+letter+'.mat')))['classlabel'].ravel().astype(int)
        assert np.array_equal(np.bincount(a),[0,72,72,72,72])
        return np.array([mapping[768+int(v)] for v in a])
    np.testing.assert_array_equal(labels('T'),t.loc[t.participant==pid,'class'])
    r=load_raw_recording(root/f'data/raw/bci_iv_2a/{pid}E.gdf')
    assert r.info['sfreq']==250
    channels=[v for v in r.ch_names if v.startswith('EEG-')]
    assert channels==[v for v in load_raw_recording(root/f'data/raw/bci_iv_2a/{pid}T.gdf').ch_names if v.startswith('EEG-')]
    eeg=r.get_data(picks=channels)*1e6
    eog=r.get_data(picks=[v for v in r.ch_names if v.startswith('EOG-')])*1e6
    _,ok=detect_recording_discontinuities(eeg_data=eeg,eog_data=eog)
    f,mask,_=filter_valid_segments(eeg_data=eeg,sfreq=250,valid_mask=ok,frequency_range=(8.,30.),filter_order=4,edge_guard_seconds=1.)
    a=pd.DataFrame(dict(onset=r.annotations.onset,description=r.annotations.description))
    cues=a[a.description=='783'].onset.values
    assert len(cues)==288 and np.all(np.diff(cues)>0)
    x,_,m=extract_eeg_epochs(eeg_data=f,valid_mask=mask,annotations=a,sfreq=250,participant=pid,epoch_tmin=1.3,epoch_tmax=4.,cue_labels={'783':'unknown'})
    assert x.shape==(288,22,675) and np.isfinite(x).all()
    np.testing.assert_array_equal(m.cue_onset,cues)
    m['class']=labels('E')
    print(pid,x.shape,x.dtype)
    xx.append(x);mm.append(m)
np.save(out/'sessions.npy',np.concatenate(xx))
pd.concat(mm,ignore_index=True).to_csv(out/'session_trials.csv',index=False)
