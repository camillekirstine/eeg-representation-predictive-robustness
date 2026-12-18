"""Rebuild descriptive results, participant contrasts, uncertainty plots and data checks."""
from shared import *
import hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.right':False,'axes.spines.top':False})
names={'Frequency_SVM_RBF':'Frequency SVM','Frequency_LDA':'Frequency LDA','CSP_SVM_RBF':'CSP SVM',
       'CSP_LDA':'CSP LDA','EEGNet':'EEGNet'}
def save(fig,key):
    fig.tight_layout()
    for ext in ('pdf','png'):
        fig.savefig(out/f'{key}.{ext}',dpi=400,bbox_inches='tight')
    plt.close(fig)

def partition_scores(pred,truth,people):
    """F1 per person and prediction row, class axis always includes all four classes."""
    scores=[]
    for person in np.unique(people):
        use=people==person
        y=truth[use];p=pred[:,use]
        assert len(np.unique(y))==4
        scores.append(np.mean([200*((p==k)&(y==k)).sum(1)/((p==k).sum(1)+(y==k).sum()) for k in range(4)],axis=0))
    return np.array(scores).T

def compare(a,b,rng):
    # The same participant and draw are paired across both sides of every contrast.
    diff=a-b
    n,m=diff.shape
    subject=rng.integers(0,m,(10000,1,m))
    draw=rng.integers(0,n,(10000,n,1))
    boot=diff[draw,subject].mean((1,2))
    lo,hi=np.percentile(boot,[2.5,97.5])
    return dict(mean=diff.mean(),lo=lo,hi=hi,positive=(diff.mean(0)>0).sum())

def analyse():
    x=pd.read_csv(out/'bci.csv')
    s=pd.read_csv(out/'shu.csv')
    assert len(x)==1665 and len(s)==120
    assert not x.duplicated(['condition','level','method','model','draw']).any()
    assert x.groupby(['condition','level','draw']).electrodes.nunique().max()==1
    z=np.load(out/'bci_predictions.npz')
    pp=z['participant']
    pred=z['p'];y=z['y']
    assert pred.shape==(len(x),522) and len(np.unique(pp))==9
    np.testing.assert_allclose((pred==y).mean(axis=1),x.accuracy)
    np.testing.assert_allclose(partition_scores(pred,y,np.zeros(len(y)))[:,0],100*x.macro_f1)
    w=np.load(out/'shu_predictions.npz')
    assert len(w['trial'])==2330
    for i,r in s.iterrows():
        p=w[str(i)]
        assert (p==1).sum()==r.class1
        np.testing.assert_allclose(f1_score(w['y'],p,average='macro'),r.macro_f1)
    (s.groupby(['model','snr','removed','method']).agg(f1=('macro_f1','mean'),
     ba=('balanced_accuracy','mean'),single=('classes',lambda a:(a==1).sum()),
     recall1=('recall1','mean'),recall2=('recall2','mean'))).to_csv(out/'shu_summary.csv')
    keys=['condition','level','method','model']
    a=partition_scores(pred,y,pp)
    individuals=pd.concat([x[keys+['draw']],pd.DataFrame(a,columns=np.unique(pp))],axis=1)
    individuals.to_csv(out/'participant_points.csv',index=False)
    x['individual_f1']=a.mean(1)
    x['points']=x.macro_f1*100
    summary=x.groupby(keys).agg(pooled=('points','mean'),sd=('points','std'),person_mean=('individual_f1','mean'),
           balanced=('balanced_accuracy','mean'),constant=('classes',lambda a:(a==1).sum()),n=('points','size'))
    summary.to_csv(out/'bci_summary.csv')
    diag=pd.read_csv(out/'kernel.csv')
    diag.groupby(['level','method']).mean(numeric_only=True).to_csv(out/'kernel_summary.csv')
    sep=pd.read_csv(out/'separation.csv')
    sep.groupby(['condition','level','method'])[['Frequency','CSP']].mean().to_csv(out/'separation_summary.csv')
    rng=np.random.default_rng(20261222)
    contrasts=[];subject=[]
    def pair(kind,level,label,left,right):
        def data(spec):
            key,method=spec
            subset=x[(x.condition==kind)&(x.level==level)&(x.model==key)&(x.method==method)].sort_values('draw')
            assert np.array_equal(subset.draw,np.arange(30 if kind=='loss' else 20))
            return a[subset.index]
        l,r=data(left),data(right)
        info=dict(condition=kind,level=level,contrast=label)
        contrasts.append(dict(**info,**compare(l,r,rng)))
        subject.append(dict(**info,**dict(zip(np.unique(pp),(l-r).mean(0)))))
    f='Frequency_SVM_RBF'
    for k in [5,11,16]:
        pair('loss',k,'SVM mean minus floor',(f,'mean'),(f,'floor'))
        pair('loss',k,'SVM mean minus median',(f,'mean'),(f,'median'))
        pair('loss',k,'SVM mean minus EEGNet zero',(f,'mean'),('EEGNet','floor'))
        pair('loss',k,'SVM minus EEGNet both ridge',(f,'ridge'),('EEGNet','ridge'))
        for m,label in names.items():
            pair('loss',k,label+' ridge minus zero',(m,'ridge'),(m,'floor'))
    for snr in [20,10,5,0]:
        pair('noise',snr,'EEGNet minus frequency LDA',('EEGNet','original'),('Frequency_LDA','original'))
    pd.DataFrame(contrasts).to_csv(out/'paired_intervals.csv',index=False)
    pd.DataFrame(subject).to_csv(out/'paired_by_person.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
    for ax,method,title in zip(axes,['floor','ridge'],['A   Zeroed waveforms','B   Shared ridge reconstruction']):
        for (m,name),col,marker in zip(names.items(),['#00736b','#519570','#a44114','#d78a1f','#253858'],['o','^','D','s','P']):
            clean=summary.loc[('clean',0,'original',m),'pooled']
            v=[summary.loc[('loss',k,method,m),'pooled'] for k in [5,11,16]]
            ax.plot([0,5,11,16],[clean]+v,label=name,c=col,marker=marker,lw=2,ls='--' if name.endswith('LDA') else '-')
        ax.set_xticks([0,5,11,16]);ax.set_xlabel('Electrodes removed')
        ax.set_title(title,loc='left',weight='bold')
        ax.set_ylim(0,51);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Macro F1 (points)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,-.09))
    save(fig,'shared_recovery')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    for ax,tag,title in zip(axes,['SVM mean minus EEGNet zero','SVM minus EEGNet both ridge'],['A   Mean fill versus zeroed EEG','B   Shared reconstruction']):
        vals=np.array([[r[k] for k in np.unique(pp)] for r in subject if r['contrast']==tag])
        for j,(n,c,m) in enumerate(zip([5,11,16],['#126b69','#26364d','#bf5c28'],['o','s','^'])):
            ax.scatter(vals[j],np.arange(9)+(j-1)*.18,c=c,marker=m,label=f'{n} removed',s=30)
        ax.set_title(title,loc='left',weight='bold')
        ax.axvline(0,c='#777',lw=1);ax.set_yticks(range(9),np.unique(pp));ax.grid(axis='x',alpha=.2)
        ax.set_xlabel('Frequency SVM minus EEGNet (points)')
    limit=max(abs(v) for ax in axes for v in ax.get_xlim())
    for ax in axes:ax.set_xlim(-limit,limit)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.065))
    save(fig,'participant_contrasts')
    transfer=pd.read_csv(out/'transfer.csv')
    t=np.load(out/'transfer_predictions.npz')
    assert len(transfer)==1638 and t['p'].shape==(1638,288)
    np.testing.assert_allclose((t['p']==t['labels'][t['trial']]).mean(1),transfer.accuracy)
    (transfer.groupby(['person','model','method']).macro_f1.mean().unstack()*100).to_csv(out/'transfer_by_person.csv')
    manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*sorted(Path(__file__).parent.glob('*.py')),*sorted(out.glob('*.csv')),*sorted(out.glob('*.npz')),
          *sorted((root/'results/models').glob('*.*'))] if not p.name.startswith('.')}
    (out/'checksums.json').write_text(json.dumps(manifest,indent=2))
    print('Verified all saved prediction rows and rebuilt tables and figures.')
if __name__=='__main__':analyse()
