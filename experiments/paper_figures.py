"""Generate manuscript exhibits from the validated experimental records. Run from the project root."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import train_test_split
root=Path(__file__).resolve().parents[1]
src=root/'results/robustness_v2'
data=root/'data/processed/bci_iv_2a'
out=root/'reports/final/figures'
out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})
navy='#163553';green='#00776D';red='#B24924';muted='#465D71';line='#BBCCD3'
sea='#E2F3EF';pale='#E9F0F6';warm='#FBEEE8'
def export(f,name):
    for fmt in ['png','pdf','svg']:
        f.savefig(out/(name+'.'+fmt),dpi=450,facecolor='white',bbox_inches='tight',pad_inches=.08)
    plt.close(f)
def canvas(height):
    global ax
    f=plt.figure(figsize=(10,height))
    ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,10),ylim=(height,0));ax.axis('off')
    return f
def write(x,y,t,size=12,c=navy,b=False,align='center'):
    ax.text(x,y,t,fontsize=size,ha=align,va='center',color=c,weight='bold' if b else 'normal',linespacing=1.35)
def box(x,y,w,h,fc=pale):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor='none'))
def arrow(a,b,c=muted):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,color=c,linewidth=1.35,shrinkA=1,shrinkB=1))
def rule(x1,x2,y,c=line):
    ax.plot([x1,x2],[y,y],lw=1,c=c)
def node(x,y,w,h,title,body,fc=pale,c=navy):
    box(x,y,w,h,fc);write(x+w/2,y+.24,title,12,c,True)
    write(x+w/2,y+h*.66,body,11,navy)
def get(r):return pd.read_csv(src/(r+'.csv'))
def abstract():
    f=canvas(7.05)
    write(0,.24,'How missing electrodes change the model ranking',19,navy,True,'left')
    write(0,.68,'BCI IV-2a    /    9 participants    /    522 held-out trials    /    30 masks per level',12,muted,False,'left')
    rule(0,10,1.02)
    write(0,1.36,'Five of 22 electrodes removed',15,navy,True,'left')
    write(10,1.36,'Mean pooled macro F1 on a 0–100 scale',11,muted,False,'right')
    scores=get('bci_summary').query("condition=='loss' and level==5").set_index(['model','method']).pooled
    model=['Frequency_SVM_RBF','EEGNet']
    for i,(label,methods) in enumerate([('Different treatment for each model',['mean','floor']),('Same reconstructed signals for both models',['ridge','ridge'])]):
        y=1.95+i*1.82
        write(.05,y,label,13,navy,True,'left')
        for j,(nm,clr) in enumerate([('Frequency SVM',green),('EEGNet',navy)]):
            val=scores[model[j],methods[j]]
            y0=y+.51+j*.52
            write(.05,y0,nm,12,clr,True,'left')
            write(1.95,y0,['Mean log power','Zeroed signal'][j] if i==0 else 'Ridge estimate',11,muted,False,'left')
            box(3.83,y0-.15,5.25,.3,'#EFF3F5');box(3.83,y0-.15,5.25*val/50,.3,clr)
            write(9.92,y0,f'{val:.1f}',14,clr,True,'right')
    for num in range(0,51,10):write(3.83+5.25*num/50,5.22,str(num),10,muted)
    rule(0,10,5.52)
    write(0,5.91,'The same test trials gave opposite rankings.',15,navy,True,'left')
    write(0,6.51,'The classifier weights stayed fixed. Changing the treatment of the missing waveforms\nreversed the average ranking at five and eleven missing electrodes.',12,muted,False,'left')
    export(f,'graphical_abstract')
def architecture():
    f=canvas(7.48)
    node(0,0,10,.88,'BCI IV-2a recordings','22 EEG channels at 250 Hz   →   8–30 Hz filtering   →   2,592 cue-aligned epochs')
    arrow((2.32,.89),(2.32,1.25));arrow((7.68,.89),(7.68,1.25))
    node(0,1.26,4.65,1.13,'Development trials','1,656 for fitting, 414 for validation\nValidation selects the EEGNet checkpoint',sea,green)
    node(5.35,1.26,4.65,1.13,'Held-out trials','522 epochs from the same nine people\nApply noise or a known electrode mask')
    arrow((2.32,2.4),(2.32,2.8));arrow((7.68,2.4),(7.68,2.8))
    node(0,2.81,4.65,1.16,'Estimate from training data','Band-power summaries, CSP, scaling,\nridge weights and classifier parameters',sea,green)
    node(5.35,2.81,4.65,1.16,'Prepare evaluation inputs','Keep the measured signal, zero channels\nor reconstruct them from retained channels')
    for x in [2.32,7.68]:ax.plot([x,x],[3.97,4.29],color=muted,lw=1.3)
    rule(1.56,8.44,4.29,muted)
    for x in [1.56,5,8.44]:arrow((x,4.29),(x,4.65))
    node(0,4.66,3.12,1.35,'Band power','44 features, optional fill\nLDA or RBF SVM')
    node(3.44,4.66,3.12,1.35,'Spatial filters','Six CSP features\nLDA or RBF SVM')
    node(6.88,4.66,3.12,1.35,'Temporal input','Normalised epochs\nEEGNet')
    for x in [1.56,5,8.44]:arrow((x,6.02),(x,6.48))
    node(0,6.5,10,.94,'Compare decisions on the same trials','Macro F1, balanced accuracy, class counts and paired participant differences',sea,green)
    export(f,'pipeline_architecture')
def transform():
    ids=np.load(data/'train_indices.npy')
    meta=pd.read_csv(data/'metadata_BCI_epochs.csv')
    tr,_=train_test_split(ids,test_size=.20,random_state=42,stratify=(meta.participant+'_'+meta['class']).iloc[ids])
    x=np.load(data/'X_BCI_frequency_features.npy')[tr]
    col=6
    m=x[:,col:col+2].mean(0);sd=x[:,col:col+2].std(0)
    z=(-12-m)/sd
    f=canvas(5.22)
    node(0,0,2.68,1.13,'Channel index 3','675 samples\nset to zero')
    node(3.12,0,3.12,1.13,'Welch band powers','Mu = 0\nBeta = 0')
    node(6.68,0,3.32,1.13,'Lower bound before log','log₁₀(10⁻¹²) = −12\nfor both features')
    arrow((2.69,.55),(3.1,.55));arrow((6.25,.55),(6.66,.55))
    ax.plot([8.34,8.34,2.4],[1.13,1.47,1.47],color=muted,lw=1.3)
    for xo in (2.4,7.6):arrow((xo,1.47),(xo,1.84))
    for j,(name,feat,std,clr,fill) in enumerate([
        ('Retain the numerical floor','−12.00     −12.00',f'{z[0]:.2f}     {z[1]:.2f}',red,warm),
        ('Use training means',f'{m[0]:.2f}     {m[1]:.2f}','0.00      0.00',green,sea)]):
        x0=5.2*j;box(x0,1.86,4.8,2.55,fill)
        write(x0+2.4,2.22,name,14,clr,True)
        write(x0+2.4,2.69,'Mu and beta log power',11,muted)
        write(x0+2.4,3.03,feat,14,navy,True)
        write(x0+2.4,3.56,'After SVM standardisation',11,muted)
        write(x0+2.4,3.98,std,15,clr,True)
    write(5,4.87,'The other 42 coordinates are unchanged in this single-channel example.',11.5,muted)
    export(f,'missing_channel')
    pd.DataFrame({'band':['mu','beta'],'mean':m,'sd':sd,'z_floor':z}).to_csv(out/'feature_example.csv',index=False)
def people():
    a=get('participant_points')
    rows=[];names=[]
    for model in ['Frequency_SVM_RBF','EEGNet']:
        x=a[a.model==model]
        for method,k in [('original',0),('ridge',5),('ridge',11),('ridge',16)]:
            v=x[(x.condition!='noise')&(x.method==method)&(x.level==k)].iloc[:,5:]
            assert len(v)==(30 if k else 1)
            rows.append(v.mean());names.append(f'{model}_{k}')
    data=pd.DataFrame(rows,index=names).T
    data.to_csv(out/'participant_absolute.csv')
    f,axs=plt.subplots(1,2,figsize=(10,5.15),sharey=True,layout='constrained')
    cmap=LinearSegmentedColormap.from_list('scores',['#f2f7f9','#a8dcd3','#21867f','#113450'])
    for j,ax in enumerate(axs):
        v=data.values[:,j*4:j*4+4]
        ax.imshow(v,aspect='auto',cmap=cmap,vmin=0,vmax=75)
        ax.set_title(['Frequency SVM','EEGNet'][j],fontweight='bold',loc='left',color=navy,pad=12)
        ax.set_xticks(range(4),['Clean','5 lost','11 lost','16 lost']);ax.xaxis.tick_top()
        ax.set_yticks(range(9),data.index);ax.tick_params(length=0,pad=6)
        for i,k in np.ndindex(v.shape):ax.text(k,i,f'{v[i,k]:.1f}',ha='center',va='center',color='white' if v[i,k]>44 else navy)
        for sp in ax.spines.values():sp.set_visible(False)
    export(f,'participant_absolute')
    cal=pd.read_csv(root/'reports/research_paper/calibration_points.csv')
    f,ax=plt.subplots(figsize=(9.9,3.8),layout='constrained')
    for key,c,marker,d in [('Frequency',green,'o',-.1),('CSP',red,'D',.1)]:
        a=cal[cal.representation==key]
        ax.scatter(a['0.3'],np.arange(5)+d,label=key,s=61,color=c,marker=marker)
        for i,v in enumerate(a['0.3']):ax.text(v+.24,i+d,f'{v:+.2f}',color=c,va='center',fontsize=10)
    ax.set_yticks(range(5),a.participant);ax.invert_yaxis();ax.set_xlim(-2.2,12.1);ax.set_xticks(range(-2,13,2))
    ax.axvline(0,color=muted,lw=1);ax.grid(axis='x',alpha=.15);ax.legend(loc='upper right',frameon=False)
    ax.set_xlabel('Change in macro F1 after 30% calibration (points)')
    export(f,'shu_participants')

def separation():
    sep=get('separation').query("method=='original'")
    scores=get('bci').query("method=='original' and model in ['CSP_SVM_RBF','Frequency_SVM_RBF']")
    f,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for feature,col,m in [('CSP',navy,'s'),('Frequency',green,'o')]:
        for i,series in enumerate([sep,scores[scores.model==feature+'_SVM_RBF']]):
            field=feature if i==0 else 'macro_f1'
            value=[series[series.condition=='clean'][field].values]
            for level in [20,10,5,0]:
                v=series[(series.condition=='noise')&(series.level==level)][field].values
                assert len(v)==20
                value.append(v)
            scale=1 if i==0 else 100
            means=np.array([v.mean() for v in value])*scale
            spread=np.array([v.std(ddof=1) if len(v)>1 else 0 for v in value])*scale
            axs[i].errorbar(range(5),means,yerr=spread,label=feature,color=col,marker=m,capsize=3,lw=2)
    for i,ax in enumerate(axs):
        ax.set_title(['A   Class separation','B   SVM performance'][i],loc='left',color=navy,weight='bold',pad=10)
        ax.set_xticks(range(5),['Clean','20 dB','10 dB','5 dB','0 dB'])
        ax.set_ylabel(['Median variance ratio','Macro F1 (points)'][i])
        ax.set_ylim(0,[.040,50][i]);ax.grid(axis='y',alpha=.25)
    axs[0].legend(frameon=False,loc='lower left',ncol=2)
    export(f,'separation_performance')

if __name__=='__main__':
    abstract();architecture();transform();people();separation()
