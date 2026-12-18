from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[2]
v=root/'results/validation'
folder=root/'reports/extended/figures'
folder.mkdir(exist_ok=True,parents=True)
navy='#08243b';teal='#00756e'
plt.rcParams.update({'pdf.fonttype':42,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlecolor':navy,'axes.labelcolor':navy})
def save(f,name):
    for ext in ['png','svg','pdf']:f.savefig(folder/(name+'.'+ext),dpi=360,bbox_inches='tight',pad_inches=.09)
    plt.close(f)
d=pd.read_csv(v/'sessions_summary.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4.4))
for i,(field,title) in enumerate([('mean','A   Macro F1 (points)'),('retention','B   Clean score retained (%)')]):
    ax=axes[i]
    for m,c,marker in [('EEGNet',navy,'o'),('Frequency_SVM_RBF',teal,'s')]:
        for session in ['E','T']:
            a=d[(d.model==m)&(d.session==session)&d.method.isin(['clean','ridge'])].sort_values('level')
            ax.plot(a.level,a[field],color=c,lw=2,marker=marker,ms=6,mfc=c if session=='E' else 'white',ls='-' if session=='E' else '--',label=('EEGNet' if m=='EEGNet' else 'Frequency SVM')+' · '+session)
    ax.set_xticks([0,5,11,16]);ax.set_xlabel('Missing electrodes')
    ax.set_title(title,loc='left',pad=10)
    ax.set_ylim([(28,49),(65,103)][i]);ax.grid(axis='y',alpha=.25)
    ax.tick_params(length=0,pad=6)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncols=4,frameon=False)
fig.subplots_adjust(bottom=.27,wspace=.25)
save(fig,'scores_and_retention')
d=pd.read_csv(v/'points_E.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4.45),sharey=True)
for ax,k in zip(axes,[5,16]):
    def get(m,t):
        return d[(d.model==m)&(d.level==k)&(d.method==t)].loc[:,'A01':'A09'].mean()
    s='Frequency_SVM_RBF'
    a=get(s,'mean')-get('EEGNet','zero')
    b=get(s,'ridge')-get('EEGNet','ridge')
    ax.axvline(0,color='#687984',lw=1,ls='--')
    for j,(u,w) in enumerate(zip(a,b)):
        ax.plot([u,w],[j,j],lw=1.6,color='#a5b6bc')
    ax.scatter(a,range(9),color=navy,s=52,label='Mean fill vs zero',zorder=4)
    ax.scatter(b,range(9),color=teal,marker='D',s=44,label='Both reconstructed',zorder=5)
    ax.set_yticks(range(9),a.index);ax.set_title(str(k)+' missing electrodes',loc='left')
    ax.set_xlim(-30,25);ax.set_xticks([-30,-20,-10,0,10,20]);ax.tick_params(length=0,pad=6)
    ax.set_xlabel('Frequency SVM minus EEGNet (points)')
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncols=2,frameon=False)
fig.subplots_adjust(bottom=.27,wspace=.12)
save(fig,'later_participants')
