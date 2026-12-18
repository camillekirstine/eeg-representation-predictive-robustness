"""Vector graphical abstract with the three-column structure of the earlier report."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle,Circle,Polygon,FancyArrowPatch,Arc
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[2]
folder=root/'reports/extended/figures'
folder.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(root/'results/validation/sessions_summary.csv').query("session=='E' and level==5")
def val(m,t):return d.query('model==@m and method==@t')['mean'].iloc[0]
sv='Frequency_SVM_RBF';net='EEGNet'
navy='#041d36';teal='#00484c';black='#272728';ink='#101d2a'
fig,ax=plt.subplots(figsize=(13.8,9.3))
fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,1380),ylim=(930,0),aspect='equal');ax.axis('off')
def box(x,y,w,h,fc,ec='none',r=17,lw=.85):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw))
def txt(x,y,t,size=13,c=ink,b=False,align='left'):
    ax.text(x,y,t,fontsize=size,color=c,weight='bold' if b else 'normal',ha=align,va='center',linespacing=1.27)
def line(x,y,u,v,c,lw=1):ax.plot([x,u],[y,v],c=c,lw=lw,solid_capstyle='round')
def dot(x,y,r,c):ax.add_patch(Circle((x,y),r,color=c))
def icon(x,y,k,c,bg,r=32):
    dot(x,y,r,bg)
    def L(a,b,u,v,w=2.6):line(x+a,y+b,x+u,y+v,c,w)
    def path(p):
        for a,b in zip(p,p[1:]):L(*a,*b)
    def ring(a,b,j):ax.add_patch(Circle((x+a,y+b),j,fill=False,ec=c,lw=2.5))
    if k=='wave':path([(-22,1),(-14,1),(-8,-11),(-1,15),(6,-18),(12,1),(21,1)])
    if k=='noise':
        for a,b in [(-15,-9),(-18,6),(-8,14),(0,0),(7,-14),(13,8),(18,-4),(5,17),(-6,-18)]:dot(x+a,y+b,3,c)
    if k=='mask':
        for a in [-13,0,13]:
            for b in [-13,0,13]:
                if a==b==0:L(-3,-3,3,3,2);L(-3,3,3,-3,2)
                else:dot(x+a,y+b,4,c)
    if k=='cross':
        path([(-18,-12),(-10,-12),(9,12),(18,12)]);path([(-18,12),(-10,12),(9,-12),(18,-12)])
        for a in [-12,12]:path([(13,a-5),(18,a),(13,a+5)])
    if k=='filter':path([(-18,-15),(18,-15),(4,1),(4,14),(-4,18),(-4,1),(-18,-15)])
    if k=='bars':
        for j,h in enumerate([8,17,12,25]):ax.add_patch(Rectangle((x-18+j*10,y+16-h),6,h,color=c))
        path([(-18,-7),(-6,-15),(1,-10),(14,-20)])
    if k=='net':
        pts=[(-15,-10),(-13,12),(2,-2),(14,-14),(15,12)]
        for p,q in [(0,2),(1,2),(2,3),(2,4),(0,1),(3,4)]:L(*pts[p],*pts[q],1.7)
        for a,b in pts:dot(x+a,y+b,5,c)
    if k=='shield':
        path([(-16,-11),(0,-18),(16,-11),(14,6),(0,19),(-14,6),(-16,-11)]);path([(-7,0),(-2,6),(8,-6)])
    if k=='target':
        ring(0,0,18);ring(0,0,10);dot(x,y,4,c)
    if k=='time':
        ring(0,0,17);path([(0,-10),(0,0),(10,5)])
    if k=='person':
        ring(0,-9,8);ax.add_patch(Arc((x,y+15),32,24,theta1=180,theta2=360,color=c,lw=2.6))
    if k=='bulb':
        ring(0,-4,12);L(-6,13,6,13);L(-3,18,3,18)
        for i in np.linspace(np.pi,2*np.pi,5):L(17*np.cos(i),-4+17*np.sin(i),22*np.cos(i),-4+22*np.sin(i),2)
    if k=='days':
        for a in [-9,9]:L(a,-17,a,-8)
        ax.add_patch(Rectangle((x-16,y-12),32,26,fill=False,ec=c,lw=2.2));L(-15,-3,15,-3)
        for a in [-8,1,9]:dot(x+a,y+6,2.4,c)
info=[(10,397,black,'wave','SIGNAL QUALITY\nCHALLENGES','What happens when the same\nrecording deteriorates?',[
('wave','Reference signal','22 EEG channels recorded\nduring motor imagery.'),
('noise','Added noise','Four signal-to-noise ratios\nfrom 20 dB to 0 dB.'),
('mask','Electrode loss','Remove 5, 11 or 16 channels\nusing known masks.'),
('cross','Combined faults','Add noise before removing\nthe selected channels.')]),
(453,448,teal,'filter','PROCESSING AND\nREPRESENTATION','How should a missing electrode\nenter the classifier?',[
('filter','Prepare the signal','Filter the recording and extract\ncue-aligned epochs.'),
('net','Handle missing channels','Leave zeros, replace band powers\nor estimate missing waveforms.'),
('bars','Classify the same trials','Apply LDA or SVM to band power\nor CSP features. EEGNet receives\nthe normalised waveforms.')]),
(949,421,navy,'shield','PREDICTIVE\nROBUSTNESS','Second session, five electrodes lost\nMean macro F1 on a 0–100 scale',[
('bars','Different treatments',f'SVM with mean fill   {val(sv,"mean"):.1f}\nEEGNet with zeros   {val(net,"zero"):.1f}'),
('net','Shared reconstruction',f'SVM   {val(sv,"ridge"):.1f}\nEEGNet   {val(net,"ridge"):.1f}'),
('target','Performance retained','Both models kept more than\n98% of their clean score.'),
('shield','Uncertainty','Seven of nine participants\nfavoured EEGNet after repair.')])]
for j,(x,w,c,s,title,sub,rows) in enumerate(info):
    box(x,10,w,654,'white',c);box(x,10,w,111,c);ax.add_patch(Rectangle((x,80),w,41,color=c))
    icon(x+59,65,s,c,'white',39);txt(x+119,65,title,17,'white',True)
    txt(x+w/2,159,sub,13.2,ink,False,'center');line(x+19,200,x+w-19,200,c,.7)
    for i,(sym,h,body) in enumerate(rows):
        if j==1:
            y=[270,415,574][i];bg=['#ecf5f5','#deeeee','#d0e6e6'][i]
            box(x+12,y-(58 if i<2 else 72),w-24,116 if i<2 else 145,bg)
            if i<2:ax.add_patch(FancyArrowPatch((x+w/2,y+58),(x+w/2,y+87),arrowstyle='simple',color=c,mutation_scale=20))
        else:
            y=258+i*114
            if i:line(x+19,y-57,x+w-19,y-57,'#acbac4',.8)
        icon(x+57,y,sym,c,['#eeeeee','#c1dddd','#dceaf6'][j],35)
        txt(x+105,y-(31 if j==1 and i==2 else 25),h,13.4,c,True)
        txt(x+105,y+14,body,12.3,ink)
for x in [407,901]:ax.add_patch(FancyArrowPatch((x+1,332),(x+45,332),arrowstyle='simple',color=black,mutation_scale=26))
box(10,683,1360,104,'white',teal);box(10,683,130,104,teal);ax.add_patch(Rectangle((90,683),50,104,color=teal))
icon(74,735,'bulb','white',teal)
txt(176,715,'KEY INSIGHT',16,teal,True);txt(364,715,'How I handled the missing channels changed which classifier scored higher.',15.2,navy,True)
line(176,735,284,735,teal,2)
txt(176,758,'The higher score after recovery and the smaller loss from baseline can belong to different models.',14.4,navy)
for x,s,h,a,c in [(14,'person','Participants','Nine people in both\nrecording sessions',teal),(338,'days','Held-out trials','522 on the first day\n2,592 on the second',teal),(681,'mask','Repeated conditions','30 masks per level\n20 noise draws',navy),(1042,'net','Training variability','Five additional\nEEGNet fits',navy)]:
    if x>14:line(x-8,819,x-8,899,'#a8b7be',1)
    icon(x+38,858,s,'white',c,32);txt(x+85,831,h,12.7,c,True);txt(x+85,875,a,12)
for ext in ['png','svg','pdf']:fig.savefig(folder/('graphical_abstract.'+ext),dpi=320)
fig.savefig('/private/tmp/check_graph.png',dpi=79)
