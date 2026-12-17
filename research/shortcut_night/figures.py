"""Rebuild report figures from the public tables alone."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = ['#176764','#ce6d32','#545998']
SEEDS = ['s42','s137','s3072']
STEPS = [0,100,500,1000,2000,4000]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titlelocation':'left','axes.titleweight':'bold','text.color':'#162b3a',
                     'xtick.color':'#405465','ytick.color':'#405465'})

def curves(root):
    tab = pd.read_csv(root/'main.csv')
    a = tab[(tab.arm=='A') & (tab.layer=='mean')]
    geo = pd.read_csv(root/'geo1.csv')
    a = pd.concat([a,geo[(geo.arm=='A')&(geo.layer=='mean')&(geo.metric=='union_delta')]])
    fig,axes = plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
    for ax,metric,title in zip(axes.flat,['other_delta','skill','hother_corrected','union_delta'],
                              ['Wrong person minus true loss','Skill vs joint position template',
                               'Hidden swap, template adjusted','Guard minus random deletion']):
        v = a[a.metric==metric].set_index('step').reindex(STEPS)
        for s,col in zip(SEEDS,COLORS):
            ax.plot(range(6),v[s],'o-',color=col,lw=1.7,ms=4,label=s[1:])
        ax.set_xticks(range(6),STEPS)
        ax.axhline(0,color='#8e9ba2',lw=.65)
        ax.set_title(title,pad=10)
        ax.grid(axis='y',alpha=.15)
    axes[0,0].legend(frameon=False,ncol=3,loc='lower right',title='Seed')
    fig.supxlabel('Pretraining step (categorical spacing)',fontsize=10)
    fig.savefig(root/'trajectory.png',dpi=170)
    plt.close(fig)
    h = tab[tab.step.isin([0,4000]) & (tab.arm=='A') & (tab.layer!='mean')]
    fig,axes = plt.subplots(2,2,figsize=(10,6.7),layout='constrained')
    for ax,k,title in zip(axes.flat,['other_delta','other_cos','other_center','hother_corrected'],
                          ['Mismatch loss increment','Wrong-person cosine','After template subtraction','Adjusted hidden swap']):
        v = h[h.metric==k].set_index(['step','layer'])[SEEDS]
        x = np.vstack([v.loc[(t,str(l))].to_numpy() for t in (0,4000) for l in (3,6,9,12)]).reshape(2,4,3).transpose(0,2,1).reshape(6,4)
        m = abs(x).max()
        ax.imshow(x,cmap='RdBu_r',vmin=-m,vmax=m,aspect='auto')
        for (i,j),value in np.ndenumerate(x):
            ax.text(j,i,f'{value:.3f}',ha='center',va='center',color='white' if abs(value)>.55*m else '#18283a')
        ax.set_yticks(range(6),[str(t)+' / '+s[1:] for t in (0,4000) for s in SEEDS])
        ax.set_xticks(range(4),['L3','L6','L9','L12'])
        ax.axhline(2.5,lw=2,color='white')
        ax.set_title(title,pad=9)
    fig.supylabel('Step / seed',fontsize=10)
    fig.savefig(root/'layers.png',dpi=170)
    plt.close(fig)

def forest(root):
    z = pd.read_csv(root/'transfer_paired.csv')
    z = z[(z['head']=='Z12') & (z.budget=='16')]
    comps = ['R-A','G-Q','RG-RQ','RG-A','interaction','RMS-A','Fixed-Anew']
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout='constrained',sharex=True)
    for ax,task,title in zip(axes.flat,['eyes','sleep','mi','words'],['Eyes','Sleep','Left / right (diagnostic)','Visual words']):
        for j,t in enumerate([1000,4000]):
            names = [k+'host' if t==4000 and k.endswith('-A') else k for k in comps]
            d = z[(z.task==task)&(z.step==t)].set_index('comparison').reindex(names)
            ax.errorbar(d['mean'],np.arange(len(d))+.24*j-.12,xerr=[d['mean']-d.low,d.high-d['mean']],
                        fmt='o',ms=4,color=COLORS[j],capsize=2,label=str(t))
        ax.set_yticks(range(len(comps)),comps)
        ax.invert_yaxis()
        ax.axvline(0,color='#51687a',lw=.8)
        ax.grid(axis='x',alpha=.15)
        ax.set_title(title)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',frameon=False,ncol=2,fontsize=9,
               title='A denotes historical A at 1000 and paired Ahost at 4000. Fixed uses a fresh paired Anew.')
    fig.supxlabel('Paired BA change (percentage points), 16 labels per class, participant bootstrap 95% intervals',fontsize=10)
    fig.savefig(root/'transfer.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':
    folder = Path(sys.argv[1])
    curves(folder)
    forest(folder)
