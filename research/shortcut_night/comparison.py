"""Juxtapose mechanism and transfer, keeping each axis in its own units."""
from figures import *

def plot(root):
    rows = [('main_paired','hother_corrected','Hidden preference (loss)'),
            ('geo1_paired','union_delta','Guard dependence (loss)'),
            ('state_paired',None,'Eyes and sleep (pp)'),
            ('transfer_paired','words','Visual words (pp)')]
    fig,axes = plt.subplots(2,2,figsize=(10.5,6.8),layout='constrained')
    for ax,(name,metric,title) in zip(axes.flat,rows):
        z = pd.read_csv(root/(name+'.csv'))
        if metric=='words':
            z = z[(z.task==metric)&(z['head']=='Z12')&(z.budget=='16')]
        elif metric:
            z = z[z.metric==metric]
        z = z.set_index(['step','comparison'])
        for i,k in enumerate(['G-Q','R-A','RG-RQ']):
            v = z.loc[[(t,'R-Ahost' if t!=1000 and k=='R-A' else k) for t in (1000,2000,4000)]]
            x = np.arange(3)+(i-1)*.12
            ax.errorbar(x,v['mean'],yerr=[v['mean']-v.low,v.high-v['mean']],lw=1.6,fmt='o-',
                        color=COLORS[i],label=k,ms=4,capsize=3)
        ax.axhline(0,color='#51687a',lw=.8)
        ax.set_xticks(range(3),['1000','2000','4000'])
        ax.set_xlim(-.35,2.35)
        ax.set_title(title,pad=8)
        ax.grid(axis='y',alpha=.15)
    axes[0,0].legend(frameon=False,ncol=3,fontsize=8)
    fig.supxlabel('Training step. A switches to Ahost after 1000. Intervals resample participants, conditional on seeds.',fontsize=10)
    fig.savefig(root/'mechanism.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':
    plot(Path(sys.argv[1]))
