"""Two test items as the graph model sees them: one node per Wikipedia edition, size = article length."""
import numpy as np, pandas as pd, networkx as nx, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
df = pd.read_parquet('cultural-items/data/dataset/updated_test.parquet')   # written by dataset.extract_dataset('test')
EDGES = [('enwiki','dewiki'),('enwiki','frwiki'),('dewiki','frwiki'),('frwiki','eswiki'),('frwiki','itwiki'),('eswiki','itwiki'),
         ('eswiki','ptwiki'),('ptwiki','arwiki'),('eswiki','jawiki'),('itwiki','ruwiki'),('itwiki','nlwiki')]   # Figure 4 of the report
G = nx.Graph(EDGES)
pos = {'enwiki':(0.15,1.0),'dewiki':(0.85,0.95),'frwiki':(0.5,0.6),'eswiki':(0.1,0.05),'itwiki':(0.9,0.05),'ptwiki':(-0.45,-0.05),
       'arwiki':(-0.9,-0.15),'jawiki':(-0.1,-0.6),'ruwiki':(1.4,0.05),'nlwiki':(1.15,-0.55)}
items = [('Q392','Bob Dylan'), ('Q374852','Glück auf (German miners\' greeting)')]
MAXL = max(df.loc[q][f'{n}_length'] for q, _ in items for n in G.nodes)   # longest article shown
for mode, surf, ink, ink2, edge, fill in [('light','#ffffff','#191919','#666666','#cfcfcf','#257de0'),
                                          ('dark','#191919','#efefef','#9c9c9c','#4a4a4a','#338ced')]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150); fig.patch.set_facecolor(surf)
    for ax, (qid, name) in zip(axes, items):
        r = df.loc[qid]; ax.set_facecolor(surf)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge, width=1.6)
        for n in G.nodes:
            L = r[f'{n}_length']; x, y = pos[n]
            if L > 0:
                ax.scatter(x, y, s=40 + 1400 * np.sqrt(L / MAXL), color=fill, zorder=3, edgecolors=surf, linewidths=1.5)
            else:
                ax.scatter(x, y, s=120, facecolors=surf, edgecolors=ink2, linewidths=1.2, linestyle='--', zorder=3)
            ax.text(x, y - 0.2, n.replace('wiki',''), ha='center', va='top', fontsize=9, color=ink if L > 0 else ink2)
        present = sum(r[f'{n}_length'] > 0 for n in G.nodes)
        ax.set_title(f'{name}\n{int(r.sitelinks_count)} Wikipedia editions in total, {present} of the 10 graph nodes',
                     color=ink, fontsize=10.5)
        ax.set_xlim(-1.15, 1.65); ax.set_ylim(-0.95, 1.25); ax.axis('off')
    fig.text(0.5, 0.02, 'node area grows with article length; dashed = no article in that edition', ha='center', color=ink2, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f'docs/media/wiki_graphs_{mode}.png', facecolor=surf); plt.close(fig)
print(max(df.loc[q][f'{n}_length'] for q,_ in items for n in G.nodes))
