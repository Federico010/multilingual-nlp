"""
Animated hero: three items as the graph model sees them, one node per Wikipedia edition (area = article length),
filled in edition by edition, then the label. Data: scripts/hero_items.json, fetched with
cultural-items/modules/dataset.py (Wikidata sitelinks + Wikipedia page features).
Run from the repository root: python scripts/hero_graphs_gif.py
"""
import io
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image

D = json.load(open('scripts/hero_items.json'))
EDGES = [('enwiki', 'dewiki'), ('enwiki', 'frwiki'), ('dewiki', 'frwiki'), ('frwiki', 'eswiki'), ('frwiki', 'itwiki'),
         ('eswiki', 'itwiki'), ('eswiki', 'ptwiki'), ('ptwiki', 'arwiki'), ('eswiki', 'jawiki'), ('itwiki', 'ruwiki'),
         ('itwiki', 'nlwiki')]
POS = {'enwiki': (0.15, 1.0), 'dewiki': (0.85, 0.95), 'frwiki': (0.5, 0.6), 'eswiki': (0.1, 0.05), 'itwiki': (0.9, 0.05),
       'ptwiki': (-0.45, -0.05), 'arwiki': (-0.9, -0.15), 'jawiki': (-0.1, -0.6), 'ruwiki': (1.4, 0.05), 'nlwiki': (1.15, -0.55)}
ORDER = ['enwiki', 'frwiki', 'dewiki', 'eswiki', 'itwiki', 'ptwiki', 'ruwiki', 'arwiki', 'jawiki', 'nlwiki']
ITEMS = [('Q177', 'Pizza', 'cultural representative', '#f47230'), ('Q1034806', 'Caponata', 'cultural exclusive', '#ec4647'),
         ('Q10998', 'Potato', 'cultural agnostic', '#00a888')]
MAXL = max(p['length'] for q, *_ in ITEMS for p in D[q]['pages'].values())
G = nx.Graph(EDGES)
BG, INK, MUTED, EDGE, NODE = '#191919', '#efefef', '#9c9c9c', '#3c3c3c', '#338ced'


def frame(n_shown: int, show_label: bool) -> Image.Image:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.1), dpi=90); fig.patch.set_facecolor(BG)
    for ax, (q, name, label, col) in zip(axes, ITEMS):
        ax.set_facecolor(BG)
        nx.draw_networkx_edges(G, POS, ax=ax, edge_color=EDGE, width=1.4)
        pages = D[q]['pages']
        for k, n in enumerate(ORDER):
            x, y = POS[n]
            L = pages.get(n, {}).get('length', 0)
            if k < n_shown and L > 0:
                ax.scatter(x, y, s=30 + 1500 * np.sqrt(L / MAXL), color=NODE, zorder=3, edgecolors=BG, linewidths=1.2)
                if n == 'itwiki':
                    ax.scatter(x, y, s=30 + 1500 * np.sqrt(L / MAXL), facecolors='none', edgecolors=INK, linewidths=1.6, zorder=4)
            else:
                ax.scatter(x, y, s=70, facecolors=BG, edgecolors=EDGE, linewidths=1.2, zorder=3)
            ax.text(x, y - 0.22, n[:2], ha='center', va='top', fontsize=8.5, color=INK if k < n_shown else MUTED)
        ax.set_title(f"{name}\n{D[q]['sitelinks']} Wikipedia editions", color=INK, fontsize=12)
        if show_label:
            ax.text(0.25, -1.12, label, ha='center', fontsize=12, fontweight='bold', color='white',
                    bbox=dict(boxstyle='round,pad=0.4', fc=col, ec='none'))
        ax.set_xlim(-1.15, 1.65); ax.set_ylim(-1.3, 1.25); ax.axis('off')
    fig.text(0.5, 0.015, 'One graph per item: a node per Wikipedia edition, area = article length (white ring: Italian). '
             'A GIN network reads it.', ha='center', color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    buf = io.BytesIO(); fig.savefig(buf, format='png', facecolor=BG); plt.close(fig)
    return Image.open(buf).convert('P', palette=Image.ADAPTIVE, colors=96)


frames, durs = [], []
for n in range(len(ORDER) + 1):
    frames.append(frame(n, False)); durs.append(250 if n else 700)
frames.append(frame(len(ORDER), True)); durs.append(4000)
frames[0].save('docs/media/cultural_graphs.gif', save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
print('docs/media/cultural_graphs.gif', len(frames), 'frames')
