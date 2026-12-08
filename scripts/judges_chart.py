"""Dot plot: mean score of every system on the 20 test sentences, by human and by the two LLM judges."""
import glob, os, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = 'archaic-to-modern/data/output/'
NAMES = {'Minerva-7B-instruct-v1.0': 'Minerva-7B', 'Minerva-7B-instruct-v1.0_finetuned': 'Minerva-7B "fine-tuned" *',
         'gemma-3-4b-it_default_instruction': 'Gemma-3-4B, default prompt', 'gemma-3-4b-it_editor_instruction': 'Gemma-3-4B, editor prompt',
         'gemma-3-4b-it_teacher_instruction': 'Gemma-3-4B, teacher prompt', 'Qwen2.5-1.5B-Instruct': 'Qwen2.5-1.5B',
         'Qwen3-1.7B': 'Qwen3-1.7B, thinking', 'm2m100_1.2B': 'M2M100, zero-shot', 'm2m100_1.2B_finetuned-it': 'M2M100 FT, direct',
         'm2m100_1.2B_finetuned-en': 'M2M100 FT, via English', 'm2m100_1.2B_finetuned-fr': 'M2M100 FT, via French',
         'm2m100_1.2B_finetuned-ca': 'M2M100 FT, via Catalan', 'm2m100_1.2B_finetuned-en + opus-mt': 'M2M100 FT en + opus-mt back',
         't5-base-grammar-correction': 'M2M100 FT en + T5 refiner', '3-times t5-base-grammar-correction': 'same, 3 iterations',
         'opus-mt': 'opus-mt, zero-shot'}
rows = []
for f in glob.glob(OUT + '*.csv'):
    d = pd.read_csv(f); k = os.path.basename(f)[:-4]
    rows.append((NAMES[k], d.human_score.mean(), d.prometheus_score.mean(), d.gemini_score.mean()))
df = pd.DataFrame(rows, columns=['system', 'Human', 'Prometheus-7B', 'Gemini-2.0-flash']).sort_values('Human')
for mode, surf, ink, ink2, grid, cols in [('light', '#ffffff', '#191919', '#666666', '#e7e7e7', ('#191919', '#f47230', '#257de0')),
                                          ('dark', '#191919', '#efefef', '#9c9c9c', '#303030', ('#efefef', '#e76624', '#338ced'))]:
    fig, ax = plt.subplots(figsize=(9, 6.4), dpi=150); fig.patch.set_facecolor(surf); ax.set_facecolor(surf)
    y = range(len(df))
    for i, r in enumerate(df.itertuples()):
        ax.plot([min(r[2:]), max(r[2:])], [i, i], color=grid, lw=6, zorder=1, solid_capstyle='round')
    for (col, c, m, s, dy, z) in zip(['Human', 'Prometheus-7B', 'Gemini-2.0-flash'], cols, ['o', 's', 'D'], [80, 46, 40],
                                     [0, 0.2, -0.2], [5, 3, 3]):
        ax.scatter(df[col], [v + dy for v in y], color=c, marker=m, s=s, zorder=z, label=col if col != 'Human' else 'Human judgement',
                   edgecolors=surf, linewidths=1.5)
    ax.set_yticks(list(y)); ax.set_yticklabels(df.system, color=ink, fontsize=9.5)
    ax.set_xlim(2.2, 4.3); ax.set_xlabel('mean score on the 20 test sentences (1-5)', color=ink2, fontsize=9.5)
    ax.tick_params(colors=ink2, length=0); ax.grid(axis='x', color=grid, lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    leg = ax.legend(loc='lower right', frameon=False, fontsize=9.5)
    for t in leg.get_texts(): t.set_color(ink)
    ax.set_title('Archaic to modern Italian: who translates best, and do LLM judges agree?', color=ink, fontsize=11.5, loc='left', pad=12)
    fig.text(0.01, 0.01, '* the fine-tuning never saw the archaic sentences (prompts truncated to 64 tokens), see Fixes',
             color=ink2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'docs/media/judges_{mode}.png', facecolor=surf); plt.close(fig)
print(df.round(2).to_string(index=False))
