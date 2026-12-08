"""Animated comparison of real outputs on two test sentences (scores = human judgement, 1-5)."""
import textwrap, pandas as pd
from PIL import Image, ImageDraw, ImageFont
OUT = 'archaic-to-modern/data/output/'
F = lambda s, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)
FI = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf', 21)
systems = [('opus-mt', 'opus-mt, round trip via English'), ('m2m100_1.2B_finetuned-fr', 'M2M100 fine-tuned, via French'),
           ('Minerva-7B-instruct-v1.0', 'Minerva-7B, few-shot prompt')]
data = {k: pd.read_csv(OUT + k + '.csv') for k, _ in systems}
W, H = 960, 560
BG, INK, MUTED, CARD = (250, 250, 248), (28, 28, 30), (110, 110, 115), (255, 255, 255)
COL = {1: (200, 70, 60), 2: (220, 120, 50), 3: (190, 160, 40), 4: (90, 150, 80), 5: (40, 120, 70)}
frames, durs = [], []
def wrap(d, xy, text, font, fill, width, lh):
    x, y = xy
    for line in textwrap.wrap(text, width):
        d.text((x, y), line, font=font, fill=fill); y += lh
    return y
for idx in (10, 0):
    src = data['opus-mt'].original[idx]
    for shown in range(len(systems) + 1):
        im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
        d.text((40, 26), 'ARCHAIC ITALIAN (1200-1300)', font=F(15, True), fill=MUTED)
        y = wrap(d, (40, 52), src, FI, INK, 78, 30) + 18
        for k, (key, label) in enumerate(systems[:shown]):
            r = data[key].iloc[idx]; s = int(r.human_score)
            n = len(textwrap.wrap(r.translation.strip(), 86)); hgt = 50 + 25 * n
            top = y; d.rounded_rectangle((32, top, W - 32, top + hgt), 12, fill=CARD, outline=(225, 225, 222))
            d.text((52, top + 12), label, font=F(15, True), fill=MUTED)
            wrap(d, (52, top + 38), r.translation.strip(), F(18), INK, 86, 25)
            d.rounded_rectangle((W - 172, top + 10, W - 48, top + 36), 13, fill=COL[s])
            d.text((W - 158, top + 13), f'human {s}/5', font=F(15, True), fill=(255, 255, 255))
            y = top + hgt + 12
        frames.append(im); durs.append(1400 if shown < len(systems) else 4200)
frames[0].save('docs/media/archaic_to_modern.gif', save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
print('ok')
