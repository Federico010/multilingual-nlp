"""
Agreement between the two LLM judges and the human scores on the archaic-to-modern test set (Table 1 of the report).

Run from the repository root: python scripts/judge_agreement.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, mean_absolute_error

OUTPUT_DIR: Path = Path(__file__).resolve().parents[1] / 'archaic-to-modern' / 'data' / 'output'
JUDGES: dict[str, str] = {'Prometheus-7B': 'prometheus_score', 'Gemini-2.0-flash': 'gemini_score'}


def load_scores(output_dir: Path = OUTPUT_DIR) -> pd.DataFrame:
    """All the scored translations of every system, one row per sentence."""
    frames = [pd.read_csv(f).assign(system = f.stem) for f in sorted(output_dir.glob('*.csv'))]
    return pd.concat(frames, ignore_index = True)


def agreement(scores: pd.DataFrame) -> pd.DataFrame:
    """Spearman's rho, quadratic Cohen's kappa and MAE of each judge against the human scores."""
    rows = {}
    for judge, column in JUDGES.items():
        valid = scores.dropna(subset = [column])
        human, model = valid['human_score'].astype(int), valid[column].astype(int)
        rows[judge] = {'spearman': spearmanr(human, model)[0],
                       'kappa': cohen_kappa_score(human, model, weights = 'quadratic'),
                       'mae': mean_absolute_error(human, model),
                       'n': len(valid)}
    return pd.DataFrame(rows).T


def mean_by_system(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean human and judge score of every system, best first."""
    return scores.groupby('system')[['human_score', *JUDGES.values()]].mean().sort_values('human_score', ascending = False)


if __name__ == '__main__':
    scores = load_scores()
    print(agreement(scores).round(4).to_string())
    print()
    print(mean_by_system(scores).round(2).to_string())
