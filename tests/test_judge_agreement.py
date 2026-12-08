"""The saved scores reproduce Table 1 of the archaic-to-modern report."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from judge_agreement import agreement, load_scores, mean_by_system    # noqa: E402


def test_table_1() -> None:
    table = agreement(load_scores()).round(4)
    assert table.loc['Prometheus-7B', ['spearman', 'kappa', 'mae']].tolist() == [0.3609, 0.3844, 0.7906]
    assert table.loc['Gemini-2.0-flash', ['spearman', 'kappa', 'mae']].tolist() == [0.4687, 0.4821, 0.8781]
    assert (table['n'] == 16 * 20).all()


def test_best_system_by_human_judgement() -> None:
    means = mean_by_system(load_scores())
    assert means.index[0] == 'Minerva-7B-instruct-v1.0'
    assert means['human_score'].iloc[0] == pytest.approx(4.10)
