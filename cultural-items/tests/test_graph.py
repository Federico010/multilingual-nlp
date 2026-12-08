"""The similarity graph of Wikipedia editions and the per-node features fed to the GNN."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from modules.graph import SimilarityGraph

HOMEWORK_DIR: Path = Path(__file__).resolve().parents[1]


def lengths() -> pd.DataFrame:
    # Article lengths of four items in three editions (0 = no article)
    return pd.DataFrame({'enwiki': [10, 20, 30, 40], 'itwiki': [5, 0, 7, 0], 'frwiki': [3, 0, 0, 1]})


def test_iou_matrix() -> None:
    iou = SimilarityGraph(lengths())._get_iou_matrix(lengths())
    assert iou.at['enwiki', 'enwiki'] == 1
    assert iou.at['enwiki', 'itwiki'] == pytest.approx(2 / 4)
    assert iou.at['itwiki', 'frwiki'] == pytest.approx(1 / 3)
    assert iou.at['frwiki', 'itwiki'] == iou.at['itwiki', 'frwiki']


def test_threshold_and_spanning_tree() -> None:
    assert SimilarityGraph(lengths(), threshold = 0.5)._edges == {('enwiki', 'itwiki'), ('enwiki', 'frwiki')}
    # Above every IoU no edge survives, unless the graph is forced to be connected
    assert SimilarityGraph(lengths(), threshold = 0.9)._edges == set()
    assert len(SimilarityGraph(lengths(), threshold = 0.9, connected = True)._edges) == 2


def test_node_features_follow_sorted_suffixes() -> None:
    features = pd.DataFrame({'enwiki_length': [100], 'enwiki_images_count': [3], 'enwiki_categories_count': [7],
                             'itwiki_length': [50], 'itwiki_images_count': [1], 'itwiki_categories_count': [2]})
    graph = SimilarityGraph(pd.DataFrame({'enwiki': [1], 'itwiki': [1]})).get_graphs(features)[0]
    # categories_count, images_count, length
    assert graph.nodes['enwiki']['x_graph'].tolist() == [7, 3, 100]
    assert graph.nodes['itwiki']['x_graph'].tolist() == [2, 1, 50]


SCRIPT: str = """
import json, pandas as pd
from modules.graph import SimilarityGraph
suffixes = ['_length', '_images_count', '_templates_count', '_categories_count', '_iwlinks_count', '_langlinks_count', '_redirects_count']
row = {f'enwiki{s}': i for i, s in enumerate(suffixes)} | {f'dewiki{s}': 10 + i for i, s in enumerate(suffixes)}
graph = SimilarityGraph(pd.DataFrame({'enwiki': [1], 'dewiki': [1]})).get_graphs(pd.DataFrame([row]))[0]
print(json.dumps(graph.nodes['enwiki']['x_graph'].tolist()))
"""


def test_node_feature_order_does_not_depend_on_the_python_process() -> None:
    # A trained model is reloaded in a new session: the features must arrive in the same order.
    # Python randomises string hashing per process, so an unordered set would shuffle them.
    orders = set()
    for seed in range(4):
        env = dict(os.environ, PYTHONHASHSEED = str(seed), PYTHONPATH = str(HOMEWORK_DIR))
        out = subprocess.run([sys.executable, '-c', SCRIPT], env = env, capture_output = True, text = True, check = True)
        orders.add(tuple(json.loads(out.stdout.strip().splitlines()[-1])))
    assert len(orders) == 1
