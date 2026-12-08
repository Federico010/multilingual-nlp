"""
This module contains the paths used in the whole project.

Useful constants:
    - TRAIN_SET: Path to the training dataset.
    - VAL_SET: Path to the validation dataset.
    - TEST_SET: Path to the test dataset.
    - MODEL_DIR: Path to the directory where models are stored.
    - LOG_DIR: Path to the directory where logs are stored.
    - OUTPUT_DIR: Path to the directory where output files are stored.
"""

from pathlib import Path


DATA_DIR: Path = Path('data')

DATASET_DIR: Path = DATA_DIR / 'dataset'
TRAIN_SET: Path = DATASET_DIR / 'train.csv'
VAL_SET: Path = DATASET_DIR / 'val.csv'
TEST_SET: Path = DATASET_DIR / 'test.csv'

MODEL_DIR: Path = DATA_DIR / 'models'
LOG_DIR: Path = DATA_DIR / 'logs'
OUTPUT_DIR: Path = DATA_DIR / 'output'


OUTPUT_DIR.mkdir(parents = True, exist_ok = True)
