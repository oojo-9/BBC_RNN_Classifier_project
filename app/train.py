from __future__ import annotations

import os
import pickle
import random
from typing import Dict, Tuple

import numpy as np
import torch

torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from torch import nn
from torch.utils.data import DataLoader, Dataset

from app.config import Config
from app.data import load_sample_data
from app.model import TextLSTMClassifier
from app.preprocess import build_vocab, clean_test, encode_labels, pad_sequences, texts_to_sequences

def set_seed(seed: int) -> None:
    # 학습 결과가 최대한 동일하게 재현되도록 난수 고정
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)