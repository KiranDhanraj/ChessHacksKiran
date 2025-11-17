import numpy as np
import pandas as pd 
import chess
import chess.pgn
import torch
import torch.nn as nn
import os
from torch.utils.data import TensorDataset, DataLoader, random_split

import pandas as pd
import modal

image = modal.Image.debian_slim().pip_install(
    "torch",
    "numpy", 
    "pandas",
    "chess"
)













########################################################################################
@app.function(gpu="L24", timeout=72000, image=image, volumes ={"/data": pgn_volume})
def train_model():
    print("test")