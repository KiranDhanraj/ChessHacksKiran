#!/usr/bin/env python3
"""
Export NNUE weights from the PyTorch model to a flat binary file
that the C++ engine loads at startup.

Run from the project root:
    python export_weights.py

Binary layout (all float32, little-endian, row-major):
  emb.weight     [40960 x 256]  — HalfKP feature transformer
  emb_bias       [256]           — accumulator bias (added before clampedReLU)
  fc1.weight     [32 x 512]
  fc1.bias       [32]
  fc2.weight     [32 x 32]
  fc2.bias       [32]
  fc3.weight     [1 x 32]
  fc3.bias       [1]

The C++ load_weights() function reads these in exactly this order.
If you retrain the model, rerun this script before rebuilding/running the engine.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

# ── Model definition — must stay in sync with src/main.py ────────────────────
class nnue(nn.Module):
    def __init__(self, hidden_size=256):
        super().__init__()
        self.emb = nn.EmbeddingBag(
            num_embeddings=40960,
            embedding_dim=hidden_size,
            mode="sum",
        )
        nn.init.uniform_(self.emb.weight, -0.01, 0.01)
        self.emb_bias = nn.Parameter(torch.zeros(hidden_size))
        self.fc1 = nn.Linear(2 * hidden_size, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, cur_indices, cur_offsets, op_indices, op_offsets):
        cur = torch.clamp(self.emb(cur_indices, cur_offsets) + self.emb_bias, 0.0, 1.0)
        op  = torch.clamp(self.emb(op_indices,  op_offsets)  + self.emb_bias, 0.0, 1.0)
        x = torch.cat([cur, op], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x


# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent
MODEL_PATH  = ROOT / "models" / "nnue_weights10.pt"
OUTPUT_PATH = ROOT / "engine" / "nnue_weights.bin"


def export():
    print(f"Loading model from {MODEL_PATH} ...")
    model = nnue()
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    OUTPUT_PATH.parent.mkdir(exist_ok=True)

    # Order must exactly match the C++ load_weights() read sequence
    tensors = [
        ("emb.weight",  model.emb.weight),    # [40960, 256]
        ("emb_bias",    model.emb_bias),       # [256]
        ("fc1.weight",  model.fc1.weight),     # [32, 512]
        ("fc1.bias",    model.fc1.bias),       # [32]
        ("fc2.weight",  model.fc2.weight),     # [32, 32]
        ("fc2.bias",    model.fc2.bias),       # [32]
        ("fc3.weight",  model.fc3.weight),     # [1, 32]
        ("fc3.bias",    model.fc3.bias),       # [1]
    ]

    print("\nTensors exported:")
    with open(OUTPUT_PATH, "wb") as f:
        for name, t in tensors:
            arr = t.detach().cpu().float().numpy()
            print(f"  {name:<16} shape={str(list(arr.shape)):<20}  ({arr.size:>10,} floats)")
            f.write(arr.tobytes())

    total_floats = sum(t.numel() for _, t in tensors)
    size_kb = OUTPUT_PATH.stat().st_size / 1024
    print(f"\nDone: {total_floats:,} floats written to {OUTPUT_PATH} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    export()
