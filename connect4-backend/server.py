import os
import time
import numpy as np
import anvil.server

import torch
import torch.nn as nn

###############################################################################
# CONFIG
###############################################################################
ANVIL_UPLINK_KEY = "server_EXFJOBQPLHQ5D4K6HK5SRFU5-4NY7AHWAKTCJ5ZCG"  # recommend env

MODEL_PATH_CNN_PT = "/app/models/connect4_cnn.pt"
MODEL_PATH_TRANSFORMER_PT = "/app/models/connect4_transformer.pt"

BOARD_ROWS, BOARD_COLS = 6, 7

# Transformer patch settings (from your teammate)
PATCH_SIZE = 2
STRIDE = 1

DEVICE = torch.device("cpu")

###############################################################################
# DEFINE YOUR PYTORCH MODELS HERE
###############################################################################
# These MUST match how the .pt state_dict was created.

class Connect4CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(2, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)

        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.4)
        self.dropout2 = nn.Dropout(0.3)

        # After 3 conv layers with padding=1 and no pooling:
        # spatial stays 6x7, channels=256 => 256*6*7
        self.fc1 = nn.Linear(256 * 6 * 7, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc_out = nn.Linear(128, 7)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))

        x = torch.flatten(x, start_dim=1)     # (B, 256*6*7)
        x = self.relu(self.fc1(x))
        x = self.dropout1(x)

        x = self.relu(self.fc2(x))
        x = self.dropout2(x)

        x = self.fc_out(x)                    # logits (B,7)
        return x

class Connect4Transformer(nn.Module):
    """
    Accepts:  (B, 30, 8)  (30 patches, each flattened 2x2x2 => 8)
    Outputs:  (B, 7) logits
    """
    def __init__(self):
        super().__init__()
        hidden_dim = 128
        num_heads = 4
        num_layers = 8          # because state_dict has layers.0 .. layers.7
        mlp_dim = 256
        dropout = 0.1

        # checkpoint says (128,2)
        self.patch_embedding = nn.Linear(2, hidden_dim)

        # checkpoint says (6,64) and (7,64)
        self.row_embedding = nn.Embedding(6, 64)
        self.col_embedding = nn.Embedding(7, 64)

        # checkpoint name is class_token
        self.class_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 7)

    def forward(self, x):
        """
        x expected: (B, 6, 7, 2)
        (2 features per cell), then patch_embedding maps 2 -> 128
        """
        if x.ndim != 4 or x.shape[-1] != 2 or x.shape[1] != 6 or x.shape[2] != 7:
            raise ValueError(f"Expected x shape (B,6,7,2), got {tuple(x.shape)}")

        B = x.shape[0]

        # Per-cell embedding: (B,6,7,2) -> (B,6,7,128)
        x = self.patch_embedding(x)

        # Add row/col embeddings (64+64 = 128)
        rows = torch.arange(6, device=x.device)          # (6,)
        cols = torch.arange(7, device=x.device)          # (7,)

        row_emb = self.row_embedding(rows)               # (6,64)
        col_emb = self.col_embedding(cols)               # (7,64)

        pos = torch.cat([
            row_emb[:, None, :].expand(6, 7, 64),        # (6,7,64)
            col_emb[None, :, :].expand(6, 7, 64)         # (6,7,64)
        ], dim=-1)                                        # (6,7,128)

        x = x + pos.unsqueeze(0)                          # (B,6,7,128)

        # Flatten tokens: (B,6,7,128) -> (B,42,128)
        x = x.reshape(B, 6 * 7, 128)

        # Prepend class token: (B,1,128) + (B,42,128) -> (B,43,128)
        cls = self.class_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        x = self.transformer(x)                           # (B,43,128)
        cls_out = x[:, 0]                                 # (B,128)

        cls_out = self.norm(cls_out)
        logits = self.head(cls_out)                       # (B,7)
        return logits
###############################################################################
# MODEL LOADING (loads once)
###############################################################################
_models = {}

def load_model_once(model_name: str):
    if model_name in _models:
        return _models[model_name]

    if model_name == "transformer":
        path = MODEL_PATH_TRANSFORMER_PT
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Transformer .pt not found at {path}")

        model = Connect4Transformer().to(DEVICE)
        obj = torch.load(path, map_location=DEVICE, weights_only=False)

        if isinstance(obj, dict):
            model.load_state_dict(obj)
        else:
            model = obj.to(DEVICE)

        model.eval()

    else:
        path = MODEL_PATH_CNN_PT
        if not os.path.isfile(path):
            raise FileNotFoundError(f"CNN .pt not found at {path}")

        model = Connect4CNN().to(DEVICE)
        state = torch.load(path, map_location=DEVICE)
        model.load_state_dict(state)
        model.eval()

    _models[model_name] = model
    print(f"[startup] Loaded {model_name} model from {path}")
    return model


###############################################################################
# ENCODERS
###############################################################################
def encode_board_cnn(board_6x7):
    """
    Input board format from Anvil:
    0 empty, 1 human, 2 bot
    Output tensor for PyTorch CNN: (1, 2, 6, 7) float32
    """
    board = np.array(board_6x7, dtype=np.int8)
    if board.shape != (BOARD_ROWS, BOARD_COLS):
        raise ValueError(f"Expected board shape (6,7), got {board.shape}")

    x = np.zeros((BOARD_ROWS, BOARD_COLS, 2), dtype=np.float32)
    x[:, :, 0] = (board == 1).astype(np.float32)  # human
    x[:, :, 1] = (board == 2).astype(np.float32)  # bot

    # NHWC -> NCHW for PyTorch
    x = np.transpose(x, (2, 0, 1))      # (2,6,7)
    x = np.expand_dims(x, axis=0)       # (1,2,6,7)
    return torch.from_numpy(x).to(DEVICE)

def encode_board_transformer(board_6x7):
    """
    Output tensor for transformer: (1, 6, 7, 2)
    2 features per cell, matching patch_embedding Linear(2 -> 128)
    """
    board = np.array(board_6x7, dtype=np.int8)
    if board.shape != (6, 7):
        raise ValueError(f"Expected board shape (6,7), got {board.shape}")

    x = np.zeros((6, 7, 2), dtype=np.float32)
    x[:, :, 0] = (board == 1).astype(np.float32)  # bot plane
    x[:, :, 1] = (board == 2).astype(np.float32)  # human plane

    x = np.expand_dims(x, axis=0)                 # (1,6,7,2)
    return torch.from_numpy(x).to(DEVICE)

###############################################################################
# MOVE UTILS
###############################################################################
def valid_moves(board_6x7):
    return [c for c in range(7) if board_6x7[0][c] == 0]


def choose_move_from_probs(probs, board_6x7):
    probs = np.array(probs, dtype=np.float32).copy()
    vm = set(valid_moves(board_6x7))

    for c in range(7):
        if c not in vm:
            probs[c] = -1.0

    col = int(np.argmax(probs))
    if col not in vm:
        col = list(vm)[0]
    return col

###############################################################################
# ANVIL CALLABLES
###############################################################################
@anvil.server.callable
def ping():
    return {"ok": True, "ts": time.time()}


@anvil.server.callable
def get_bot_move(board, model_name="cnn"):
    model_name = (model_name or "cnn").lower()
    model = load_model_once("transformer" if model_name == "transformer" else "cnn")

    if model_name == "transformer":
        x = encode_board_transformer(board)   # (1,6,7,2)
    else:
        x = encode_board_cnn(board)           # (1,2,6,7)

    with torch.no_grad():
        logits = model(x)                     # (1,7)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    col = choose_move_from_probs(probs, board)
    return {"column": col, "probs": probs.tolist(), "valid_moves": valid_moves(board)}

@anvil.server.callable
def start_new_game():
    board = [[0 for _ in range(BOARD_COLS)] for _ in range(BOARD_ROWS)]
    return {"board": board, "current_player": 1, "ok": True, "ts": time.time()}


###############################################################################
# MAIN
###############################################################################
if __name__ == "__main__":
    print("[startup] Connecting to Anvil Uplink...")
    anvil.server.connect(ANVIL_UPLINK_KEY)
    print("[startup] everything is working! (uplink connected, waiting for calls)")
    anvil.server.wait_forever()
