from .utils import chess_manager, GameContext

from chess import Move
import chess
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Callable
import time
import random
import subprocess
import threading
import queue


piece_value = {
    chess.PAWN: 100.0,
    chess.KNIGHT: 320.0,
    chess.BISHOP: 330.0,
    chess.ROOK: 500.0,
    chess.QUEEN: 900.0,
    chess.KING: 0.0,
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ── NNUE model definition (reference; not instantiated at runtime) ────────────
# Used by export_weights.py. Architecture must stay in sync with that script.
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


# ════════════════════════════════════════════════════════════════════════════════
# PREVIOUS PYTHON IMPLEMENTATION — commented out, replaced by C++ UCI engine.
# Keep for reference. Uncomment temporarily if you need a working fallback
# while iterating on the C++ engine.
# ════════════════════════════════════════════════════════════════════════════════

# nn_cache = {}

# def half_halfkp(board, pov):
#     true_indicies = []
#     flip = (pov == chess.BLACK)
#     king_sq = board.king(pov)
#     if flip:
#         king_sq ^= 56
#     for pos, piece in board.piece_map().items():
#         if piece.piece_type == chess.KING:
#             continue
#         sq = pos ^ 56 if flip else pos
#         color_bit = 0 if piece.color == pov else 1
#         piece_type = piece.piece_type - 1  # pawn=0 .. queen=4
#         true_indicies.append(
#             king_sq * 640 + sq * 10 + color_bit * 5 + piece_type)
#     return true_indicies
#
# def full_halfkp(board: chess.Board):
#     return half_halfkp(board, board.turn), half_halfkp(board, not board.turn)
#
# nnue_model_path = Path(__file__).resolve().parent.parent / 'models' / 'nnue_weights10.pt'
# nnue_model = nnue().to(device)
# nnue_state = torch.load(nnue_model_path, map_location=device)
# nnue_model.load_state_dict(nnue_state)
# nnue_model.eval()
#
# def evaluate_board(board: chess.Board):
#     cur_indices, op_indices = full_halfkp(board)
#     cur_indices = torch.tensor(cur_indices, dtype=torch.long, device=device)
#     op_indices  = torch.tensor(op_indices,  dtype=torch.long, device=device)
#     cur_offsets = torch.tensor([0], dtype=torch.long, device=device)
#     op_offsets  = torch.tensor([0], dtype=torch.long, device=device)
#     with torch.no_grad():
#         return float(nnue_model(cur_indices, cur_offsets, op_indices, op_offsets).item())
#
# _MVV_LVA = [
#     [0,   0,   0,   0,   0,   0,   0],   # attacker: none
#     [0, 105, 104, 103, 102, 101, 100],   # attacker: pawn
#     [0, 205, 204, 203, 202, 201, 200],   # attacker: knight
#     [0, 305, 304, 303, 302, 301, 300],   # attacker: bishop
#     [0, 405, 404, 403, 402, 401, 400],   # attacker: rook
#     [0, 505, 504, 503, 502, 501, 500],   # attacker: queen
#     [0, 605, 604, 603, 602, 601, 600],   # attacker: king
# ]
#
# def order_moves(board: chess.Board, moves):
#     def score(move):
#         s = 0
#         if board.is_capture(move):
#             attacker = board.piece_type_at(move.from_square) or 0
#             victim   = board.piece_type_at(move.to_square)   or 0
#             if board.is_en_passant(move):
#                 victim = chess.PAWN
#             s += _MVV_LVA[attacker][victim]
#         if board.gives_check(move):
#             s += 50
#         if move.promotion:
#             s += piece_value.get(move.promotion, 0)
#         return s
#     return sorted(moves, key=score, reverse=True)
#
# class MinimaxSearcher:
#     def __init__(self, evaluator, max_depth=3):
#         self.evaluator = evaluator
#         self.max_depth = max_depth
#         self.nodes_searched = 0
#
#     def search(self, board):
#         self.nodes_searched = 0
#         maximizing_player = (board.turn == chess.WHITE)
#         best_value = float('-inf') if maximizing_player else float('inf')
#         best_move = None
#         moves = order_moves(board, list(board.legal_moves))
#         for move in moves:
#             board.push(move)
#             value = self._minimax(board, depth=self.max_depth - 1,
#                                   alpha=float('-inf'), beta=float('inf'),
#                                   maximizing=not maximizing_player)
#             board.pop()
#             if maximizing_player:
#                 if value > best_value:
#                     best_value = value
#                     best_move = move
#             else:
#                 if value < best_value:
#                     best_value = value
#                     best_move = move
#         return best_move
#
#     def _minimax(self, board, depth, alpha, beta, maximizing):
#         self.nodes_searched += 1
#         if depth == 0 or board.is_game_over():
#             return self.evaluator(board)
#         moves_searched = order_moves(board, list(board.legal_moves))
#         if maximizing:
#             max_eval = float('-inf')
#             for move in moves_searched:
#                 board.push(move)
#                 value = self._minimax(board, depth - 1, alpha, beta, False)
#                 board.pop()
#                 max_eval = max(max_eval, value)
#                 alpha = max(alpha, value)
#                 if alpha >= beta:
#                     break
#             return max_eval
#         else:
#             min_eval = float('inf')
#             for move in moves_searched:
#                 board.push(move)
#                 value = self._minimax(board, depth - 1, alpha, beta, True)
#                 board.pop()
#                 min_eval = min(min_eval, value)
#                 beta = min(beta, value)
#                 if beta <= alpha:
#                     break
#             return min_eval
#
# searcher = MinimaxSearcher(evaluator=evaluate_board, max_depth=4)


# ════════════════════════════════════════════════════════════════════════════════
# C++ UCI ENGINE WRAPPER
# ════════════════════════════════════════════════════════════════════════════════

_ENGINE_DIR  = Path(__file__).resolve().parent.parent / "engine"
_ENGINE_BIN  = _ENGINE_DIR / ("nnue_engine.exe" if os.name == "nt" else "nnue_engine")
_WEIGHTS_BIN = _ENGINE_DIR / "nnue_weights.bin"


class UCIEngine:
    """Subprocess wrapper for a UCI-speaking chess engine."""

    def __init__(self, binary: Path, weights: Path):
        self._proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        assert self._proc.stderr is not None
        self._q: queue.Queue[str] = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self._err_reader = threading.Thread(target=self._stderr_loop, daemon=True)
        self._err_reader.start()

        self._send("uci")
        self._wait_for("uciok")
        self._send(f"setoption name WeightsFile value {weights}")
        self._send("isready")
        self._wait_for("readyok")

    def _read_loop(self) -> None:
        for line in self._proc.stdout:
            self._q.put(line.rstrip())

    def _stderr_loop(self) -> None:
        for line in self._proc.stderr:
            print(f"[engine] {line.rstrip()}", flush=True)

    def _send(self, cmd: str) -> None:
        self._proc.stdin.write(cmd + "\n")
        self._proc.stdin.flush()

    def _wait_for(self, token: str, timeout: float = 10.0) -> str:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = self._q.get(timeout=0.1)
                if token in line:
                    return line
            except queue.Empty:
                continue
        raise TimeoutError(f"Engine timed out waiting for '{token}'")

    def search(self, board: chess.Board, movetime_ms: int) -> chess.Move:
        self._send(f"position fen {board.fen()}")
        self._send(f"go movetime {movetime_ms}")
        line = self._wait_for("bestmove", timeout=movetime_ms / 1000 + 5.0)
        uci_str = line.split()[1]
        return chess.Move.from_uci(uci_str)

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def close(self) -> None:
        try:
            self._send("quit")
            self._proc.wait(timeout=2)
        except Exception:
            self._proc.kill()


_engine: Optional[UCIEngine] = None


def _get_engine() -> Optional[UCIEngine]:
    global _engine
    if _engine is not None:
        return _engine
    if not _ENGINE_BIN.exists():
        print(f"[WARN] C++ engine binary not found: {_ENGINE_BIN}")
        print("       Run  engine/build.ps1  to compile, then restart the devtools.")
        return None
    if not _WEIGHTS_BIN.exists():
        print(f"[WARN] Weights binary not found: {_WEIGHTS_BIN}")
        print("       Run  python export_weights.py  to generate it.")
        return None
    _engine = UCIEngine(_ENGINE_BIN, _WEIGHTS_BIN)
    print(f"[INFO] Loaded C++ NNUE engine: {_ENGINE_BIN}")
    return _engine


@chess_manager.entrypoint
def play_move(ctx: GameContext):
    board  = ctx.board
    engine = _get_engine()

    if engine is not None:
        # Use 1/20th of remaining time, capped at 5 seconds, at least 100 ms
        movetime = max(100, min(ctx.timeLeft // 20, 5000))
        start = time.time()
        try:
            move = engine.search(board, movetime_ms=movetime)
            print(f"Move time: {time.time() - start:.3f}s  (budget {movetime} ms)")
            return move
        except Exception as e:
            print(f"[ERROR] Engine search failed: {e}")
            import traceback
            traceback.print_exc()

    # Fallback: random legal move (engine not yet compiled or crashed)
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        raise ValueError("No legal moves")
    print("[WARN] Falling back to random move — compile engine/ first.")
    return random.choice(legal_moves)


@chess_manager.reset
def reset_func(_ctx: GameContext):
    global _engine
    if _engine is not None:
        _engine.new_game()
