// nnue_engine.cpp — KiranNNUE
// UCI chess engine using a HalfKP NNUE model.
// Architecture: HalfKP feature transformer (40960 → 256 per side), then [512 → 32 → 32 → 1].

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <cmath>
#include <climits>
#include <cassert>
#include <chrono>

#include <chess.hpp>   // Disservin/chess-library (fetched by CMake)


// ── Network dimensions — must match the PyTorch model ────────────────────────
static constexpr int NUM_FEATURES = 40960;   // 64 king squares × 640 piece/square combos
static constexpr int L1_SIZE      = 256;     // accumulator size  (hidden_size in Python)
static constexpr int L2_SIZE      = 32;      // FC1/FC2 hidden size
static constexpr int L3_SIZE      = 1;       // output neurons


// ── Weight storage ─────────────────────────────────────────────────────────────
// Stored as a global so it lives in the BSS segment (~40 MB), not the stack.
struct NNUEWeights {
    float emb_weight[NUM_FEATURES][L1_SIZE];    // feature transformer embedding table
    float emb_bias  [L1_SIZE];                  // bias added to accumulator before clamp

    float fc1_weight[L2_SIZE][L1_SIZE * 2];     // input is [acc_stm | acc_opp] = 512
    float fc1_bias  [L2_SIZE];

    float fc2_weight[L2_SIZE][L2_SIZE];
    float fc2_bias  [L2_SIZE];

    float fc3_weight[L3_SIZE][L2_SIZE];
    float fc3_bias  [L3_SIZE];
};

static NNUEWeights g_weights;
static bool        g_weights_loaded = false;


// ── Accumulator stack ──────────────────────────────────────────────────────────
// Each ply stores one pair of L1_SIZE-wide accumulators (one per side).
// Stacking them lets us restore on unmakeMove without recomputing.
struct Accumulators {
    float white[L1_SIZE];
    float black[L1_SIZE];
};

static constexpr int MAX_PLY = 256;
static Accumulators  g_acc_stack[MAX_PLY];
static int           g_ply = 0;
static bool          g_needs_refresh[MAX_PLY];  // true when king moved and acc must be rebuilt

inline Accumulators& current_acc() { return g_acc_stack[g_ply]; }


// ── Board state ────────────────────────────────────────────────────────────────
static chess::Board g_board;


// Reads flat binary weights from path into g_weights. Sets g_weights_loaded.
// Returns false and prints to stderr if the file cannot be opened.
bool load_weights(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "[ERROR] Cannot open weights file: " << path << "\n";
        return false;
    }

    auto read_block = [&](float* dst, size_t count) {
        f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(float)));
    };

    read_block(&g_weights.emb_weight[0][0],  NUM_FEATURES * L1_SIZE);
    read_block(g_weights.emb_bias,           L1_SIZE);
    read_block(&g_weights.fc1_weight[0][0],  L2_SIZE * (L1_SIZE * 2));
    read_block(g_weights.fc1_bias,           L2_SIZE);
    read_block(&g_weights.fc2_weight[0][0],  L2_SIZE * L2_SIZE);
    read_block(g_weights.fc2_bias,           L2_SIZE);
    read_block(&g_weights.fc3_weight[0][0],  L3_SIZE * L2_SIZE);
    read_block(g_weights.fc3_bias,           L3_SIZE);

    g_weights_loaded = f.good() || f.eof();
    return g_weights_loaded;
}


// Runs the three FC layers on acc_stm and acc_opp.
// Returns a WDL probability in [0, 1]; higher means better for the side to move.
// Requires g_weights to be loaded before calling.
float forward_pass(const float* acc_stm, const float* acc_opp) {
    // FC0: bias + clampedReLU, then concatenate [stm | opp]
    float l0[L1_SIZE * 2];
    for (int i = 0; i < L1_SIZE; i++) {
        l0[i]           = std::clamp(acc_stm[i] + g_weights.emb_bias[i], 0.0f, 1.0f);
        l0[i + L1_SIZE] = std::clamp(acc_opp[i] + g_weights.emb_bias[i], 0.0f, 1.0f);
    }

    // FC1: [512 → 32] + ReLU
    float l1[L2_SIZE];
    for (int i = 0; i < L2_SIZE; i++) {
        float s = g_weights.fc1_bias[i];
        for (int j = 0; j < L1_SIZE * 2; j++)
            s += g_weights.fc1_weight[i][j] * l0[j];
        l1[i] = std::max(0.0f, s);
    }

    // FC2: [32 → 32] + ReLU
    float l2[L2_SIZE];
    for (int i = 0; i < L2_SIZE; i++) {
        float s = g_weights.fc2_bias[i];
        for (int j = 0; j < L2_SIZE; j++)
            s += g_weights.fc2_weight[i][j] * l1[j];
        l2[i] = std::max(0.0f, s);
    }

    // FC3: [32 → 1] + sigmoid
    float out = g_weights.fc3_bias[0];
    for (int j = 0; j < L2_SIZE; j++)
        out += g_weights.fc3_weight[0][j] * l2[j];
    return 1.0f / (1.0f + std::exp(-out));
}


// Computes the HalfKP sparse feature index for a (king, piece) pair.
// king_sq and piece_sq must already be flipped for Black's POV (sq ^= 56).
// piece_type is 1-indexed: PAWN=1 .. QUEEN=5; KING is never a valid piece_type.
// Returns an index in [0, NUM_FEATURES).
int halfkp_index(int king_sq, int piece_sq, int piece_type, bool is_ours) {
    return king_sq * 640 + piece_sq * 10 + (is_ours ? 0 : 5) + (piece_type - 1);
}


// Builds both accumulator halves from scratch for the current g_board position.
// Writes into g_acc_stack[g_ply]; does not modify g_ply.
// Requires g_weights to be loaded.
void compute_accumulator() {
    std::fill(current_acc().white, current_acc().white + L1_SIZE, 0.0f);
    std::fill(current_acc().black, current_acc().black + L1_SIZE, 0.0f);

    int white_king_sq = g_board.kingSq(chess::Color::WHITE).index();
    int black_king_sq = g_board.kingSq(chess::Color::BLACK).index() ^ 56;

    auto process = [&](chess::PieceType pt, chess::Color col) {
        int  piece_type = static_cast<int>(pt) + 1;   // convert to 1-indexed
        bool is_black   = (col == chess::Color::BLACK);
        chess::Bitboard bb = g_board.pieces(pt, col);
        while (bb) {
            int sq_idx = bb.pop();
            int w_idx  = halfkp_index(white_king_sq, sq_idx,      piece_type, !is_black);
            int b_idx  = halfkp_index(black_king_sq, sq_idx ^ 56, piece_type,  is_black);
            for (int d = 0; d < L1_SIZE; d++) {
                current_acc().white[d] += g_weights.emb_weight[w_idx][d];
                current_acc().black[d] += g_weights.emb_weight[b_idx][d];
            }
        }
    };

    for (chess::PieceType pt : {chess::PieceType::PAWN,   chess::PieceType::KNIGHT,
                                 chess::PieceType::BISHOP, chess::PieceType::ROOK,
                                 chess::PieceType::QUEEN}) {
        process(pt, chess::Color::WHITE);
        process(pt, chess::Color::BLACK);
    }
}


// Incrementally updates the accumulator after pushing a move.
// Must be called BEFORE g_board.makeMove(move); reads the pre-move board state.
// Increments g_ply and copies the current accumulator into g_acc_stack[g_ply].
// King moves and castling set g_needs_refresh[g_ply] for lazy recompute in evaluate().
// Requires g_ply < MAX_PLY - 1.
void update_on_push(const chess::Move& move) {
    g_acc_stack[g_ply + 1] = g_acc_stack[g_ply];
    g_ply++;
    g_needs_refresh[g_ply] = false;

    int white_king_sq = g_board.kingSq(chess::Color::WHITE).index();
    int black_king_sq = g_board.kingSq(chess::Color::BLACK).index();

    chess::Square from_sq      = move.from();
    chess::Square to_sq        = move.to();
    chess::Piece  piece        = g_board.at(from_sq);
    chess::Color  color        = piece.color();
    bool          is_black_piece = (color == chess::Color::BLACK);
    int           pt           = static_cast<int>(piece.type()) + 1;

    // King moves invalidate every feature for that side; flag for full recompute.
    if (piece.type() == chess::PieceType::KING || move.typeOf() == chess::Move::CASTLING) {
        g_needs_refresh[g_ply] = true;
        return;
    }

    auto add_piece = [&](int sq, int piece_type, bool is_bp) {
        int w_idx = halfkp_index(white_king_sq,      sq,      piece_type, !is_bp);
        int b_idx = halfkp_index(black_king_sq ^ 56, sq ^ 56, piece_type,  is_bp);
        for (int d = 0; d < L1_SIZE; d++) {
            current_acc().white[d] += g_weights.emb_weight[w_idx][d];
            current_acc().black[d] += g_weights.emb_weight[b_idx][d];
        }
    };
    auto rem_piece = [&](int sq, int piece_type, bool is_bp) {
        int w_idx = halfkp_index(white_king_sq,      sq,      piece_type, !is_bp);
        int b_idx = halfkp_index(black_king_sq ^ 56, sq ^ 56, piece_type,  is_bp);
        for (int d = 0; d < L1_SIZE; d++) {
            current_acc().white[d] -= g_weights.emb_weight[w_idx][d];
            current_acc().black[d] -= g_weights.emb_weight[b_idx][d];
        }
    };

    auto move_type = move.typeOf();

    if (move_type == chess::Move::NORMAL) {
        rem_piece(from_sq.index(), pt, is_black_piece);

        chess::Piece captured = g_board.at(to_sq);
        if (captured != chess::Piece::NONE)
            rem_piece(to_sq.index(), static_cast<int>(captured.type()) + 1, !is_black_piece);

        add_piece(to_sq.index(), pt, is_black_piece);
    }
    else if (move_type == chess::Move::ENPASSANT) {
        // Captured pawn sits one rank behind the destination square, not on to_sq.
        int ep_sq = to_sq.index() + (is_black_piece ? 8 : -8);
        rem_piece(from_sq.index(), 1, is_black_piece);
        rem_piece(ep_sq,           1, !is_black_piece);
        add_piece(to_sq.index(),   1, is_black_piece);
    }
    else if (move_type == chess::Move::PROMOTION) {
        int promo_pt = static_cast<int>(move.promotionType()) + 1;

        rem_piece(from_sq.index(), 1, is_black_piece);

        chess::Piece captured = g_board.at(to_sq);
        if (captured != chess::Piece::NONE)
            rem_piece(to_sq.index(), static_cast<int>(captured.type()) + 1, !is_black_piece);

        add_piece(to_sq.index(), promo_pt, is_black_piece);
    }
}


// Restores the accumulator by decrementing g_ply.
// Must be called AFTER g_board.unmakeMove(move).
void update_on_pop() {
    g_ply--;
}


// Returns the NNUE evaluation in [0, 1] from the current side to move's perspective.
// If g_needs_refresh[g_ply] is set (after a king move), recomputes the accumulator first.
// Requires g_weights to be loaded.
float evaluate() {
    if (g_needs_refresh[g_ply]) {
        compute_accumulator();
        g_needs_refresh[g_ply] = false;
    }

    float raw;
    if (g_board.sideToMove() == chess::Color::WHITE)
        raw = forward_pass(current_acc().white, current_acc().black);
    else
        raw = forward_pass(current_acc().black, current_acc().white);
    return 1.0f - raw;  // model outputs opponent's win prob; invert to get STM's win prob
}


// Negamax alpha-beta search. Score is from the perspective of the side to move.
// Modifies g_board and g_acc_stack via update_on_push/pop; restores them before returning.
// alpha and beta should be initialized to [-1, 2] (full WDL range) at the root.
float alpha_beta(int depth, float alpha, float beta) {
    if (depth == 0) {
        float e = evaluate();
        static float s_min = 1.0f, s_max = 0.0f;
        if (e < s_min) { s_min = e; std::cerr << "[DEBUG] new min eval: " << e << "\n"; }
        if (e > s_max) { s_max = e; std::cerr << "[DEBUG] new max eval: " << e << "\n"; }
        return e;
    }

    chess::Movelist moves;
    chess::movegen::legalmoves(moves, g_board);

    if (moves.empty())
        return g_board.inCheck() ? 0.0f : 0.5f;  // checkmate = loss, stalemate = draw

    // MVV-LVA: try captures of high-value pieces with low-value pieces first.
    auto move_score = [&](const chess::Move& m) -> int {
        chess::Piece victim = g_board.at(m.to());
        if (victim == chess::Piece::NONE) return 0;
        return 10 * static_cast<int>(victim.type())
                  - static_cast<int>(g_board.at(m.from()).type());
    };
    std::sort(moves.begin(), moves.end(),
        [&](const chess::Move& a, const chess::Move& b) {
            return move_score(a) > move_score(b);
        });

    for (auto& move : moves) {
        update_on_push(move);
        g_board.makeMove(move);
        float score = -alpha_beta(depth - 1, -beta, -alpha);
        g_board.unmakeMove(move);
        update_on_pop();

        if (score >= beta)  return beta;
        if (score > alpha)  alpha = score;
    }
    return alpha;
}


// Root search: returns the best legal move as a UCI string (e.g. "e2e4", "e7e8q").
// Returns "0000" if there are no legal moves.
// movetime_ms is a soft budget; the search may slightly exceed it on the last move evaluated.
std::string find_best_move(int movetime_ms, int depth = 6) {
    using namespace std::chrono;
    auto deadline = steady_clock::now() + milliseconds(movetime_ms);

    chess::Movelist moves;
    chess::movegen::legalmoves(moves, g_board);
    if (moves.empty()) return "0000";

    chess::Move best_move  = moves[0];
    float       alpha      = -1.0f;
    float       beta       =  2.0f;

    for (auto& move : moves) {
        update_on_push(move);
        g_board.makeMove(move);
        float score = -alpha_beta(depth - 1, -beta, -alpha);
        g_board.unmakeMove(move);
        update_on_pop();

        if (score > alpha) {
            alpha     = score;
            best_move = move;
        }

        if (steady_clock::now() >= deadline) break;
    }

    return chess::uci::moveToUci(best_move);
}


// ── UCI protocol helpers ───────────────────────────────────────────────────────

// Parses a UCI "position" command from iss; updates g_board and resets the accumulator.
// Resets g_ply to 0 and calls compute_accumulator() for the final position.
void handle_position(std::istringstream& iss) {
    std::string token;
    iss >> token;

    if (token == "startpos") {
        g_board = chess::Board();
        iss >> token;   // consume optional "moves" keyword
    } else if (token == "fen") {
        std::string fen;
        // FEN is 6 space-separated fields
        for (int i = 0; i < 6 && (iss >> token); i++) {
            if (i > 0) fen += ' ';
            fen += token;
        }
        g_board = chess::Board(fen);
        iss >> token;   // consume optional "moves" keyword
    }

    if (token == "moves") {
        while (iss >> token) {
            chess::Move mv = chess::uci::uciToMove(g_board, token);
            update_on_push(mv);
            g_board.makeMove(mv);
        }
    }

    g_ply = 0;
    compute_accumulator();
}

// Parses a UCI "go" command from iss and writes "bestmove <move>" to stdout.
// Respects movetime; ignores wtime/btime/winc/binc.
void handle_go(std::istringstream& iss) {
    int movetime = 5000;   // default: 5 seconds
    std::string token;
    while (iss >> token) {
        if (token == "movetime") iss >> movetime;
    }

    std::cerr << "[DEBUG] eval=" << evaluate() << "  fen=" << g_board.getFen() << "\n";

    std::string best = find_best_move(movetime);
    std::cout << "bestmove " << best << "\n" << std::flush;
}


// Runs the UCI protocol loop, reading commands from stdin until "quit".
// Loads weights on "isready" if not already loaded.
void uci_loop() {
    std::string line, token;
    std::string weights_path = "nnue_weights.bin";   // default: same dir as binary

    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        iss >> token;

        if (token == "uci") {
            std::cout << "id name KiranNNUE\n"
                      << "id author Kiran\n"
                      << "option name WeightsFile type string default nnue_weights.bin\n"
                      << "uciok\n" << std::flush;
        }
        else if (token == "setoption") {
            // "setoption name WeightsFile value <path>"
            std::string kw, opt_name, val_kw, opt_val;
            iss >> kw >> opt_name >> val_kw >> opt_val;
            if (opt_name == "WeightsFile") {
                weights_path = opt_val;
                if (!load_weights(weights_path))
                    std::cerr << "[WARN] Could not load weights from: " << weights_path << "\n";
                else
                    std::cerr << "[INFO] Weights loaded from: " << weights_path << "\n";
            }
        }
        else if (token == "isready") {
            if (!g_weights_loaded)
                load_weights(weights_path);
            std::cout << "readyok\n" << std::flush;
        }
        else if (token == "ucinewgame") {
            g_board = chess::Board();
            g_ply   = 0;
        }
        else if (token == "position") {
            handle_position(iss);
        }
        else if (token == "go") {
            handle_go(iss);
        }
        else if (token == "quit") {
            break;
        }
        // Unknown commands are silently ignored (required by UCI spec)
    }
}


int main() {
    // Disable stdio sync for faster line-buffered I/O with the GUI wrapper.
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    uci_loop();
    return 0;
}
