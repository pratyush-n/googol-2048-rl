/*
 * Fast C-accelerated 2048 simulator supporting exponents up to 2^65534 (way past Googol 2^333 > 10^100),
 * parallel vectorized stepping, Classic & Googol Adaptive spawn modes, Random & Evil tile generators,
 * Expectimax / Heuristic baselines, and fast N-Tuple TD(0) Afterstate RL with 8x dihedral symmetry.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define BOARD_SIZE 16
#define GOOGOL_EXP 333  /* 2^333 ~= 1.7498e100 > 10^100 */

/* Spawn / Progression modes */
#define PROG_CLASSIC 0
#define PROG_GOOGOL_10 1   /* floor = max(1, max_exp - 10) when max_exp >= 12 */
#define PROG_GOOGOL_7 2    /* floor = max(1, max_exp - 7)  when max_exp >= 9  */

/* Tile generators */
#define GEN_RANDOM 0
#define GEN_EVIL 1

/* Fast thread-safe xorshift64* PRNG */
static inline uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline double rand_uniform(uint64_t *state) {
    return (double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static inline uint16_t board_max_exp(const uint16_t *b) {
    uint16_t m = 0;
    for (int i = 0; i < 16; i++) {
        if (b[i] > m) m = b[i];
    }
    return m;
}

static inline uint16_t compute_spawn_floor(uint16_t max_exp, int prog_mode) {
    if (prog_mode == PROG_GOOGOL_10) {
        if (max_exp >= 12) return (uint16_t)(max_exp - 10);
        return 1;
    } else if (prog_mode == PROG_GOOGOL_7) {
        if (max_exp >= 9) return (uint16_t)(max_exp - 7);
        return 1;
    }
    return 1;
}

/* Slide one 4-tile line towards index 0. Returns 1 if changed.
 * Appends merged exponents (new value e+1) to merged_exps. */
static inline int slide_line(uint16_t line[4], uint16_t *merged_exps, int *merge_count) {
    uint16_t orig[4] = {line[0], line[1], line[2], line[3]};
    uint16_t tmp[4] = {0, 0, 0, 0};
    int pos = 0;
    for (int i = 0; i < 4; i++) {
        if (line[i] != 0) tmp[pos++] = line[i];
    }
    uint16_t out[4] = {0, 0, 0, 0};
    int out_pos = 0;
    for (int i = 0; i < pos; i++) {
        if (i + 1 < pos && tmp[i] == tmp[i + 1]) {
            uint16_t next_e = (uint16_t)(tmp[i] + 1);
            out[out_pos++] = next_e;
            if (merged_exps && merge_count && *merge_count < 8) {
                merged_exps[(*merge_count)++] = next_e;
            }
            i++; /* skip next */
        } else {
            out[out_pos++] = tmp[i];
        }
    }
    int changed = 0;
    for (int i = 0; i < 4; i++) {
        line[i] = out[i];
        if (line[i] != orig[i]) changed = 1;
    }
    return changed;
}

/* Apply move (0=UP, 1=RIGHT, 2=DOWN, 3=LEFT) to board in-place.
 * Returns 1 if board changed, 0 if invalid move. */
int apply_move_raw(uint16_t *b, int action, uint16_t *merged_exps, int *merge_count) {
    int moved = 0;
    if (merge_count) *merge_count = 0;
    uint16_t line[4];

    if (action == 3) { /* LEFT */
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) line[c] = b[r * 4 + c];
            if (slide_line(line, merged_exps, merge_count)) moved = 1;
            for (int c = 0; c < 4; c++) b[r * 4 + c] = line[c];
        }
    } else if (action == 1) { /* RIGHT */
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) line[c] = b[r * 4 + (3 - c)];
            if (slide_line(line, merged_exps, merge_count)) moved = 1;
            for (int c = 0; c < 4; c++) b[r * 4 + (3 - c)] = line[c];
        }
    } else if (action == 0) { /* UP */
        for (int c = 0; c < 4; c++) {
            for (int r = 0; r < 4; r++) line[r] = b[r * 4 + c];
            if (slide_line(line, merged_exps, merge_count)) moved = 1;
            for (int r = 0; r < 4; r++) b[r * 4 + c] = line[r];
        }
    } else if (action == 2) { /* DOWN */
        for (int c = 0; c < 4; c++) {
            for (int r = 0; r < 4; r++) line[r] = b[(3 - r) * 4 + c];
            if (slide_line(line, merged_exps, merge_count)) moved = 1;
            for (int r = 0; r < 4; r++) b[(3 - r) * 4 + c] = line[r];
        }
    }
    return moved;
}

/* Promote any tiles strictly below spawn_floor so adaptive Googol mode never deadlocks. */
static inline void apply_floor_promotion(uint16_t *b, uint16_t floor_val) {
    if (floor_val <= 1) return;
    for (int i = 0; i < 16; i++) {
        if (b[i] > 0 && b[i] < floor_val) {
            b[i] = floor_val;
        }
    }
}

/* Check which moves are legal; writes 4 flags (0 or 1) to mask and returns count of legal moves. */
int get_legal_moves(const uint16_t *b, uint8_t mask[4]) {
    int count = 0;
    uint16_t tmp[16];
    for (int a = 0; a < 4; a++) {
        memcpy(tmp, b, sizeof(tmp));
        mask[a] = (uint8_t)apply_move_raw(tmp, a, NULL, NULL);
        count += mask[a];
    }
    return count;
}

/* Fast scale-invariant board heuristic (works identically at 2048 or 10^100!) */
static double eval_heuristic_board(const uint16_t *b, uint16_t floor_val) {
    static const double snake[16] = {
        65536, 32768, 16384, 8192,
          512,  1024,  2048, 4096,
          256,   128,    64,   32,
            2,     4,     8,   16
    };
    int empty = 0;
    double snake_score = 0.0;
    double mono = 0.0;
    double smooth = 0.0;
    int merges = 0;

    int rel[16];
    for (int i = 0; i < 16; i++) {
        if (b[i] == 0) {
            empty++;
            rel[i] = 0;
        } else {
            int r = (int)b[i] - (int)floor_val + 1;
            if (r < 1) r = 1;
            if (r > 18) r = 18;
            rel[i] = r;
            /* Weighted snake gradient (using pow(2, r) capped safely) */
            snake_score += snake[i] * (double)(1 << (r > 15 ? 15 : r));
        }
    }

    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            int v = rel[r * 4 + c];
            if (v == 0) continue;
            if (c < 3 && rel[r * 4 + c + 1] > 0) {
                int diff = abs(v - rel[r * 4 + c + 1]);
                smooth -= diff * diff;
                if (diff == 0) merges += v;
            }
            if (r < 3 && rel[(r + 1) * 4 + c] > 0) {
                int diff = abs(v - rel[(r + 1) * 4 + c]);
                smooth -= diff * diff;
                if (diff == 0) merges += v;
            }
        }
    }

    /* Row/col monotonicity */
    for (int r = 0; r < 4; r++) {
        double inc = 0, dec = 0;
        for (int c = 0; c < 3; c++) {
            int a = rel[r * 4 + c], d = rel[r * 4 + c + 1];
            if (a > d) dec += (a - d);
            else inc += (d - a);
        }
        mono -= (inc < dec ? inc : dec);
    }
    for (int c = 0; c < 4; c++) {
        double inc = 0, dec = 0;
        for (int r = 0; r < 3; r++) {
            int a = rel[r * 4 + c], d = rel[(r + 1) * 4 + c];
            if (a > d) dec += (a - d);
            else inc += (d - a);
        }
        mono -= (inc < dec ? inc : dec);
    }

    return snake_score * 0.0005 + empty * 35.0 + merges * 12.0 + mono * 8.0 + smooth * 1.5;
}

/* Spawn one tile according to generator (0=Random, 1=Evil) and spawn_floor. */
int spawn_tile(uint16_t *b, uint16_t spawn_floor, int gen_mode, uint64_t *rng_state) {
    int empties[16];
    int n_empty = 0;
    for (int i = 0; i < 16; i++) {
        if (b[i] == 0) empties[n_empty++] = i;
    }
    if (n_empty == 0) return 0;

    if (gen_mode == GEN_RANDOM) {
        int idx = empties[xorshift64(rng_state) % (uint64_t)n_empty];
        uint16_t val = (rand_uniform(rng_state) < 0.9) ? spawn_floor : (uint16_t)(spawn_floor + 1);
        b[idx] = val;
        return 1;
    } else {
        /* Evil tile generator: choose worst (position, tile) minimizing player's best next move */
        int best_idx = empties[0];
        uint16_t best_val = spawn_floor;
        double worst_score = 1e30;

        for (int e = 0; e < n_empty; e++) {
            int pos = empties[e];
            for (int v_off = 0; v_off <= 1; v_off++) {
                uint16_t v = (uint16_t)(spawn_floor + v_off);
                b[pos] = v;
                /* Evaluate best player reply */
                double best_reply = -1e30;
                uint16_t tmp[16];
                int any_move = 0;
                for (int a = 0; a < 4; a++) {
                    memcpy(tmp, b, sizeof(tmp));
                    if (apply_move_raw(tmp, a, NULL, NULL)) {
                        any_move = 1;
                        double sc = eval_heuristic_board(tmp, spawn_floor);
                        if (sc > best_reply) best_reply = sc;
                    }
                }
                if (!any_move) best_reply = -1e18;
                /* Slight jitter to break ties */
                best_reply += rand_uniform(rng_state) * 1e-4;
                if (best_reply < worst_score) {
                    worst_score = best_reply;
                    best_idx = pos;
                    best_val = v;
                }
                b[pos] = 0;
            }
        }
        b[best_idx] = best_val;
        return 1;
    }
}

/* Reset a single board (2 initial tiles). */
void reset_board(uint16_t *b, uint16_t *spawn_floor_out, int prog_mode, int gen_mode, uint64_t *rng_state) {
    memset(b, 0, sizeof(uint16_t) * 16);
    uint16_t fl = 1;
    spawn_tile(b, fl, GEN_RANDOM, rng_state);
    spawn_tile(b, fl, GEN_RANDOM, rng_state);
    if (spawn_floor_out) *spawn_floor_out = compute_spawn_floor(board_max_exp(b), prog_mode);
}

/*
 * Step a batch of N environments in parallel!
 * Returns for each env:
 * - boards[n*16 .. n*16+15] updated in place
 * - spawn_floors[n] updated in place
 * - moved_out[n]: 1 if valid move, 0 if invalid
 * - done_out[n]: 1 if game over after step
 * - merge_counts_out[n]: number of merges (0..8)
 * - merged_exps_out[n*8 .. n*8+7]: merged tile exponents (for exact BigInt scoring)
 * - rel_rewards_out[n]: scale-invariant RL reward for this step
 */
void step_batch(
    int n_envs,
    uint16_t *boards,
    uint16_t *spawn_floors,
    const int32_t *actions,
    int prog_mode,
    int gen_mode,
    uint64_t *rng_states,
    uint8_t *moved_out,
    uint8_t *done_out,
    int32_t *merge_counts_out,
    uint16_t *merged_exps_out,
    float *rel_rewards_out
) {
    for (int i = 0; i < n_envs; i++) {
        uint16_t *b = boards + i * 16;
        uint16_t *m_exps = merged_exps_out + i * 8;
        int m_cnt = 0;
        uint16_t old_floor = spawn_floors[i];
        uint16_t old_max = board_max_exp(b);

        int moved = apply_move_raw(b, actions[i], m_exps, &m_cnt);
        moved_out[i] = (uint8_t)moved;
        merge_counts_out[i] = m_cnt;

        float r = 0.0f;
        if (moved) {
            /* Scale-invariant merge reward: sum of 2^(e - old_floor + 1) normalized,
             * OR sum of (e - old_floor + 1) so gradients stay well-behaved up to 10^100! */
            for (int m = 0; m < m_cnt; m++) {
                int rel = (int)m_exps[m] - (int)old_floor + 1;
                if (rel < 1) rel = 1;
                if (rel > 16) rel = 16;
                r += (float)(1 << rel);
            }
            uint16_t new_max = board_max_exp(b);
            uint16_t new_floor = compute_spawn_floor(new_max, prog_mode);
            if (new_floor > old_floor) {
                apply_floor_promotion(b, new_floor);
                spawn_floors[i] = new_floor;
            }
            /* Small bonus for reaching a new max exponent milestone */
            if (new_max > old_max && new_max >= 8) {
                r += 64.0f;
            }
            spawn_tile(b, spawn_floors[i], gen_mode, &rng_states[i]);
        } else {
            r = -2.0f;
        }

        rel_rewards_out[i] = r;
        uint8_t mask[4];
        done_out[i] = (get_legal_moves(b, mask) == 0) ? 1 : 0;
    }
}

/* ============================================================================
 * Built-in AI Policies: Expectimax (Smart) and Priority Heuristic
 * ============================================================================ */

static double expectimax_node(const uint16_t *b, uint16_t floor_val, int depth, int is_player) {
    if (depth == 0) {
        return eval_heuristic_board(b, floor_val);
    }
    if (is_player) {
        double best = -1e20;
        int any = 0;
        uint16_t tmp[16];
        for (int a = 0; a < 4; a++) {
            memcpy(tmp, b, sizeof(tmp));
            if (apply_move_raw(tmp, a, NULL, NULL)) {
                any = 1;
                double v = expectimax_node(tmp, floor_val, depth - 1, 0);
                if (v > best) best = v;
            }
        }
        return any ? best : -1e15;
    } else {
        int empties[16];
        int n = 0;
        for (int i = 0; i < 16; i++) {
            if (b[i] == 0) empties[n++] = i;
        }
        if (n == 0) return eval_heuristic_board(b, floor_val);
        /* Cap branching if many empty cells to stay super fast */
        int step = (n > 6 && depth > 1) ? 2 : 1;
        double sum = 0.0;
        int cnt = 0;
        uint16_t tmp[16];
        memcpy(tmp, b, sizeof(tmp));
        for (int i = 0; i < n; i += step) {
            int pos = empties[i];
            tmp[pos] = floor_val;
            double v1 = expectimax_node(tmp, floor_val, depth - 1, 1);
            tmp[pos] = (uint16_t)(floor_val + 1);
            double v2 = expectimax_node(tmp, floor_val, depth - 1, 1);
            tmp[pos] = 0;
            sum += 0.9 * v1 + 0.1 * v2;
            cnt++;
        }
        return sum / (double)cnt;
    }
}

void choose_expectimax_batch(
    int n_envs,
    const uint16_t *boards,
    const uint16_t *spawn_floors,
    int depth,
    int32_t *actions_out
) {
    for (int i = 0; i < n_envs; i++) {
        const uint16_t *b = boards + i * 16;
        uint16_t fl = spawn_floors[i];
        /* Adaptive depth: deeper when board is crowded */
        int empties = 0;
        for (int k = 0; k < 16; k++) if (b[k] == 0) empties++;
        int d = depth;
        if (empties <= 4 && d < 4) d = 4;

        int best_a = 0;
        double best_v = -1e30;
        uint16_t tmp[16];
        for (int a = 0; a < 4; a++) {
            memcpy(tmp, b, sizeof(tmp));
            if (apply_move_raw(tmp, a, NULL, NULL)) {
                double v = expectimax_node(tmp, fl, d - 1, 0);
                if (v > best_v) {
                    best_v = v;
                    best_a = a;
                }
            }
        }
        actions_out[i] = best_a;
    }
}

void choose_priority_batch(
    int n_envs,
    const uint16_t *boards,
    const uint16_t *spawn_floors,
    int32_t *actions_out
) {
    /* 1-ply greedy heuristic (Priority-based, matching screenshot) */
    choose_expectimax_batch(n_envs, boards, spawn_floors, 1, actions_out);
}

/* ============================================================================
 * Scale-Invariant N-Tuple TD(0) Afterstate RL Engine (with 8x Symmetry!)
 *
 * Uses 6 complementary 4-tuples, each indexed by 4 relative tile exponents in [0..15]:
 *   0 = empty
 *   1..15 = clamp(exp - spawn_floor + 1, 1, 15)
 * Total weights: 6 * 16^4 = 393,216 floats (~1.5 MB, fits in CPU cache!).
 * Because inputs are relative to spawn_floor, a policy trained on 2..4096
 * generalizes seamlessly all the way to 2^333 (Googol 10^100)!
 * ============================================================================ */

#define NUM_TUPLES 6
#define TUPLE_LUT_SIZE 65536 /* 16^4 */

/* Base 4-tuple shapes on a 4x4 grid (indices 0..15) */
static const int BASE_TUPLES[NUM_TUPLES][4] = {
    {0, 1, 2, 3},   /* outer row */
    {4, 5, 6, 7},   /* inner row */
    {0, 1, 4, 5},   /* corner 2x2 */
    {1, 2, 5, 6},   /* edge-mid 2x2 */
    {5, 6, 9, 10},  /* center 2x2 */
    {0, 1, 2, 4}    /* corner L-shape */
};

/* Precomputed 8 dihedral symmetries (4 rotations x 2 reflections) */
static int SYM_INDEX[8][16];
static int SYM_INIT = 0;

static void init_symmetries(void) {
    if (SYM_INIT) return;
    for (int s = 0; s < 8; s++) {
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                int nr = r, nc = c;
                int rot = s & 3;
                int flip = (s >> 2) & 1;
                if (flip) nc = 3 - nc;
                for (int k = 0; k < rot; k++) {
                    int tr = nc;
                    int tc = 3 - nr;
                    nr = tr;
                    nc = tc;
                }
                SYM_INDEX[s][r * 4 + c] = nr * 4 + nc;
            }
        }
    }
    SYM_INIT = 1;
}

static inline int rel_encode(uint16_t tile, uint16_t floor_val) {
    if (tile == 0) return 0;
    int v = (int)tile - (int)floor_val + 1;
    if (v < 1) v = 1;
    if (v > 15) v = 15;
    return v;
}

static inline float ntuple_eval(const float *weights, const uint16_t *b, uint16_t floor_val) {
    init_symmetries();
    int enc[16];
    for (int i = 0; i < 16; i++) enc[i] = rel_encode(b[i], floor_val);

    float sum = 0.0f;
    for (int t = 0; t < NUM_TUPLES; t++) {
        const float *lut = weights + t * TUPLE_LUT_SIZE;
        int i0 = BASE_TUPLES[t][0];
        int i1 = BASE_TUPLES[t][1];
        int i2 = BASE_TUPLES[t][2];
        int i3 = BASE_TUPLES[t][3];
        for (int s = 0; s < 8; s++) {
            int idx = (enc[SYM_INDEX[s][i0]] << 12) |
                      (enc[SYM_INDEX[s][i1]] << 8)  |
                      (enc[SYM_INDEX[s][i2]] << 4)  |
                      (enc[SYM_INDEX[s][i3]]);
            sum += lut[idx];
        }
    }
    return sum;
}

static inline void ntuple_update(float *weights, const uint16_t *b, uint16_t floor_val, float delta) {
    init_symmetries();
    int enc[16];
    for (int i = 0; i < 16; i++) enc[i] = rel_encode(b[i], floor_val);

    /* Divide delta across all NUM_TUPLES * 8 lookups */
    float step = delta / (float)(NUM_TUPLES * 8);
    for (int t = 0; t < NUM_TUPLES; t++) {
        float *lut = weights + t * TUPLE_LUT_SIZE;
        int i0 = BASE_TUPLES[t][0];
        int i1 = BASE_TUPLES[t][1];
        int i2 = BASE_TUPLES[t][2];
        int i3 = BASE_TUPLES[t][3];
        for (int s = 0; s < 8; s++) {
            int idx = (enc[SYM_INDEX[s][i0]] << 12) |
                      (enc[SYM_INDEX[s][i1]] << 8)  |
                      (enc[SYM_INDEX[s][i2]] << 4)  |
                      (enc[SYM_INDEX[s][i3]]);
            lut[idx] += step;
        }
    }
}

/* Compute relative step reward from merged exponents */
static inline float compute_rel_merge_reward(const uint16_t *merged_exps, int m_cnt, uint16_t floor_val) {
    float r = 0.0f;
    for (int m = 0; m < m_cnt; m++) {
        int rel = (int)merged_exps[m] - (int)floor_val + 1;
        if (rel < 1) rel = 1;
        if (rel > 15) rel = 15;
        r += (float)(1 << rel);
    }
    return r;
}

/*
 * Perform one full parallel N-Tuple TD(0) afterstate RL step across N environments!
 * For each env:
 *   1. Evaluates all legal actions via r + V(afterstate).
 *   2. Picks greedy action (or epsilon-random).
 *   3. Updates V(prev_afterstate) toward r + V(curr_afterstate) (or 0 if terminal).
 *   4. Applies floor promotion + spawns next tile.
 *   5. Outputs merged exponents, done flags, mean absolute TD error.
 */
float ntuple_train_step_batch(
    int n_envs,
    float *weights,
    uint16_t *boards,
    uint16_t *spawn_floors,
    uint16_t *prev_afterstates,
    uint16_t *prev_floors,
    uint8_t *has_prev,
    float alpha,
    float epsilon,
    int train_enabled,
    int prog_mode,
    int gen_mode,
    uint64_t *rng_states,
    int32_t *actions_out,
    uint8_t *done_out,
    int32_t *merge_counts_out,
    uint16_t *merged_exps_out,
    float *rel_rewards_out
) {
    double total_abs_td = 0.0;
    int td_updates = 0;

    for (int i = 0; i < n_envs; i++) {
        uint16_t *b = boards + i * 16;
        uint16_t fl = spawn_floors[i];

        uint16_t cand_boards[4][16];
        uint16_t cand_merges[4][8];
        int cand_mcnt[4];
        float cand_r[4];
        float cand_v[4];
        int legal_actions[4];
        int n_legal = 0;

        int best_a = -1;
        float best_q = -1e30f;

        for (int a = 0; a < 4; a++) {
            memcpy(cand_boards[a], b, sizeof(uint16_t) * 16);
            cand_mcnt[a] = 0;
            if (apply_move_raw(cand_boards[a], a, cand_merges[a], &cand_mcnt[a])) {
                legal_actions[n_legal++] = a;
                float r = compute_rel_merge_reward(cand_merges[a], cand_mcnt[a], fl);
                /* Evaluate afterstate with updated floor if max tile increased */
                uint16_t new_max = board_max_exp(cand_boards[a]);
                uint16_t new_fl = compute_spawn_floor(new_max, prog_mode);
                if (new_fl > fl) {
                    apply_floor_promotion(cand_boards[a], new_fl);
                }
                float v = ntuple_eval(weights, cand_boards[a], new_fl);
                cand_r[a] = r;
                cand_v[a] = v;
                float q = r + v;
                if (q > best_q) {
                    best_q = q;
                    best_a = a;
                }
            }
        }

        if (n_legal == 0) {
            /* Terminal state: update prev_afterstate towards 0 */
            if (train_enabled && has_prev[i]) {
                float v_prev = ntuple_eval(weights, prev_afterstates + i * 16, prev_floors[i]);
                float td_err = 0.0f - v_prev;
                ntuple_update(weights, prev_afterstates + i * 16, prev_floors[i], alpha * td_err);
                total_abs_td += fabs((double)td_err);
                td_updates++;
            }
            has_prev[i] = 0;
            actions_out[i] = 0;
            done_out[i] = 1;
            merge_counts_out[i] = 0;
            rel_rewards_out[i] = 0.0f;
            continue;
        }

        /* Action selection (greedy or epsilon-random) */
        int chosen_a = best_a;
        if (train_enabled && epsilon > 0.0f && rand_uniform(&rng_states[i]) < (double)epsilon) {
            chosen_a = legal_actions[xorshift64(&rng_states[i]) % (uint64_t)n_legal];
        }

        /* TD(0) Afterstate update: V(s'_prev) <- V(s'_prev) + alpha * (r_best + V(s'_best) - V(s'_prev))
         * Using Q-learning/greedy target (best_q) even during epsilon exploration! */
        if (train_enabled && has_prev[i]) {
            float v_prev = ntuple_eval(weights, prev_afterstates + i * 16, prev_floors[i]);
            float td_err = best_q - v_prev;
            ntuple_update(weights, prev_afterstates + i * 16, prev_floors[i], alpha * td_err);
            total_abs_td += fabs((double)td_err);
            td_updates++;
        }

        /* Commit chosen afterstate */
        memcpy(b, cand_boards[chosen_a], sizeof(uint16_t) * 16);
        uint16_t new_max = board_max_exp(b);
        uint16_t new_fl = compute_spawn_floor(new_max, prog_mode);
        spawn_floors[i] = new_fl;

        /* Save afterstate for next TD update */
        memcpy(prev_afterstates + i * 16, b, sizeof(uint16_t) * 16);
        prev_floors[i] = new_fl;
        has_prev[i] = 1;

        /* Copy merge outputs */
        actions_out[i] = chosen_a;
        merge_counts_out[i] = cand_mcnt[chosen_a];
        memcpy(merged_exps_out + i * 8, cand_merges[chosen_a], sizeof(uint16_t) * (size_t)cand_mcnt[chosen_a]);
        rel_rewards_out[i] = cand_r[chosen_a];

        /* Spawn next tile */
        spawn_tile(b, spawn_floors[i], gen_mode, &rng_states[i]);

        /* Check if terminal after spawn */
        uint8_t mask[4];
        if (get_legal_moves(b, mask) == 0) {
            done_out[i] = 1;
            if (train_enabled && has_prev[i]) {
                float v_prev = ntuple_eval(weights, prev_afterstates + i * 16, prev_floors[i]);
                float td_err = 0.0f - v_prev;
                ntuple_update(weights, prev_afterstates + i * 16, prev_floors[i], alpha * td_err);
                total_abs_td += fabs((double)td_err);
                td_updates++;
            }
            has_prev[i] = 0;
        } else {
            done_out[i] = 0;
        }
    }

    return td_updates > 0 ? (float)(total_abs_td / (double)td_updates) : 0.0f;
}

/* Evaluate all 4 candidate afterstates for a batch of boards (used by PyTorch Afterstate DQN!) */
void get_afterstates_batch(
    int n_envs,
    const uint16_t *boards,
    const uint16_t *spawn_floors,
    int prog_mode,
    uint16_t *afterstates_out,   /* shape: (n_envs, 4, 16) */
    uint16_t *after_floors_out,  /* shape: (n_envs, 4) */
    uint8_t *legal_mask_out,     /* shape: (n_envs, 4) */
    float *rel_rewards_out       /* shape: (n_envs, 4) */
) {
    for (int i = 0; i < n_envs; i++) {
        const uint16_t *b = boards + i * 16;
        uint16_t fl = spawn_floors[i];
        for (int a = 0; a < 4; a++) {
            uint16_t *dst = afterstates_out + (i * 4 + a) * 16;
            memcpy(dst, b, sizeof(uint16_t) * 16);
            uint16_t m_exps[8];
            int m_cnt = 0;
            int moved = apply_move_raw(dst, a, m_exps, &m_cnt);
            legal_mask_out[i * 4 + a] = (uint8_t)moved;
            if (moved) {
                rel_rewards_out[i * 4 + a] = compute_rel_merge_reward(m_exps, m_cnt, fl);
                uint16_t new_max = board_max_exp(dst);
                uint16_t new_fl = compute_spawn_floor(new_max, prog_mode);
                if (new_fl > fl) apply_floor_promotion(dst, new_fl);
                after_floors_out[i * 4 + a] = new_fl;
            } else {
                rel_rewards_out[i * 4 + a] = 0.0f;
                after_floors_out[i * 4 + a] = fl;
            }
        }
    }
}
