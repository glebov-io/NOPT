#include "multispin_casci_wrap.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

#include "block2_casci_wrap.h"
#include "common_vars.h"   // out_stream

multispin_casci_wrap::multispin_casci_wrap(std::vector<std::unique_ptr<casci_solver>> solvers) {
    for (std::unique_ptr<casci_solver>& ci : solvers) {
        const int n = ci->n_states();
        blocks_.push_back({std::move(ci), n_s_, n, (double)n});
        n_s_ += n;
    }
    w_sum_ = n_s_;
    E_states_.assign(n_s_, 0.0);
}

const multispin_casci_wrap::block& multispin_casci_wrap::block_of(int i) const {
    size_t k = blocks_.size() - 1;
    while (k > 0 && i < blocks_[k].first)
        k--;
    return blocks_[k];
}
bool multispin_casci_wrap::all_blocks(bool (casci_solver::*query)() const) const {
    return std::all_of(blocks_.begin(), blocks_.end(),
                       [query](const block& b) { return (b.ci.get()->*query)(); });
}

// ----------------------- configuration / lifecycle -----------------------------------
void multispin_casci_wrap::init_state_storage(int, int i_set) {
    for (block& b : blocks_)
        b.ci->init_state_storage(b.n_s, i_set);
}
bool multispin_casci_wrap::has_coef(int i_set) const {
    return std::all_of(blocks_.begin(), blocks_.end(),
                       [i_set](const block& b) { return b.ci->has_coef(i_set); });
}
void multispin_casci_wrap::snapshot_states(int i_set) {
    for (block& b : blocks_)
        b.ci->snapshot_states(i_set);
}
void multispin_casci_wrap::set_act_rep_num(int* rep_num) {
    for (block& b : blocks_)
        b.ci->set_act_rep_num(rep_num);
}
void multispin_casci_wrap::import_integrals(double* aaaa, double* f_act, double e_core) {
    for (block& b : blocks_)
        b.ci->import_integrals(aaaa, f_act, e_core);
}
void multispin_casci_wrap::import_lambda(double* lambda_act, double lambda_core) {
    for (block& b : blocks_)
        b.ci->import_lambda(lambda_act, lambda_core);
}
void multispin_casci_wrap::PT2_import_data(double* ext_T3, double* ext_T3_AB, double* ext_T2,
                                           double* ext_T2_AB, double* ext_T1, double ext_T0) {
    for (block& b : blocks_)
        b.ci->PT2_import_data(ext_T3, ext_T3_AB, ext_T2, ext_T2_AB, ext_T1, ext_T0);
}
// The four matrices are linear in the densities, the constant in U_EA enters with total weight 1:
// the weighted sum over the blocks is the result for the averaged densities.
int multispin_casci_wrap::calc_IPEA_single(double* U_IP, double* H_IP, double* U_EA, double* H_EA,
                                           int a, std::vector<double> avecoe) {
    const size_t blk = (size_t)n_act() * n_act();
    double* out[4] = {U_IP, H_IP, U_EA, H_EA};
    for (double* x : out)
        std::fill(x, x + blk, 0.0);
    std::vector<double> scr(4 * blk);
    const double w_sum = std::accumulate(avecoe.begin(), avecoe.begin() + n_s_, 0.0);
    for (block& b : blocks_) {
        const std::vector<double> w(avecoe.begin() + b.first, avecoe.begin() + b.first + b.n_s);
        const double w_b = std::accumulate(w.begin(), w.end(), 0.0);
        if (w_b <= 0.0)
            continue;
        b.ci->calc_IPEA_single(&scr[0], &scr[blk], &scr[2 * blk], &scr[3 * blk], a, w);
        for (int m = 0; m < 4; m++)
            for (size_t k = 0; k < blk; k++)
                out[m][k] += w_b / w_sum * scr[m * blk + k];
    }
    return 0;
}
void multispin_casci_wrap::set_localization(const double* U) {
    for (block& b : blocks_)
        b.ci->set_localization(U);
}
void multispin_casci_wrap::set_active_rotation(const double* R) {
    for (block& b : blocks_)
        b.ci->set_active_rotation(R);
}
void multispin_casci_wrap::set_report_rotation(const double* U) {
    for (block& b : blocks_)
        b.ci->set_report_rotation(U);
}
bool multispin_casci_wrap::report_rotation(std::vector<double>& U) const {
    return blocks_[0].ci->report_rotation(U);   // every block holds the same one
}
void multispin_casci_wrap::set_state_weights(const double* w, int) {
    w_sum_ = 0.0;
    for (block& b : blocks_) {
        b.w = b.n_s;   // no weights: all states equal
        if (w != nullptr) {
            b.w = 0.0;
            for (int i = 0; i < b.n_s; i++)
                b.w += w[b.first + i];
        }
        // A block of weight 0 averages with equal weights: a slice of zeros cannot be normalized.
        b.ci->set_state_weights(w != nullptr && b.w > 0.0 ? w + b.first : nullptr, b.n_s);
        w_sum_ += b.w;
    }
}

// ----------------------- dressed and named operators -----------------------------------
bool multispin_casci_wrap::supports_dressed_import()   const { return all_blocks(&casci_solver::supports_dressed_import); }
bool multispin_casci_wrap::supports_operator_handles() const { return all_blocks(&casci_solver::supports_operator_handles); }
void multispin_casci_wrap::import_dressed_operator(const double* h1_total, const double* h2_total,
                                                   const double* h3_total, double const_total) {
    for (block& b : blocks_)
        b.ci->import_dressed_operator(h1_total, h2_total, h3_total, const_total);
}
void multispin_casci_wrap::import_named_operator(int kind, const double* h1, const double* h2,
                                                 const double* h3, double c) {
    for (block& b : blocks_)
        b.ci->import_named_operator(kind, h1, h2, h3, c);
}
void multispin_casci_wrap::select_operator(int kind) {
    for (block& b : blocks_)
        b.ci->select_operator(kind);
}
int multispin_casci_wrap::solve_branch(int kind, int m, int n_sweeps, double dav_tol, bool one_site_tail) {
    int n = 0;
    for (block& b : blocks_)
        n = std::max(n, b.ci->solve_branch(kind, m, n_sweeps, dav_tol, one_site_tail));
    return n;
}
void multispin_casci_wrap::save_checkpoint(const char* name) {
    for (block& b : blocks_)
        b.ci->save_checkpoint(name);
}
void multispin_casci_wrap::load_checkpoint(const char* name) {
    for (block& b : blocks_)
        b.ci->load_checkpoint(name);
}
void multispin_casci_wrap::save_state_set(const char* name) {
    for (block& b : blocks_)
        b.ci->save_state_set(name);
}
void multispin_casci_wrap::release_named_states() {
    for (block& b : blocks_)
        b.ci->release_named_states();
}
// Writes the n_b x n_b state matrix of one block to its place in the n_s x n_s one of the run.
void multispin_casci_wrap::put_state_block(const block& b, const double* s, double* S) const {
    for (int i = 0; i < b.n_s; i++)
        for (int j = 0; j < b.n_s; j++)
            S[(size_t)(b.first + i) * n_s_ + b.first + j] = s[(size_t)i * b.n_s + j];
}
void multispin_casci_wrap::calc_S(double* S_track, int a, int b) {
    std::fill(S_track, S_track + (size_t)n_s_ * n_s_, 0.0);
    for (block& bl : blocks_) {
        std::vector<double> scr((size_t)bl.n_s * bl.n_s, 0.0);
        bl.ci->calc_S(scr.data(), a, b);
        put_state_block(bl, scr.data(), S_track);
    }
}
void multispin_casci_wrap::overlap_sets(const char* a, const char* b, double* S) {
    std::fill(S, S + (size_t)n_s_ * n_s_, 0.0);
    for (block& bl : blocks_) {
        std::vector<double> scr((size_t)bl.n_s * bl.n_s, 0.0);
        bl.ci->overlap_sets(a, b, scr.data());
        put_state_block(bl, scr.data(), S);
    }
}
void multispin_casci_wrap::expect_set(const char* name, int kind, double* E) {
    for (block& b : blocks_)
        b.ci->expect_set(name, kind, E + b.first);
}

// ----------------------- solve --------------------------------------------------------
int multispin_casci_wrap::solve(int primary, int read, bool use_prev_guess) {
    int n = 0;
    for (block& b : blocks_)
        n = std::max(n, b.ci->solve(primary, read, use_prev_guess));
    return n;
}

// ----------------------- reduced density matrices --------------------------------------
void multispin_casci_wrap::calc_DM_diag(double* gamma, int a) {
    const size_t blk = (size_t)n_act() * n_act();
    for (block& b : blocks_)
        b.ci->calc_DM_diag(gamma + b.first * blk, a);
}
void multispin_casci_wrap::G_calc(double* GAMMA) {
    const size_t n = n_act(), blk = n * n * n * n;
    std::vector<double> scr(blk);
    std::fill(GAMMA, GAMMA + blk, 0.0);
    for (block& b : blocks_) {
        if (b.w <= 0.0)
            continue;
        b.ci->G_calc(scr.data());
        const double c = b.w / w_sum_;
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < blk; k++)
            GAMMA[k] += c * scr[k];
    }
}
// Adds the n_b x n_b state matrix of every block to the n_s x n_s one of the run; the elements
// between two spins stay as the caller left them.
void multispin_casci_wrap::add_dm_blocks(void (casci_solver::*calc)(double*, int, int), double* g,
                                         int a, int b) {
    const size_t blk = (size_t)n_act() * n_act();
    for (block& bl : blocks_) {
        std::vector<double> scr(blk * bl.n_s * bl.n_s, 0.0);
        (bl.ci.get()->*calc)(scr.data(), a, b);
        for (int i = 0; i < bl.n_s; i++)
            for (int j = 0; j < bl.n_s; j++) {
                const double* s = scr.data() + ((size_t)i * bl.n_s + j) * blk;
                double* d = g + ((size_t)(bl.first + i) * n_s_ + bl.first + j) * blk;
                for (size_t k = 0; k < blk; k++)
                    d[k] += s[k];
            }
    }
}
void multispin_casci_wrap::calc_DMA(double* g, int a, int b) { add_dm_blocks(&casci_solver::calc_DMA, g, a, b); }
void multispin_casci_wrap::calc_DMB(double* g, int a, int b) { add_dm_blocks(&casci_solver::calc_DMB, g, a, b); }

bool multispin_casci_wrap::supports_g2_diag() const { return all_blocks(&casci_solver::supports_g2_diag); }
bool multispin_casci_wrap::supports_g3_diag() const { return all_blocks(&casci_solver::supports_g3_diag); }
void multispin_casci_wrap::G2_calc_diag(double* G) {
    const size_t n = n_act(), blk = n * n * n * n;
    for (block& b : blocks_)
        b.ci->G2_calc_diag(G + b.first * blk);
}
void multispin_casci_wrap::G3_calc_diag(double* G3, int state) {
    const block& b = block_of(state);
    b.ci->G3_calc_diag(G3, state - b.first);
}

// ----------------------- queries --------------------------------------------------------
int    multispin_casci_wrap::n_act()    const { return blocks_[0].ci->n_act(); }
int    multispin_casci_wrap::n_states() const { return n_s_; }
int    multispin_casci_wrap::mult()     const { return 0; }
double multispin_casci_wrap::E_core()   const { return blocks_[0].ci->E_core(); }
double multispin_casci_wrap::E_state(int i)  const { const block& b = block_of(i); return b.ci->E_state(i - b.first); }
double multispin_casci_wrap::S2_state(int i) const { const block& b = block_of(i); return b.ci->S2_state(i - b.first); }
double multispin_casci_wrap::L2_state(int i) const { const block& b = block_of(i); return b.ci->L2_state(i - b.first); }
double multispin_casci_wrap::P_state(int i)  const { const block& b = block_of(i); return b.ci->P_state(i - b.first); }
double* multispin_casci_wrap::E_states_ptr() const {
    for (int i = 0; i < n_s_; i++)
        E_states_[i] = E_state(i);
    return E_states_.data();
}

// NaN (not measured) in any block stays NaN.
static double max_or_nan(double a, double b) {
    return std::isnan(a) || std::isnan(b) ? std::numeric_limits<double>::quiet_NaN() : std::max(a, b);
}

double multispin_casci_wrap::last_solve_resid() const {
    double r = 0.0;
    for (const block& b : blocks_)
        r = max_or_nan(r, b.ci->last_solve_resid());
    return r;
}
bool multispin_casci_wrap::last_solve_hit_max() const {
    return std::any_of(blocks_.begin(), blocks_.end(),
                       [](const block& b) { return b.ci->last_solve_hit_max(); });
}
double multispin_casci_wrap::last_order_drift() const {
    double r = std::numeric_limits<double>::quiet_NaN();
    for (const block& b : blocks_)
        r = std::fmax(r, b.ci->last_order_drift());   // fmax drops the NaN of a block with nothing pinned
    return r;
}
double multispin_casci_wrap::last_solve_dw() const {
    double r = 0.0;
    for (const block& b : blocks_)
        r = max_or_nan(r, b.ci->last_solve_dw());
    return r;
}
double multispin_casci_wrap::last_solve_trunc_de() const {
    double r = 0.0;
    for (const block& b : blocks_)
        if (b.w > 0.0)
            r = std::max(r, b.ci->last_solve_trunc_de());
    return r;
}
double multispin_casci_wrap::energy_resolution() const {
    double r = 0.0;
    for (const block& b : blocks_)
        if (b.w > 0.0)
            r = std::max(r, b.ci->energy_resolution());
    return r;
}
bool multispin_casci_wrap::last_solve_cold() const {
    return std::any_of(blocks_.begin(), blocks_.end(),
                       [](const block& b) { return b.w > 0.0 && b.ci->last_solve_cold(); });
}
double multispin_casci_wrap::last_entry_dw() const {
    double r = 0.0;
    for (const block& b : blocks_)
        r = max_or_nan(r, b.ci->last_entry_dw());
    return r;
}
double multispin_casci_wrap::last_tail_dw() const {
    double r = 0.0;
    for (const block& b : blocks_)
        r = max_or_nan(r, b.ci->last_tail_dw());
    return r;
}
int multispin_casci_wrap::last_tail_sweeps() const {
    int n = 0;
    for (const block& b : blocks_)
        n = std::max(n, b.ci->last_tail_sweeps());
    return n;
}
bool multispin_casci_wrap::last_solve_converged() const { return all_blocks(&casci_solver::last_solve_converged); }
int multispin_casci_wrap::last_max_bond_dim() const {
    int m = 0;
    for (const block& b : blocks_)
        m = std::max(m, b.ci->last_max_bond_dim());
    return m;
}

// ----------------------- IO / diagnostics ------------------------------------------------
void multispin_casci_wrap::gen_ext_ind() {
    for (block& b : blocks_)
        b.ci->gen_ext_ind();
}
void multispin_casci_wrap::print_states(int a, int, int print) {
    for (block& b : blocks_) {
        if (print && b.first > 0)
            fprintf(out_stream, "\n");
        b.ci->print_states(a, b.n_s, print);
    }
}
void multispin_casci_wrap::write_civec(int, char*) { /* MPS write-out deferred */ }

// ----------------------- DMRG factory ------------------------------------------------------
std::unique_ptr<casci_solver> make_dmrg_solver(int n_act, int na, int nb, int mult, int n_s,
                                               int print_number, const dmrg_par& cfg,
                                               const std::vector<spin_block>& blocks) {
    if (blocks.empty())
        return std::make_unique<block2_casci_wrap>(n_act, na, nb, mult, n_s, print_number, cfg);

    std::vector<std::unique_ptr<casci_solver>> solvers;
    int first = 0;
    for (const spin_block& b : blocks) {
        solvers.push_back(std::make_unique<block2_casci_wrap>(n_act, na, nb, b.mult, b.n_s, print_number,
                                                              cfg, first, "_mult" + std::to_string(b.mult)));
        first += b.n_s;
    }
    return std::make_unique<multispin_casci_wrap>(std::move(solvers));
}
