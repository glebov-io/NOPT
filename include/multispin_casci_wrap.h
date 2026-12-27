#pragma once
//
// multispin_casci_wrap — casci_solver over several solvers, one per block of states of one spin.
// The states of the run are numbered block after block. Transition densities between two spins are
// zero. Everything goes through the casci_solver interface.

#include <memory>
#include <vector>

#include "casci_solver.h"
#include "inp_par_read.h"   // dmrg_par, spin_block

class multispin_casci_wrap final : public casci_solver {
    struct block {
        std::unique_ptr<casci_solver> ci;
        int    first;       // number of its state 0 in the state list of the run
        int    n_s;
        double w;           // sum of its state weights
    };
    std::vector<block> blocks_;
    int    n_s_   = 0;
    double w_sum_ = 0.0;                    // sum of all state weights
    mutable std::vector<double> E_states_;  // refilled by E_states_ptr

    const block& block_of(int i) const;     // the block that holds state i
    bool all_blocks(bool (casci_solver::*query)() const) const;   // true if it is true in every block
    void add_dm_blocks(void (casci_solver::*calc)(double*, int, int), double* g, int a, int b);
    void put_state_block(const block& b, const double* s, double* S) const;

public:
    // One solver per spin, in the order of the states; each knows its own number of states.
    explicit multispin_casci_wrap(std::vector<std::unique_ptr<casci_solver>> solvers);

    // --- configuration / lifecycle ---
    void init_state_storage(int n_s, int i_set) override;
    bool has_coef(int i_set) const override;
    void snapshot_states(int i_set) override;
    void set_act_rep_num(int* rep_num) override;
    void import_integrals(double* aaaa, double* f_act, double e_core) override;
    void import_lambda(double* lambda_act, double lambda_core) override;
    void PT2_import_data(double* ext_T3, double* ext_T3_AB, double* ext_T2, double* ext_T2_AB,
                         double* ext_T1, double ext_T0) override;
    // The matrices of the densities averaged over all states with the weights avecoe.
    int calc_IPEA_single(double* U_IP, double* H_IP, double* U_EA, double* H_EA, int a,
                         std::vector<double> avecoe) override;
    void set_localization(const double* U) override;
    void set_active_rotation(const double* R) override;
    void set_report_rotation(const double* U) override;
    bool report_rotation(std::vector<double>& U) const override;
    void set_state_weights(const double* w, int n_s) override;

    // --- dressed and named operators: every solver holds its own handles, states and checkpoints ---
    bool supports_dressed_import() const override;
    void import_dressed_operator(const double* h1_total, const double* h2_total,
                                 const double* h3_total, double const_total) override;
    bool supports_operator_handles() const override;
    void import_named_operator(int kind, const double* h1, const double* h2, const double* h3,
                               double c) override;
    void select_operator(int kind) override;
    int  solve_branch(int kind, int m, int n_sweeps, double dav_tol, bool one_site_tail) override;
    void save_checkpoint(const char* name) override;
    void load_checkpoint(const char* name) override;
    void save_state_set(const char* name) override;
    void release_named_states() override;
    // The state matrices are n_s x n_s; the elements between two spins are 0.
    void calc_S(double* S_track, int a, int b) override;
    void overlap_sets(const char* a, const char* b, double* S) override;
    void expect_set(const char* name, int kind, double* E) override;

    // --- solve ---
    int solve(int primary, int read, bool use_prev_guess) override;

    // --- reduced density matrices ---
    void calc_DM_diag(double* gamma, int a) override;
    void G_calc(double* GAMMA) override;    // one state-averaged block; the solvers must write one too
    void calc_DMA(double* g, int a, int b) override;
    void calc_DMB(double* g, int a, int b) override;
    bool supports_g2_diag() const override;
    void G2_calc_diag(double* G) override;
    bool supports_g3_diag() const override;
    void G3_calc_diag(double* G3, int state) override;

    // --- queries ---
    int    n_act()            const override;
    int    n_states()         const override;
    int    mult()             const override;   // 0: several spins
    double E_core()           const override;
    double E_state(int i)     const override;
    double S2_state(int i)    const override;
    double L2_state(int i)    const override;
    double P_state(int i)     const override;
    double* E_states_ptr()    const override;
    // Records of the last solve: the worst block. A block of weight 0 counts neither in
    // last_solve_trunc_de nor in last_solve_cold.
    double last_solve_resid() const override;
    bool   last_solve_hit_max() const override;
    double last_order_drift() const override;
    double last_solve_dw()    const override;
    double last_solve_trunc_de() const override;
    double energy_resolution() const override;
    bool   last_solve_cold()  const override;
    double last_entry_dw()    const override;
    double last_tail_dw()     const override;
    int    last_tail_sweeps() const override;
    bool   last_solve_converged() const override;
    int    last_max_bond_dim() const override;

    // --- IO / diagnostics ---
    void gen_ext_ind() override;
    void print_states(int a, int n_s, int print) override;
    void write_civec(int i_s, char* name) override;
};

// The DMRG solver of a run: one block2_casci_wrap over mult and n_s, or, with a list of blocks, one
// per spin behind a multispin_casci_wrap (mult and n_s are then not read).
std::unique_ptr<casci_solver> make_dmrg_solver(int n_act, int na, int nb, int mult, int n_s,
                                               int print_number, const dmrg_par& cfg,
                                               const std::vector<spin_block>& blocks);
