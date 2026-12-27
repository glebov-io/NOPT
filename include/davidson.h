#ifndef dav_h
#define dav_h
# include "inp_par_read.h"
# include "aldet.h"
# include "aldet_rel.h"
# include "CIS.h"
# include "blas_link.h"
# include "common_vars.h"
# include "etc.h"
# include "matr.h"
#include <memory>


// written based on  SIAM J. ScI. COMPUT. Vol. 15, No. 1, pp. 62-76, January 1994
// see p. 65

class davidson_wf{
    
    public:
        virtual ~davidson_wf();
        
        virtual void init_internal() = 0;
        
        virtual int alloc_lb(int n_bf, int sparsed_Hc) = 0;
        
        virtual int H_mult_lb(int n) = 0;
        
        virtual int n_s() = 0;
        
        virtual int calc_H_S_bf(double * H_bf, double * S_bf, int n) = 0;
        
        virtual int read_states() = 0;
        
        virtual double * Hv() = 0;
        
        virtual double * Hv_i() = 0;
        
        virtual double * coef() = 0;
        
        virtual double * coef_i() = 0;
        
        virtual double * H_diag_appr() = 0;
        
        virtual int H_mult(int n, int ld) = 0;
        
        virtual long long n_ci() = 0;
        
        virtual int transpose_A_to_B_(double * Out, double * Out_i, double * In, double * In_i, int n1, int n2, int ld1, int ld2) = 0;
        
        virtual void dgemm(const CBLAS_ORDER Layout, const CBLAS_TRANSPOSE TransA, const double conj_A,
                           const CBLAS_TRANSPOSE TransB, const double conj_B,const lapack_int M, const lapack_int N,
                           const lapack_int K, const double alpha, const double *A, const double *A_i,
                           const lapack_int lda, const double *B, const double *B_i, const lapack_int ldb,
                           const double beta, double *C, double *C_i, const lapack_int ldc) = 0;
                           
        virtual int CI_sd_mult_   (double * O, double * O_i, int ld, int use_H_lb, int n_s, double * C, double * C_i, int n_d, int ld_d) = 0;
        
        virtual int CI_sd_mult_tr_(double * O, double * O_i, int ld, int use_H_lb, int n_s, double * C, double * C_i, int n_d, int ld_d) = 0;
        
        virtual int HC_SCE_p_(double * H  , double * S  , double * C  , double * B  , 
                              double * H_i, double * S_i, double * C_i, double * B_i,
                              double * ev, int n, double eps) = 0;
    
        virtual int number_size() = 0;
        
        virtual int copy(double * x, int n_s) = 0;
        
        virtual int copy_with_renorm_and_filter(double * r, int n_s, int d,
                                    double * H, double r_conv,
                                    double * E, double *E_old, double e_conv,
                                    double * norm) = 0;
        
        virtual int transpose_ci_() = 0;
        
        virtual int spin_project_(int d,int n) = 0;
        
        virtual int print_d_max(int n) = 0;
        
        virtual int export_roots(double * x, int n_s, int print, double * E) = 0;
};

class aldet_davidson_wf final : public davidson_wf {
    
    aldet_data* C;        // CAS-CI data, aldet; non-owning: lives in molecule
    int t_H_lb;           // flag for sparsed H_lb construction;
    sparsed_CI_vec *   lb = nullptr;// least basis
    sparsed_CI_vec * H_lb = nullptr;// lb multiplied by Hamiltonian
    aldet_data V;  // inner aldet workspace
    // int n_CI;
    // aldet_data * V_m;  // inner aldet workspace multiple task
    double * H_lb_d   = nullptr;
    int max_n_vec;
    int first;            // the block of states solved for: columns first..first+count-1 of C
    int count;
    
    
    public:
        aldet_davidson_wf(aldet_data * ext_C, int ext_max_n_vec);
        aldet_davidson_wf(aldet_data * ext_C, int ext_max_n_vec, int mult, int ext_first, int ext_count);
    
        void init_internal() override;
        
        int alloc_lb(int n_bf, int sparsed_Hc) override;
        
        int H_mult_lb(int n);
        
        int n_s() override;
        
        double * Hv()          override;
        double * Hv_i()        override;
        double * coef()        override;
        double * coef_i()      override;
        double * H_diag_appr() override;
        
        
        int H_mult(int n, int ld) override;
        
        long long n_ci() override;
            
        int calc_H_S_bf(double * H_bf, double * S_bf, int n) override;
        
        int read_states() override;
        
        int transpose_A_to_B_(double * Out, double * Out_i, double * In, double * In_i, int n1, int n2, int ld1, int ld2) override;
        
        void dgemm(const CBLAS_ORDER Layout, const CBLAS_TRANSPOSE TransA, const double conj_A,
                   const CBLAS_TRANSPOSE TransB, const double conj_B, const lapack_int M, const lapack_int N,
                   const lapack_int K, const double alpha, const double *A, const double *A_i,
                   const lapack_int lda, const double *B, const double *B_i, const lapack_int ldb,
                   const double beta, double *C, double *C_i, const lapack_int ldc) override;
        
        int CI_sd_mult_   (double * O, double * O_i, int ld, int use_H_lb, int n_s, double * C, double * C_i, int n_d, int ld_d) override;
        
        int CI_sd_mult_tr_(double * O, double * O_i, int ld, int use_H_lb, int n_s, double * C, double * C_i, int n_d, int ld_d) override;
        
        int HC_SCE_p_(double * H  , double * S  , double * C  , double * B  , 
                      double * H_i, double * S_i, double * C_i, double * B_i,
                      double * ev, int n, double eps) override;
        
        int number_size() override;
        
        int copy(double * x, int n_s) override;
        
        int copy_with_renorm_and_filter(double * r, int n_s, int d,
                                        double * H, double r_conv,
                                        double * E, double *E_old, double e_conv,
                                        double * norm) override;
        
        int transpose_ci_()override;
        
        int spin_project_(int d,int n) override;
        
        int print_d_max(int n) override;
        
        int export_roots(double * x, int n_s, int print, double * E) override;
        
        ~aldet_davidson_wf() override;

};

class aldet_rel_davidson_wf final : public davidson_wf {
    
    aldet_rel_data* C;        // CAS-CI data, aldet; non-owning: lives in molecule
    int t_H_lb;           // flag for sparsed H_lb construction;
    sparsed_CI_vec *   lb = nullptr;// least basis
    sparsed_CI_vec * H_lb = nullptr;// lb multiplied by Hamiltonian
    aldet_rel_data V;  // inner aldet workspace
    // int n_CI;
    // aldet_rel_data * V_m;  // inner aldet workspace multiple task
    double * H_lb_d   = nullptr;    
    double * H_lb_d_i = nullptr;    
    int max_n_vec;
    
    
    public:
        aldet_rel_davidson_wf(aldet_rel_data * ext_C, int ext_max_n_vec);
    
        void init_internal() override;
        
        int alloc_lb(int n_bf, int sparsed_Hc) override;
        
        int H_mult_lb(int n);
        
        int n_s() override;
        
        double * Hv()          override;
        double * Hv_i()        override;
        double * coef()        override;
        double * coef_i()      override;
        double * H_diag_appr() override;
        
        
        int H_mult(int n, int ld) override;
        
        long long n_ci() override;
            
        int calc_H_S_bf(double * H_bf, double * S_bf, int n) override;
        
        int read_states() override;
        
        int transpose_A_to_B_(double * Out, double * Out_i, double * In, double * In_i, int n1, int n2, int ld1, int ld2) override;
        
        void dgemm(const CBLAS_ORDER Layout, const CBLAS_TRANSPOSE TransA, const double conj_A,
                   const CBLAS_TRANSPOSE TransB, const double conj_B,const lapack_int M, const lapack_int N,
                   const lapack_int K, const double alpha, const double *A, const double *A_i,
                   const lapack_int lda, const double *B, const double *B_i, const lapack_int ldb,
                   const double beta, double *C, double *C_i, const lapack_int ldc) override;
        
        int CI_sd_mult_   (double * O, double * O_i, int ld, int use_H_lb, int n_s, double * C, double * C_i, int n_d, int ld_d) override;
        
        int CI_sd_mult_tr_(double * O, double * O_i, int ld, int use_H_lb, int n_s, double * C, double * C_i, int n_d, int ld_d) override;
        
        int HC_SCE_p_(double * H  , double * S  , double * C  , double * B  , 
                      double * H_i, double * S_i, double * C_i, double * B_i,
                      double * ev, int n, double eps) override;
        
        int number_size() override;
        
        int copy(double * x, int n_s) override;
        
        int copy_with_renorm_and_filter(double * r, int n_s, int d,
                                        double * H, double r_conv,
                                        double * E, double *E_old, double e_conv,
                                        double * norm) override;
        
        int transpose_ci_()override;
        
        int spin_project_(int d,int n) override;
        
        int print_d_max(int n) override;
        
        int export_roots(double * x, int n_s, int print, double * E) override;
        
        ~aldet_rel_davidson_wf() override;

};

class davidson_solver;

class davidson_solver 
{
    public:
        std::unique_ptr<davidson_wf> wf;
        CIS_engine * cis;
        int max_n_vec; // maximal number of vectors (m)
        int n_bf;      // number of basis functions
        int max_it;    // maximum number of iterations
        int max_dim  ; // maximal dimension of H and S
        double r_conv; // residue convergence criteria
        double e_conv; // energy convergence criteria
        double se_min; // orthogonality criterion for S eigenvalue
        double edshift;// energy denominator shift for r[a,i]/(E[a]-H[i,i])
        
        // X_i are shifted from X, X is allocated
        double * x;    // H eigenvector
        double * x_i;  
        double * r;    // residue (r)
        double * r_i;  
        double * Hx;   // H*x
        double * Hx_i; 
        
        double * H;
        double * H_i;  
        double * E;
        double * E_old;
        
        
        
        int sparsed_Hc;
        // int spin_proj; // project the vectors onto S = (mult-1)/2 (dav_par::spin_proj)
        
        
        davidson_solver();
        int copy_dav_par(dav_par dav);
        int set_par    (aldet_data     * ext_C, dav_par dav);
        int set_par    (aldet_data     * ext_C, dav_par dav, int mult, int first, int count);
        int set_par_rel(aldet_rel_data * ext_C, dav_par dav);
        int alloc_work_space();
        int set_par_m(aldet_data * ext_C, dav_par dav,int ext_n_CI);
        int set_par_cis(CIS_engine * ext_cis, dav_par dav);
        int unity_guess(sparsed_CI_vec * s);
        // int read_guess();
        int run  (int print, int read_states);
        int run_cis(int print, int read_states);
        int run_m(int print, int read_states);
        ~davidson_solver();
    
        
        
    private:
};

#endif
 
