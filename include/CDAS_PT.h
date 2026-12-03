#ifndef CDAS_PT_H
#define CDAS_PT_H

int copy_MO_to_CVEC(double * V,
                    int d1, int d2, int d3, int d_all,
                    double * O1, double * O2, double* O3);



int CDAS_PT2(molecule * A, cdas_par * cdas, char * job_name);

int U_CDAS_PT2(molecule * A, cdas_par * cdas, char * job_name);


#endif
