/* Energy-Conditioned Consensus: per-reading, on-node part (single precision). */
#ifndef ECC_H
#define ECC_H
#include <stdint.h>
#define ECC_K 6
#define ECC_L 6
#define ECC_NB 120
#define ECC_LO (-30.0f)
#define ECC_HI (35.0f)
#define ECC_KAPPA 4.0f
#define ECC_ALPHA 0.6f
#define ECC_GAMMA 0.97f
typedef struct { float v0, inv_dv, pi0, s0, w, mb, sb, sg; float pi[ECC_NB]; } ecc_model_t; /* sent by the sink */
typedef struct { float w[ECC_L + 1], b[ECC_K], sig; float buf[ECC_L]; float wf; } ecc_node_t;
typedef struct { float res; uint8_t flag; uint8_t energy; } ecc_out_t;
float ecc_pi(const ecc_model_t *m, float v);
float ecc_trust(const ecc_model_t *m, float v);
float ecc_forecast(const ecc_node_t *n);
float ecc_wmedian(float *v, float *w, int n);
float ecc_posterior(const ecc_model_t *m, float e, float p);
void ecc_step(const ecc_model_t *m, ecc_node_t *n, float x, float v, const float *xn, const float *vn, ecc_out_t *o);
void medcons_step(const ecc_node_t *n, float x, const float *xn, ecc_out_t *o);
#endif
