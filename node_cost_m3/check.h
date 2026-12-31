#include <string.h>
static void load(ecc_node_t *n, int s)
{
    memcpy(n->w, T_W + s * 7, 28); memcpy(n->b, T_B + s * 6, 24); memcpy(n->buf, T_BUF + s * 6, 24);
    n->sig = T_SIG[s]; n->wf = ECC_ALPHA;
}
static void check(int *bad, float *maxerr)
{
    ecc_node_t n; ecc_out_t o; *bad = 0; *maxerr = 0;
    for (int s = 0; s < NSEG; s++) { load(&n, s);
        for (int t = 0; t < NSTEP; t++) { int i = s * NSTEP + t;
            ecc_step(&MODEL, &n, T_X[i], T_V[i], T_XN + i * 6, T_VN + i * 6, &o);
            *bad += !o.flag != !T_FLAG[i];
            float d = fabsf(o.res - T_RES[i]); if (!(d <= *maxerr)) *maxerr = d; } }
}
