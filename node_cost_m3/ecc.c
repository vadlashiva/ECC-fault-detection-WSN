#include <math.h>
#include "ecc.h"
float ecc_pi(const ecc_model_t *m, float v)
{
    float u = (v - m->v0) * m->inv_dv;
    if (!(u > 0.0f)) return m->pi[0];
    if (u >= (float)(ECC_NB - 1)) return m->pi[ECC_NB - 1];
    int i = (int)u;
    return m->pi[i] + (u - (float)i) * (m->pi[i + 1] - m->pi[i]);
}
float ecc_trust(const ecc_model_t *m, float v)
{
    float t = (1.0f - ecc_pi(m, v)) / (1.0f - m->pi0);
    return t > 1.0f ? 1.0f : (t < 0.0f ? 0.0f : t);
}
float ecc_forecast(const ecc_node_t *n)
{
    float s = n->w[ECC_L];
    for (int l = 0; l < ECC_L; l++) s += n->w[l] * n->buf[l];
    return s;
}
float ecc_wmedian(float *v, float *w, int n) /* insertion sort: n <= 7 */
{
    float tot = 0.0f, c = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = v[i], b = w[i]; int j = i - 1;
        tot += b;
        for (; j >= 0 && v[j] > a; j--) { v[j + 1] = v[j]; w[j + 1] = w[j]; }
        v[j + 1] = a; w[j + 1] = b;
    }
    if (tot <= 1e-9f) return NAN;
    tot *= 0.5f;
    for (int i = 0; i < n; i++) { c += w[i]; if (c >= tot) return v[i]; }
    return v[n - 1];
}
static float gauss(float e, float mu, float s) { float z = (e - mu) / s; return expf(-0.5f * z * z) / s; }
float ecc_posterior(const ecc_model_t *m, float e, float p)
{
    float f1 = m->w * gauss(e, m->mb, m->sb) + (1.0f - m->w) * gauss(e, 0.0f, m->sg);
    float a = p * f1, b = (1.0f - p) * gauss(e, 0.0f, m->s0);
    return a / (a + b);
}
static inline int inrange(float x) { return x >= ECC_LO && x <= ECC_HI; } /* false for NaN */

void ecc_step(const ecc_model_t *m, ecc_node_t *n, float x, float v, const float *xn, const float *vn, ecc_out_t *o)
{
    float c[ECC_K + 1], w[ECC_K + 1];
    int k = 0;
    for (int j = 0; j < ECC_K; j++)
        if (inrange(xn[j]) && !isnan(vn[j])) { c[k] = xn[j] + n->b[j]; w[k++] = ecc_trust(m, vn[j]); }
    float fc = ecc_forecast(n);
    c[k] = fc; w[k++] = n->wf;
    float med = ecc_wmedian(c, w, k);
    float p = ecc_pi(m, v);
    o->energy = (p - m->pi0) > 0.5f * p;
    o->res = 50.0f; o->flag = 1;
    if (inrange(x)) {
        float e = (x - med) / n->sig;
        o->res = e;
        o->flag = fabsf(e) > ECC_KAPPA;
        if (!o->flag && o->energy && ecc_posterior(m, e, p) > 0.5f) o->flag = 2;
    }
    for (int l = ECC_L - 1; l > 0; l--) n->buf[l] = n->buf[l - 1];
    if (o->flag) { n->buf[0] = fc; n->wf *= ECC_GAMMA; }
    else { n->buf[0] = x; n->wf = ECC_ALPHA; }
}
void medcons_step(const ecc_node_t *n, float x, const float *xn, ecc_out_t *o) /* baseline */
{
    float c[ECC_K]; int k = 0;
    for (int j = 0; j < ECC_K; j++) if (inrange(xn[j])) {
        float a = xn[j] + n->b[j]; int i = k++ - 1;
        for (; i >= 0 && c[i] > a; i--) c[i + 1] = c[i];
        c[i + 1] = a;
    }
    float med = k ? ((k & 1) ? c[k / 2] : 0.5f * (c[k / 2 - 1] + c[k / 2])) : NAN;
    o->res = 50.0f; o->flag = 1;
    if (inrange(x)) { o->res = (x - med) / n->sig; o->flag = fabsf(o->res) > ECC_KAPPA; }
}
