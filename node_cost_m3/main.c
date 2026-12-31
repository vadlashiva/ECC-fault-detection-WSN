/* ECC on an IoT-LAB M3 (STM32F103, Cortex-M3, 72 MHz, no FPU). Prints lines starting with "ECC,". */
#include <stdio.h>
#include "thread.h"
#include "irq.h"
#include "ztimer.h"
#include "cpu.h"
#include "ecc.h"
#include "vectors.h"
#include "check.h"
#define N (NSEG * NSTEP)
#define coreclk_hz 72000000UL
#define PHASE_MS 10000U
#define CYCLES 6
static char stack[2048], stk2[1024];
static volatile float sink;
static uint32_t ovh, cyc[N];
#define TIME(var, code) do { unsigned _s = irq_disable(); uint32_t _a = DWT->CYCCNT; code; var = DWT->CYCCNT - _a - ovh; irq_restore(_s); } while (0)

static void report(const char *name)
{
    uint64_t sum = 0;
    for (int i = 1; i < N; i++) { uint32_t a = cyc[i]; int j = i - 1; for (; j >= 0 && cyc[j] > a; j--) cyc[j + 1] = cyc[j]; cyc[j + 1] = a; }
    for (int i = 0; i < N; i++) sum += cyc[i];
    printf("ECC,cycles,%s,mean=%lu,min=%lu,median=%lu,p95=%lu,max=%lu\n", name, (unsigned long)(sum / N), (unsigned long)cyc[0],
           (unsigned long)cyc[N / 2], (unsigned long)cyc[N * 95 / 100], (unsigned long)cyc[N - 1]);
}
#define FORALL(code) do { for (int s = 0; s < NSEG; s++) { load(&n, s); for (int t = 0; t < NSTEP; t++) { int i = s * NSTEP + t; code; } } } while (0)
static void timing(void)
{
    ecc_node_t n; ecc_out_t o; float c[7], w[7], r = 0;
    ovh = 0; TIME(ovh, ); 
    FORALL(TIME(cyc[i], ecc_step(&MODEL, &n, T_X[i], T_V[i], T_XN + i * 6, T_VN + i * 6, &o))); report("ecc_total");
    FORALL(TIME(cyc[i], medcons_step(&n, T_X[i], T_XN + i * 6, &o))); report("median_consensus");
    FORALL(TIME(cyc[i], r = ecc_forecast(&n)); sink = r); report("part_forecast");
    FORALL(TIME(cyc[i], for (int j = 0; j < 6; j++) w[j] = ecc_trust(&MODEL, T_VN[i * 6 + j])); sink = w[0]); report("part_trust_6_neighbours");
    FORALL(for (int j = 0; j < 6; j++) { c[j] = T_XN[i * 6 + j] + n.b[j]; w[j] = ecc_trust(&MODEL, T_VN[i * 6 + j]); }
           c[6] = ecc_forecast(&n); w[6] = .6f; TIME(cyc[i], r = ecc_wmedian(c, w, 7)); sink = r); report("part_weighted_median_7");
    FORALL(TIME(cyc[i], r = ecc_posterior(&MODEL, T_RES[i] > 4 ? 4 : T_RES[i], .3f)); sink = r); report("part_posterior");
}
static uint32_t run_ecc(void)  { ecc_node_t n; ecc_out_t o; FORALL(ecc_step(&MODEL, &n, T_X[i], T_V[i], T_XN + i * 6, T_VN + i * 6, &o); sink = o.res); return N; }
static uint32_t run_med(void)  { ecc_node_t n; ecc_out_t o; FORALL(medcons_step(&n, T_X[i], T_XN + i * 6, &o); sink = o.res); return N; }
static uint32_t run_none(void) { ecc_node_t n; FORALL(sink = T_X[i]); return N; }
static void phase(const char *name, uint32_t (*fn)(void))
{
    uint32_t cnt = 0, t0 = ztimer_now(ZTIMER_USEC), us;
    printf("ECC,start,%s\n", name);
    t0 = ztimer_now(ZTIMER_USEC);
    if (fn) { do { cnt += fn(); us = ztimer_now(ZTIMER_USEC) - t0; } while (us < PHASE_MS * 1000U); }
    else { ztimer_sleep(ZTIMER_USEC, PHASE_MS * 1000U); us = ztimer_now(ZTIMER_USEC) - t0; }
    printf("ECC,stop,%s,readings=%lu,us=%lu\n", name, (unsigned long)cnt, (unsigned long)us);
}
/* stack use of one ECC reading: run it in its own painted thread and compare with an empty thread */
static void *stk_ecc(void *a) { (void)a; static ecc_node_t n; static ecc_out_t o; load(&n, 2);
    for (int t = 0; t < NSTEP; t++) { int i = 2 * NSTEP + t; ecc_step(&MODEL, &n, T_X[i], T_V[i], T_XN + i * 6, T_VN + i * 6, &o); } return NULL; }
static void *stk_empty(void *a) { (void)a; static ecc_node_t n; load(&n, 2); return NULL; }
static int stk(void *(*f)(void *))
{
    memset(stk2, 0xA5, sizeof(stk2));
    thread_create(stk2, sizeof(stk2), THREAD_PRIORITY_MAIN - 3, 0, f, NULL, "s");
    int k = 0;                                   /* skip the guard word at the bottom */
    for (k = 8; k < (int)sizeof(stk2) && (uint8_t)stk2[k] == 0xA5; k++) {}
    return (int)sizeof(stk2) - k;
}
static void *bench(void *a)
{
    (void)a; int bad; float me;
    uint32_t t0 = ztimer_now(ZTIMER_USEC), c0 = DWT->CYCCNT;
    while (ztimer_now(ZTIMER_USEC) - t0 < 1000000U) {}
    printf("ECC,clock,nominal_hz=%lu,measured_hz=%lu\n", (unsigned long)coreclk_hz, (unsigned long)(DWT->CYCCNT - c0));
    check(&bad, &me);
    printf("ECC,check,readings=%d,decision_mismatches=%d,max_residual_diff_e6=%ld\n", N, bad, (long)(me * 1e6f));
    printf("ECC,ram,node_state=%u,model_table=%u\n", (unsigned)sizeof(ecc_node_t), (unsigned)sizeof(ecc_model_t));
    printf("ECC,stack,ecc=%d,empty_thread=%d\n", stk(stk_ecc), stk(stk_empty));
    timing();
    for (int c = 0; c < CYCLES; c++) { phase("idle", NULL); phase("ecc", run_ecc); phase("median", run_med); phase("loop", run_none); }
    puts("ECC,done");
    return NULL;
}
int main(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk; DWT->CYCCNT = 0; DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    ztimer_sleep(ZTIMER_USEC, 3000000);
    puts("ECC,ready: send any key");
    getchar();
    thread_create(stack, sizeof(stack), THREAD_PRIORITY_MAIN - 1, 0, bench, NULL, "bench");
    return 0;
}
