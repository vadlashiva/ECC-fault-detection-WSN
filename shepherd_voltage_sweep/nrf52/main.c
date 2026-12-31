/* Voltage-sweep logger, nRF52840 side (Shepherd nRF_FRAM target v1.3).
 *
 * Twice a second it reads the on-chip temperature sensor and its own supply voltage and prints
 * one line on the target UART (P0.08, 115200 8N1). It also forwards the lines that the MSP430
 * sends on the chip-to-chip pin (MSP P2.0 -> nRF P0.17, 9600 8N1).
 *
 * Lines (checksum = XOR of all characters between '$' and '*'):
 *   $B,node,resetreas_hex*CS                      once after every start
 *   $N,node,uptime_ms,seq,temp_q,vdd_raw*CS       temp_q in 0.25 degC, VDD = vdd_raw * 3.6 / 4096 V
 *
 * The radio stays off and the CPU sleeps between events, so self-heating stays small.
 * No interrupt handlers: pending interrupts only wake the CPU (SEVONPEND).
 */
#include "nrf52840.h"
#include "nrf52840_bitfields.h"
#include <stdint.h>

#define PIN_TX        8u  /* P0.08 -> testbed UART */
#define PIN_MSP_RX    17u /* P0.17 <- MSP430 P2.0 */
#define PERIOD_US     500000u
#define GUARD         200000u /* loop limit for all hardware waits */

extern const uint16_t SHEPHERD_NODE_ID; /* patched by the testbed */

static char             line[96];
static char             fwd[2][96];
static uint8_t          fwd_len, fwd_sel, fwd_ready; /* fwd_ready: length of finished line */
static volatile uint8_t rx_byte;
static volatile int16_t adc_val;

static void poll_msp(void)
{
    if (!NRF_UARTE1->EVENTS_ENDRX) return;
    NRF_UARTE1->EVENTS_ENDRX = 0;
    const char c = (char) rx_byte;
    if (c == '$') fwd_len = 0; /* resynchronise on every line start */
    if (fwd_len < sizeof(fwd[0])) fwd[fwd_sel][fwd_len++] = c;
    if (c == '\n')
    {
        fwd_ready = fwd_len; /* an older unsent line would be dropped, visible as a seq gap */
        fwd_sel ^= 1u;
        fwd_len = 0;
    }
}

static void uart_send(const char *buf, uint32_t len)
{
    NRF_UARTE0->TXD.PTR        = (uint32_t) buf;
    NRF_UARTE0->TXD.MAXCNT     = len;
    NRF_UARTE0->EVENTS_ENDTX   = 0;
    NRF_UARTE0->TASKS_STARTTX  = 1;
    uint32_t guard = GUARD;
    while (!NRF_UARTE0->EVENTS_ENDTX && --guard) poll_msp();
}

static char *put_dec(char *p, int32_t v)
{
    char     tmp[11];
    uint32_t n = 0, u = (v < 0) ? (uint32_t) -v : (uint32_t) v;
    if (v < 0) *p++ = '-';
    do { tmp[n++] = (char) ('0' + u % 10u); u /= 10u; } while (u);
    while (n) *p++ = tmp[--n];
    return p;
}

static char *put_hex(char *p, uint32_t v)
{
    for (int32_t s = 28; s >= 0; s -= 4) *p++ = "0123456789ABCDEF"[(v >> s) & 15u];
    return p;
}

static void finish_and_send(char *p)
{
    uint8_t cs = 0;
    for (const char *q = line + 1; q < p; q++) cs ^= (uint8_t) *q;
    *p++ = '*';
    *p++ = "0123456789ABCDEF"[cs >> 4];
    *p++ = "0123456789ABCDEF"[cs & 15u];
    *p++ = '\n';
    uart_send(line, (uint32_t) (p - line));
}

static int32_t read_temp(void) /* 0.25 degC units, -999 = no result */
{
    uint32_t guard           = GUARD;
    NRF_TEMP->EVENTS_DATARDY = 0;
    NRF_TEMP->TASKS_START    = 1;
    while (!NRF_TEMP->EVENTS_DATARDY && --guard) {}
    const int32_t t       = guard ? (int32_t) NRF_TEMP->TEMP : -999;
    NRF_TEMP->TASKS_STOP  = 1;
    return t;
}

static int32_t read_vdd(void) /* raw 12 bit, -1 = no result */
{
    uint32_t guard              = GUARD;
    NRF_SAADC->RESULT.PTR       = (uint32_t) &adc_val;
    NRF_SAADC->RESULT.MAXCNT    = 1;
    NRF_SAADC->EVENTS_STARTED   = 0;
    NRF_SAADC->EVENTS_END       = 0;
    NRF_SAADC->EVENTS_STOPPED   = 0;
    NRF_SAADC->TASKS_START      = 1;
    while (!NRF_SAADC->EVENTS_STARTED && --guard) {}
    NRF_SAADC->TASKS_SAMPLE     = 1;
    while (guard && !NRF_SAADC->EVENTS_END && --guard) {}
    const int32_t v             = guard ? adc_val : -1;
    NRF_SAADC->TASKS_STOP       = 1;
    guard                       = GUARD;
    while (!NRF_SAADC->EVENTS_STOPPED && --guard) {}
    return v;
}

static void hw_init(void)
{
    uint32_t guard = GUARD;
    NRF_CLOCK->EVENTS_HFCLKSTARTED = 0;
    NRF_CLOCK->TASKS_HFCLKSTART    = 1; /* crystal: exact UART and sample timing */
    while (!NRF_CLOCK->EVENTS_HFCLKSTARTED && --guard) {}

    /* factory trim of the temperature sensor (nRF52840 anomaly 66) */
    NRF_TEMP->A0 = NRF_FICR->TEMP.A0; NRF_TEMP->A1 = NRF_FICR->TEMP.A1;
    NRF_TEMP->A2 = NRF_FICR->TEMP.A2; NRF_TEMP->A3 = NRF_FICR->TEMP.A3;
    NRF_TEMP->A4 = NRF_FICR->TEMP.A4; NRF_TEMP->A5 = NRF_FICR->TEMP.A5;
    NRF_TEMP->B0 = NRF_FICR->TEMP.B0; NRF_TEMP->B1 = NRF_FICR->TEMP.B1;
    NRF_TEMP->B2 = NRF_FICR->TEMP.B2; NRF_TEMP->B3 = NRF_FICR->TEMP.B3;
    NRF_TEMP->B4 = NRF_FICR->TEMP.B4; NRF_TEMP->B5 = NRF_FICR->TEMP.B5;
    NRF_TEMP->T0 = NRF_FICR->TEMP.T0; NRF_TEMP->T1 = NRF_FICR->TEMP.T1;
    NRF_TEMP->T2 = NRF_FICR->TEMP.T2; NRF_TEMP->T3 = NRF_FICR->TEMP.T3;
    NRF_TEMP->T4 = NRF_FICR->TEMP.T4;

    /* VDD against the internal 0.6 V reference, gain 1/6 -> 3.6 V full scale */
    NRF_SAADC->RESOLUTION  = SAADC_RESOLUTION_VAL_12bit;
    NRF_SAADC->CH[0].PSELP = SAADC_CH_PSELP_PSELP_VDD;
    NRF_SAADC->CH[0].CONFIG = (SAADC_CH_CONFIG_GAIN_Gain1_6 << SAADC_CH_CONFIG_GAIN_Pos) |
                              (SAADC_CH_CONFIG_REFSEL_Internal << SAADC_CH_CONFIG_REFSEL_Pos) |
                              (SAADC_CH_CONFIG_TACQ_10us << SAADC_CH_CONFIG_TACQ_Pos);
    NRF_SAADC->ENABLE      = SAADC_ENABLE_ENABLE_Enabled;

    /* UART to the testbed */
    NRF_P0->OUTSET             = 1u << PIN_TX;
    NRF_P0->DIRSET             = 1u << PIN_TX;
    NRF_UARTE0->PSEL.TXD       = PIN_TX;
    NRF_UARTE0->PSEL.RXD       = 0xFFFFFFFFu;
    NRF_UARTE0->BAUDRATE       = UARTE_BAUDRATE_BAUDRATE_Baud115200;
    NRF_UARTE0->ENABLE         = UARTE_ENABLE_ENABLE_Enabled;

    /* UART from the MSP430: one byte per DMA transfer, restarted by the shortcut */
    NRF_P0->PIN_CNF[PIN_MSP_RX] = (GPIO_PIN_CNF_PULL_Pullup << GPIO_PIN_CNF_PULL_Pos);
    NRF_UARTE1->PSEL.RXD       = PIN_MSP_RX;
    NRF_UARTE1->PSEL.TXD       = 0xFFFFFFFFu;
    NRF_UARTE1->BAUDRATE       = UARTE_BAUDRATE_BAUDRATE_Baud9600;
    NRF_UARTE1->RXD.PTR        = (uint32_t) &rx_byte;
    NRF_UARTE1->RXD.MAXCNT     = 1;
    NRF_UARTE1->SHORTS         = UARTE_SHORTS_ENDRX_STARTRX_Msk;
    NRF_UARTE1->INTENSET       = UARTE_INTENSET_ENDRX_Msk;
    NRF_UARTE1->ENABLE         = UARTE_ENABLE_ENABLE_Enabled;
    NRF_UARTE1->TASKS_STARTRX  = 1;

    /* 1 MHz timer: CC[1] = next sample, CC[0] = "now" */
    NRF_TIMER0->MODE           = TIMER_MODE_MODE_Timer;
    NRF_TIMER0->BITMODE        = TIMER_BITMODE_BITMODE_32Bit;
    NRF_TIMER0->PRESCALER      = 4;
    NRF_TIMER0->CC[1]          = PERIOD_US;
    NRF_TIMER0->INTENSET       = TIMER_INTENSET_COMPARE1_Msk;
    NRF_TIMER0->TASKS_CLEAR    = 1;
    NRF_TIMER0->TASKS_START    = 1;

    SCB->SCR |= SCB_SCR_SEVONPEND_Msk;
}

int main(void)
{
    uint32_t       seq = 0;
    char          *p;
    const uint32_t reason    = NRF_POWER->RESETREAS; /* 0 = power-on or brown-out */
    NRF_POWER->RESETREAS     = reason;
    const int32_t  node      = SHEPHERD_NODE_ID;

    hw_init();

    p    = line;
    *p++ = '$'; *p++ = 'B'; *p++ = ',';
    p    = put_dec(p, node);  *p++ = ',';
    p    = put_hex(p, reason);
    finish_and_send(p);

    while (1)
    {
        poll_msp();
        if (fwd_ready)
        {
            const uint8_t len = fwd_ready;
            fwd_ready         = 0;
            uart_send(fwd[fwd_sel ^ 1u], len);
        }
        if (NRF_TIMER0->EVENTS_COMPARE[1])
        {
            NRF_TIMER0->EVENTS_COMPARE[1] = 0;
            NRF_TIMER0->CC[1] += PERIOD_US;
            NRF_TIMER0->TASKS_CAPTURE[0] = 1;
            const uint32_t now  = NRF_TIMER0->CC[0]; /* wraps after 71 min, test is shorter */
            const int32_t  vdd  = read_vdd();
            const int32_t  temp = read_temp();

            p    = line;
            *p++ = '$'; *p++ = 'N'; *p++ = ',';
            p    = put_dec(p, node);                    *p++ = ',';
            p    = put_dec(p, (int32_t) (now / 1000u)); *p++ = ',';
            p    = put_dec(p, (int32_t) seq++);         *p++ = ',';
            p    = put_dec(p, temp);                    *p++ = ',';
            p    = put_dec(p, vdd);
            finish_and_send(p);
        }
        NVIC_ClearPendingIRQ(TIMER0_IRQn);
        NVIC_ClearPendingIRQ(UARTE1_IRQn);
        if (!NRF_UARTE1->EVENTS_ENDRX && !NRF_TIMER0->EVENTS_COMPARE[1] && !fwd_ready) __WFE();
    }
}
