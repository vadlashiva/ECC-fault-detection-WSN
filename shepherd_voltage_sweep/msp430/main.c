/* Voltage-sweep logger, MSP430FR5994 side (Shepherd nRF_FRAM target v1.3).
 *
 * Twice a second the ADC reads the on-chip temperature sensor and AVCC/2 against each of the
 * three internal references. The datasheet minimum supply differs per reference:
 *     1.2 V needs 1.8 V,   2.0 V needs 2.2 V,   2.5 V needs 2.7 V.
 * So one chip shows a sensor inside and outside its specified supply range at the same time.
 * Only raw ADC codes are sent; all conversion happens on the PC.
 *
 * UART: P2.0 (UCA0TXD) -> nRF P0.17, 9600 8N1. All numbers are 4-digit hex.
 *   $C,boot,rstiv,gain,offset,c12_30,c12_85,c20_30,c20_85,c25_30,c25_85*CS   at start, every 16th
 *   $M,boot,seq,flags,t12,h12,t20,h20,t25,h25*CS
 * flags: bits 0-2 reference not reported ready (1.2/2.0/2.5 V), bits 4-6 ADC timeout.
 */
#include "regs.h"

extern const uint16_t SHEPHERD_NODE_ID;

/* survives power loss (FRAM), so every restart is counted */
__attribute__((section(".persistent"))) volatile uint16_t boot_count = 0;

#define TICK_US   8u
#define PERIOD    (500000u / TICK_US)
#define WAIT(t)   do { const uint16_t t0 = TA0R; while ((uint16_t) (TA0R - t0) < (t)); } while (0)
#define TIMEOUT   125u /* 1 ms */

static uint8_t cs;

static void    put(uint8_t c)
{
    uint16_t guard = 20000;
    while (!(UCA0IFG & 2u) && --guard) {}
    UCA0TXBUF = c;
    cs ^= c;
}

static void put_nibble(uint8_t n)
{
    n &= 15u;
    put(n < 10u ? (uint8_t) ('0' + n) : (uint8_t) ('A' - 10 + n));
}

static void put_hex(uint16_t v)
{
    const uint8_t hi = (uint8_t) (v >> 8), lo = (uint8_t) v;
    put(',');
    put_nibble(hi >> 4); put_nibble(hi);
    put_nibble(lo >> 4); put_nibble(lo);
}

static void line_start(uint8_t type)
{
    put('$');
    cs = 0;
    put(type);
}

static void line_end(void)
{
    const uint8_t c = cs;
    put('*');
    put_nibble(c >> 4); put_nibble(c);
    put('\n');
}

static void ports_init(void)
{
    /* same idea as the testbed's msp430_deep_sleep: shared pins are inputs with pull-down,
     * unconnected pins drive low. Exceptions: P2.0 is our UART, P2.5 is driven by the nRF. */
    static const uint8_t shared[9] = {
        /*PJ*/ 0x47, /*P1*/ 0x38, /*P2*/ 0x7B, /*P3*/ 0x48, /*P4*/ 0x40,
        /*P5*/ 0xBF, /*P6*/ 0xFF, /*P7*/ 0x29, /*P8*/ 0x00};
    static const uint8_t analog[9] = {0, 0x08, 0, 0x08, 0, 0, 0, 0x20, 0};
    for (uint8_t i = 0; i < 9; i++)
    {
        const uint16_t b = i ? PORT(i) : 0x0320u;
        PxOUT(b)         = 0;
        PxDIR(b)         = (uint8_t) ~shared[i];
        PxSEL0(b)        = analog[i];
        PxSEL1(b)        = analog[i];
        PxREN(b)         = shared[i];
    }
    PxREN(PORT(7)) &= (uint8_t) ~0x20u; /* VCAP sense: no resistor */
    PxREN(PORT(2)) &= (uint8_t) ~0x21u; /* P2.0 and P2.5: no resistor */
    PxSEL1(PORT(2)) |= 0x01u;           /* P2.0 = UCA0TXD */
    PM5CTL0 &= (uint16_t) ~1u;          /* release the pins */
}

static uint16_t adc_read(uint16_t channel, uint16_t *flags, uint16_t bit)
{
    ADC12CTL0 &= (uint16_t) ~2u;       /* ENC = 0 */
    ADC12MCTL0 = (1u << 8) | channel;  /* VR+ = internal reference, VR- = AVSS */
    ADC12IFGR0 = 0;
    ADC12CTL0 |= 3u;                   /* ENC | SC */
    const uint16_t t0 = TA0R;
    while (!(ADC12IFGR0 & 1u))
        if ((uint16_t) (TA0R - t0) > TIMEOUT) { *flags |= bit; return 0xFFFFu; }
    return ADC12MEM0;
}

int main(void)
{
    uint16_t       seq = 0, flags;
    uint16_t       val[6];
    const uint16_t rst = SYSRSTIV; /* 2 = brown-out/power-on, 0x0E = supply supervisor */

    FRCTL0 = 0xA500u | (FRCTL0 & 0x00FEu); /* FRAM write protection off */
    boot_count++;

    ports_init();
    TA0CTL    = (2u << 8) | (3u << 6) | (2u << 4) | 4u; /* SMCLK (1 MHz) / 8, continuous */

    UCA0CTLW0 = 1u;                      /* reset */
    UCA0CTLW0 = 0x0081u;                 /* 8N1, SMCLK */
    UCA0BRW   = 6u;
    UCA0MCTLW = (0x20u << 8) | (8u << 4) | 1u; /* 9600 baud at 1 MHz */
    UCA0CTLW0 = 0x0080u;

    ADC12CTL0 = (7u << 8) | (1u << 4);   /* sample 192 clocks (>= 35 us), ADC on */
    ADC12CTL1 = 1u << 9;                 /* sampling timer, MODOSC, single conversion */
    ADC12CTL2 = 2u << 4;                 /* 12 bit */
    ADC12CTL3 = (1u << 7) | (1u << 6);   /* temperature sensor on A30, AVCC/2 on A31 */

    uint16_t next = TA0R;
    while (1)
    {
        if ((seq & 15u) == 0)
        {
            line_start('C');
            put_hex(boot_count);
            put_hex(rst);
            for (uint16_t i = 0; i < 8; i++) put_hex(R16(TLV_CAL + 2u * i));
            line_end();
        }

        flags = 0;
        for (uint16_t r = 0; r < 3; r++)
        {
            const uint16_t bit = r == 0 ? 1u : r == 1 ? 2u : 4u;
            ADC12CTL0 &= (uint16_t) ~2u;
            REFCTL0 = r == 0 ? 0x0001u : r == 1 ? 0x0011u : 0x0021u; /* REFON, REFVSEL */
            WAIT(25u);                   /* 200 us, datasheet settling time is 80 us max */
            if (!(REFCTL0 & 0x1000u)) flags |= bit;
            val[2 * r]     = adc_read(30u, &flags, r == 0 ? 0x10u : r == 1 ? 0x20u : 0x40u);
            val[2 * r + 1] = adc_read(31u, &flags, r == 0 ? 0x10u : r == 1 ? 0x20u : 0x40u);
        }
        ADC12CTL0 &= (uint16_t) ~2u;
        REFCTL0 = 0;

        line_start('M');
        put_hex(boot_count);
        put_hex(seq);
        put_hex(flags);
        for (uint16_t i = 0; i < 6; i++) put_hex(val[i]);
        line_end();
        seq++;

        while ((uint16_t) (TA0R - next) < PERIOD) {}
        next += PERIOD;
    }
}
