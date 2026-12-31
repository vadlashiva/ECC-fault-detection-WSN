#include <stdint.h>
extern uint32_t _etext, _sdata, _edata, _sbss, _ebss, _stack_top;
int             main(void);

void            Default_Handler(void)
{
    /* unexpected fault: restart, which the log shows as a $B line with SREQ set */
    *(volatile uint32_t *) 0xE000ED0Cu = 0x05FA0004u;
    while (1) {}
}

void Reset_Handler(void)
{
    uint32_t *s = &_etext, *d = &_sdata;
    while (d < &_edata) *d++ = *s++;
    for (d = &_sbss; d < &_ebss;) *d++ = 0;
    main();
    while (1) {}
}

__attribute__((section(".isr_vector"), used)) void (*const vectors[16 + 48])(void) = {
        (void (*)(void)) & _stack_top,
        Reset_Handler,
        [2 ... 63] = Default_Handler,
};
