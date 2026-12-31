MEMORY { FLASH (rx) : ORIGIN = 0x0, LENGTH = 1M   RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 256k }
ENTRY(Reset_Handler)
_stack_top = 0x20010000;
SECTIONS {
  .text : { KEEP(*(.isr_vector)) *(.text*) *(.rodata*) . = ALIGN(4); _etext = .; } >FLASH
  .data : AT(_etext) { . = ALIGN(4); _sdata = .; *(.data*) . = ALIGN(4); _edata = .; } >RAM
  .bss (NOLOAD) : { . = ALIGN(4); _sbss = .; *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .; } >RAM
  /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) }
}
