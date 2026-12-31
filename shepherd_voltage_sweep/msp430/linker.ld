/* Never place anything at 0xFF80..0xFF8F: JTAG, BSL and IP-protection signatures. */
OUTPUT_ARCH(msp430)
ENTRY(_start)
MEMORY {
  RAM  (rw) : ORIGIN = 0x1C00, LENGTH = 0x1000
  FRAM (rx) : ORIGIN = 0x4000, LENGTH = 0x2000
  VEC  (r)  : ORIGIN = 0xFF90, LENGTH = 0x0070
}
__stack = 0x2C00;
SECTIONS {
  .text : { KEEP(*(.crt0)) *(.text*) *(.rodata*) . = ALIGN(2); } >FRAM
  .persistent : { KEEP(*(.persistent)) . = ALIGN(2); } >FRAM
  .data : { . = ALIGN(2); __datastart = .; *(.data*) . = ALIGN(2); __dataend = .; } >RAM AT>FRAM
  __romdata = LOADADDR(.data);
  .bss (NOLOAD) : { . = ALIGN(2); __bssstart = .; *(.bss*) *(COMMON) . = ALIGN(2); __bssend = .; } >RAM
  .vectors : { KEEP(*(.vectors)) } >VEC
  /DISCARD/ : { *(.ARM.*) *(.eh_frame*) *(.MSP430.attributes) }
}
