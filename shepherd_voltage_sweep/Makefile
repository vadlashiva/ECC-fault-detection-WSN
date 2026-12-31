# needs: gcc-arm-none-eabi, clang + lld (with MSP430 target), Nordic nrfx MDK, CMSIS headers
NRFX  ?= ../tc/nrfx
CMSIS ?= ../tc/cmsis/CMSIS/Core/Include
all: voltage_sweep_nrf52.elf voltage_sweep_msp430.elf
voltage_sweep_nrf52.elf: nrf52/main.c nrf52/startup.c nrf52/linker.ld node_id.c
	arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -mfloat-abi=soft -Os -g -Wall -Wextra -ffreestanding -fno-builtin \
	  -fno-tree-loop-distribute-patterns -DNRF52840_XXAA -isystem $(NRFX)/mdk -isystem $(NRFX) -isystem $(CMSIS) -nostdlib \
	  -T nrf52/linker.ld nrf52/main.c nrf52/startup.c node_id.c -lgcc -o $@
	arm-none-eabi-size $@
voltage_sweep_msp430.elf: msp430/main.c msp430/crt0.S msp430/regs.h msp430/linker.ld node_id.c
	for f in msp430/main.c node_id.c msp430/crt0.S; do \
	  clang --target=msp430-elf -Os -Wall -Wextra -ffreestanding -fno-builtin -c $$f -o $$(basename $$f).o || exit 1; done
	ld.lld -T msp430/linker.ld crt0.S.o main.c.o node_id.c.o -o $@
	rm -f *.o
	arm-none-eabi-size -A $@ | head -12
clean:
	rm -f *.elf *.o
