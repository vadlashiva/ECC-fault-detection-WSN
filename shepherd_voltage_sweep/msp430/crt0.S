        .section .crt0,"ax",@progbits
        .globl  _start
_start: mov     #0x5A80, &0x015C        ; stop watchdog
        mov     #__stack, r1
        mov     #__romdata, r12
        mov     #__datastart, r13
1:      cmp     #__dataend, r13
        jhs     2f
        mov     @r12+, r14
        mov     r14, 0(r13)
        incd    r13
        jmp     1b
2:      mov     #__bssstart, r13
3:      cmp     #__bssend, r13
        jhs     4f
        clr     0(r13)
        incd    r13
        jmp     3b
4:      call    #main
5:      jmp     5b
        .section .vectors,"a",@progbits
        .rept   56                      ; 0xFF90..0xFFFF, every vector restarts the program
        .word   _start
        .endr
