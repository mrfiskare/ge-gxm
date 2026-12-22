// SPDX-License-Identifier: GPL-3.0-or-later
//! Moving memory. For copies and clears Rust calls the ARM EABI's functions,
//! and without std its own versions of those go a word at a time, or a byte.
//! They are weak symbols, so these take their place: 32 bytes at a time.

core::arch::global_asm!(r#"
    .syntax unified
    .thumb
    .text
    .macro GE_ENTRY name
    .globl \name
    .type \name, %function
    .thumb_func
\name:
    .endm

    @ r0: to, r1: from, r2: bytes. Nothing is read after a lower byte of it
    @ has been written over, so that a move down may come here too.
    .p2align 4
GE_ENTRY __aeabi_memcpy
GE_ENTRY __aeabi_memcpy4
GE_ENTRY __aeabi_memcpy8
.Lge_copy:
    cmp r2, #16
    blo 4f
    @ The last 16 bytes go last, whatever of them has been moved before.
    add r3, r1, r2
    sub r3, r3, #16
    add r12, r0, r2
    sub r12, r12, #16
    vld1.8 {{d20, d21}}, [r3]
    subs r2, r2, #32
    blo 2f
1:  pld [r1, #160]
    vld1.8 {{d16-d19}}, [r1]!
    subs r2, r2, #32
    vst1.8 {{d16-d19}}, [r0]!
    bhs 1b
2:  adds r2, r2, #32
    beq 5f
    cmp r2, #16
    bls 3f
    vld1.8 {{d16, d17}}, [r1]
    vst1.8 {{d16, d17}}, [r0]
3:  vst1.8 {{d20, d21}}, [r12]
    bx lr
4:  tst r2, #8
    beq 6f
    vld1.8 {{d16}}, [r1]!
    vst1.8 {{d16}}, [r0]!
6:  lsls r3, r2, #30
    itt cs
    ldrcs r12, [r1], #4
    strcs r12, [r0], #4
    itt mi
    ldrhmi r12, [r1], #2
    strhmi r12, [r0], #2
    tst r2, #1
    itt ne
    ldrbne r3, [r1]
    strbne r3, [r0]
5:  bx lr

    .p2align 4
GE_ENTRY __aeabi_memmove
GE_ENTRY __aeabi_memmove4
GE_ENTRY __aeabi_memmove8
    subs r3, r0, r1
    cmp r3, r2
    bhs .Lge_copy
    @ Up, onto itself: from the end.
    add r0, r0, r2
    add r1, r1, r2
    subs r2, r2, #16
    blo 2f
1:  sub r1, r1, #16
    sub r0, r0, #16
    vld1.8 {{d16, d17}}, [r1]
    subs r2, r2, #16
    vst1.8 {{d16, d17}}, [r0]
    bhs 1b
2:  adds r2, r2, #16
    beq 4f
3:  ldrb r3, [r1, #-1]!
    subs r2, r2, #1
    strb r3, [r0, #-1]!
    bne 3b
4:  bx lr

    @ r0: to, r1: bytes, and of a set r2: the byte.
    .p2align 4
GE_ENTRY __aeabi_memclr
GE_ENTRY __aeabi_memclr4
GE_ENTRY __aeabi_memclr8
    movs r2, #0
GE_ENTRY __aeabi_memset
GE_ENTRY __aeabi_memset4
GE_ENTRY __aeabi_memset8
    cmp r1, #16
    blo 4f
    vdup.8 q8, r2
    vmov q9, q8
    add r3, r0, r1
    sub r3, r3, #16
    subs r1, r1, #32
    blo 2f
1:  subs r1, r1, #32
    vst1.8 {{d16-d19}}, [r0]!
    bhs 1b
2:  adds r1, r1, #32
    beq 5f
    cmp r1, #16
    bls 3f
    vst1.8 {{d16, d17}}, [r0]
3:  vst1.8 {{d16, d17}}, [r3]
    bx lr
4:  cbz r1, 5f
6:  strb r2, [r0], #1
    subs r1, r1, #1
    bne 6b
5:  bx lr
    .purgem GE_ENTRY
"#);
