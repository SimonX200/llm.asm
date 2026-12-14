; ============================================================================
; ple_dequant.inc - dequantize one 128-element PLE (n-gram) table row into
;   float[128].  Two GGML dtypes reach this code:
;     IQ4_NL (type 20): 18 B per 32 elements - [f16 d][16 bytes of two 4-bit codes],
;                       value = kvalues_iq4nl[code] * d.
;     Q8_0   (type 8):  34 B per 32 elements - [f16 d][32 int8], value = q * d.
;   RDI = float[128] destination, RSI = row bytes. The routines preserve
;   RBX, RBP and R12..R15; EAX/ECX/EDX/XMM0..XMM1 are scratch.
;   Included by host_qwen4.asm and by tests/native_ple_test.asm (host unit test).
; ============================================================================

section .rodata
align 16
iq4nl_lut_f32:
    dd -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0
    dd    1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0

section .text
; Convert IEEE-754 binary16 in EAX (low 16 bits) to binary32 in XMM0.
; Pure scalar x86-64 (zero AVX/F16C dependency; Ring-0 bare-metal safe!).
; Clobbers EAX, ECX, EDX.
f16_to_f32_scalar:
    mov ecx,eax
    and ecx,0x8000
    shl ecx,16                      ; sign bit in bit 31
    mov edx,eax
    shr edx,10
    and edx,0x1f                    ; exp (5 bits)
    and eax,0x03ff                  ; mant (10 bits)
    test edx,edx
    jz .sub_or_zero
    cmp edx,31
    je .inf_or_nan
    add edx,112                     ; exp - 15 + 127
    shl edx,23
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm0,eax
    ret
.sub_or_zero:
    test eax,eax
    jnz .subnorm
    movd xmm0,ecx
    ret
.subnorm:
    ; Normalize subnormal: shift mant left until bit 10 is set
    mov edx,113                     ; 127 - 14
.sn_lp:
    dec edx
    shl eax,1
    test eax,0x0400
    jz .sn_lp
    and eax,0x03ff
    shl edx,23
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm0,eax
    ret
.inf_or_nan:
    shl eax,13
    or eax,0x7f800000
    or eax,ecx
    movd xmm0,eax
    ret

; Dequantize one IQ4_NL row (128 elems = 4 blocks of 18 bytes) from RSI -> RDI (float[128]).
; Preserves RBX, RBP, R12..R15.
iq4nl_dequant_128:
    push rbx
    push r12
    lea r12,[iq4nl_lut_f32]
    mov ebx,4                       ; 4 blocks of 32 elems
.blk:
    movzx eax,word [rsi]            ; fp16 d
    call f16_to_f32_scalar          ; xmm0 = d
    add rsi,2
    xor ecx,ecx                     ; j = 0..15
.elem:
    movzx eax,byte [rsi+rcx]
    mov edx,eax
    and eax,15
    shr edx,4
    movss xmm1,[r12+rax*4]
    mulss xmm1,xmm0
    movss [rdi+rcx*4],xmm1          ; out[j]
    movss xmm2,[r12+rdx*4]
    mulss xmm2,xmm0
    movss [rdi+rcx*4+64],xmm2       ; out[j + 16]
    inc ecx
    cmp ecx,16
    jb .elem
    add rsi,16
    add rdi,128                     ; 32 floats
    dec ebx
    jnz .blk
    pop r12
    pop rbx
    ret

; Dequantize one Q8_0 row (128 elems = 4 blocks of 34 bytes: f16 d + 32 x i8)
; from RSI -> RDI (float[128]). SSE2 only; preserves RBX, RBP, R12..R15.
q8_0_dequant_128:
    push rbx
    mov ebx,4                       ; 4 blocks of 32 elements
.blk:
    movzx eax,word [rsi]            ; fp16 d
    add rsi,2
    call f16_to_f32_scalar          ; xmm0 = d (lane 0)
    shufps xmm0,xmm0,0              ; d in all four lanes
    xor ecx,ecx                     ; j = 0..28, step 4
.elem:
    movd xmm1,[rsi+rcx]             ; four int8 codes
    punpcklbw xmm1,xmm1             ; b0 b0 b1 b1 ...
    punpcklwd xmm1,xmm1             ; b0 b0 b0 b0 | b1 b1 b1 b1
    psrad xmm1,24                   ; four sign-extended int32
    cvtdq2ps xmm1,xmm1
    mulps xmm1,xmm0                 ; w = d * q
    movups [rdi+rcx*4],xmm1         ; out[j .. j+3]
    add ecx,4
    cmp ecx,32
    jb .elem
    add rsi,32
    add rdi,128                     ; 32 floats
    dec ebx
    jnz .blk
    pop rbx
    ret
