; ============================================================================
; moe_cpu.asm - host-side GEMV for routed MoE experts that stay in system RAM.
; Part of the expert-sharing plan (llm.asm-Tools/improvement-simonx200-expert-sharing-cpu-3080ti-10G-2026-12-14/PLAN.md, M6).
;
; A non-resident expert is never streamed over PCIe: the CPU reads the GGML blocks
; straight out of the read-only GGUF mapping and computes the projection in place.
; The activation vector is quantized to q8_K (one f32 scale per 256 elements, which
; is exactly the IQ4_XS super-block), so a whole block sums exactly in int32 and
; meets float arithmetic once - that keeps the CPU result comparable to the GPU one.
;
; Needs AVX2 + F16C. Nothing in the engine calls this yet: `make test-moe-cpu`
; builds it into a shared library and drives it from Python; the CPUID gate and the
; graph hookup come with M5 (PLAN.md).
;
; IQ4_XS super-block (256 elements, 136 bytes) - the layout the SM86 kernel
; documents in kernels_qwen4.asm:618:
;   +0  d        f16
;   +2  scales_h u16   two bits per 32-element sub-block (high bits of ls)
;   +4  scales_l u32   four bits per 32-element sub-block (low bits of ls)
;   +8  qs[128]        4-bit codes, low nibble = even element of the pair
;   ib = 0..7: ls = ((scales_l >> (4*ib)) & 15) | (((scales_h >> (2*ib)) & 3) << 4)
;   dl = d * (ls - 32);  w = kvalues_iq4nl[code] * dl
; (ls - 32) is folded into the int16 weight operand: |kvalue| <= 127 and |ls-32| <= 32
; keep the product inside int16, and vpmaddwd then sums pairs exactly in int32.
; ============================================================================
bits 64
default rel

section .rodata
align 32
iq4xs_codebook:
    db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
iq4xs_nibble_mask:
    times 32 db 0x0F

section .text
global iq4xs_dot_q8k
global iq4xs_dot_rows_q8k

; float iq4xs_dot_q8k(const void *row /*rdi*/, const int8_t *xq /*rsi*/,
;                     const float *xs /*rdx*/, uint64_t K /*rcx*/)
;   row : K/256 IQ4_XS super-blocks (136 B each)      xq : K int8 activations
;   xs  : K/256 f32 activation scales                 K  : multiple of 256
iq4xs_dot_q8k:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov rbp,rsi
    mov r12,rdx
    shr rcx,8
    jz .zero
    mov r15,rcx
    call iq4xs_dot_core             ; xmm13 = dot product
    movss xmm0,xmm13
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.zero:
    vpxor xmm0,xmm0,xmm0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; void iq4xs_dot_rows_q8k(float *out /*rdi*/, const void *rows /*rsi*/,
;                         uint64_t row_stride /*rdx*/, const int8_t *xq /*rcx*/,
;                         const float *xs /*r8*/, uint64_t n /*r9*/, uint64_t K /*[rsp+8]*/)
;   One expert projection: n rows of K weights against the same activation.
;   Loop state lives on the stack because iq4xs_dot_core() owns rbx/rbp/r12/r15.
iq4xs_dot_rows_q8k:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax,[rsp+56]                ; K - the 7th argument, above the return address
    shr rax,8
    mov r10,rax                     ; super-blocks per row (r10 is scratch in the core)
    sub rsp,72
    mov [rsp],rdi                   ; out cursor
    mov [rsp+8],rdx                 ; row stride
    mov [rsp+16],rcx                ; xq base
    mov [rsp+24],r8                 ; xs base
    mov [rsp+32],r9                 ; rows left
    mov [rsp+40],r10                ; super-blocks per row
    mov [rsp+48],rsi                ; current row base (the core walks rbx across it)
    test r9,r9
    jz .done
.rows:
    mov rbx,[rsp+48]
    mov rbp,[rsp+16]
    mov r12,[rsp+24]
    mov r15,[rsp+40]
    test r15,r15
    jz .store_zero
    call iq4xs_dot_core
    mov rax,[rsp]
    movss [rax],xmm13
    jmp .next
.store_zero:
    mov rax,[rsp]
    mov dword [rax],0
.next:
    add qword [rsp],4
    mov rax,[rsp+48]
    add rax,[rsp+8]
    mov [rsp+48],rax
    dec qword [rsp+32]
    jnz .rows
.done:
    vzeroupper
    add rsp,72
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; iq4xs_dot_core - rbx = row, rbp = xq, r12 = xs, r15 = super-blocks -> xmm13 = float.

; Clobbers rax,rcx,rdx,r10,r11,r13,r14 and ymm0..ymm12.
iq4xs_dot_core:
    vmovdqa ymm7,[rel iq4xs_codebook]
    vmovdqa ymm6,[rel iq4xs_nibble_mask]
    vpxor xmm13,xmm13,xmm13
.blk:
    vpxor xmm11,xmm11,xmm11         ; int32 accumulator A
    vpxor xmm12,xmm12,xmm12         ; int32 accumulator B
    movzx eax,word [rbx]            ; d (f16 bits)
    vmovd xmm14,eax
    vcvtph2ps xmm14,xmm14           ; d as f32, lane 0
    movzx r13d,word [rbx+2]         ; scales_h
    mov r14d,[rbx+4]                ; scales_l
    xor r10d,r10d                   ; ib = 0..7
.sb:
    ; (ls - 32) of this 32-element sub-block, splatted to int16
    mov ecx,r10d
    shl ecx,2
    mov eax,r14d
    shr eax,cl
    and eax,15
    mov ecx,r10d
    add ecx,ecx
    mov edx,r13d
    shr edx,cl
    and edx,3
    shl edx,4
    or eax,edx
    sub eax,32
    vmovd xmm5,eax
    vpbroadcastw ymm5,xmm5
    ; 32 codes: 16 bytes of qs, low nibbles first, then high nibbles
    mov eax,r10d
    shl eax,4
    vmovdqu xmm1,[rbx+rax+8]
    vpand xmm2,xmm1,xmm6
    vpsrlw xmm3,xmm1,4
    vpand xmm3,xmm3,xmm6
    vpshufb xmm2,xmm7,xmm2          ; kvalues_iq4nl[lo]
    vpshufb xmm3,xmm7,xmm3          ; kvalues_iq4nl[hi]
    vpmovsxbw ymm2,xmm2
    vpmovsxbw ymm3,xmm3
    vpmullw ymm2,ymm2,ymm5          ; * (ls - 32)
    vpmullw ymm3,ymm3,ymm5
    ; the same 32 activations, widened to int16
    mov eax,r10d
    shl eax,5
    vmovdqu xmm8,[rbp+rax]
    vmovdqu xmm9,[rbp+rax+16]
    vpmovsxbw ymm8,xmm8
    vpmovsxbw ymm9,xmm9
    vpmaddwd ymm8,ymm2,ymm8         ; int32 pair sums, exact
    vpmaddwd ymm9,ymm3,ymm9
    vpaddd ymm11,ymm11,ymm8
    vpaddd ymm12,ymm12,ymm9
    inc r10d
    cmp r10d,8
    jb .sb
    ; fold the super-block: total += (float)sum * d * xs[block]
    vpaddd ymm11,ymm11,ymm12
    vextracti128 xmm10,ymm11,1
    vpaddd xmm11,xmm11,xmm10        ; four int32 lanes left
    vpshufd xmm10,xmm11,0x4E
    vpaddd xmm11,xmm11,xmm10
    vpshufd xmm10,xmm11,0xB1
    vpaddd xmm11,xmm11,xmm10        ; lane 0 = super-block sum
    vmovd r11d,xmm11
    cvtsi2ss xmm10,r11d
    mulss xmm10,xmm14
    mulss xmm10,[r12]
    addss xmm13,xmm10
    add r12,4
    add rbx,136
    add rbp,256
    dec r15
    jnz .blk
    ret

; ============================================================================
; Q4_K row dot - the `ffn_down_exps` weights of the UD-IQ4_XS export are Q4_K.
; block_q4_K (256 elements, 144 bytes), the semantics of Strata's scalar reference
; engine/src/quant/dot_generic.cpp::dot_q4_K_q8_K_generic:
;   +0  d f16, +2 dmin f16, +4 scales[12], +16 qs[128]
;   element order: 4 groups of 64; in group j the LOW nibbles of the 32 qs bytes are
;   the group's first 32 elements, their HIGH nibbles the last 32.
;   8 sub-blocks of 32 elements with a 6-bit scale sc and a 6-bit min mn:
;     A_j = scales[j], B_j = scales[4+j], C_j = scales[8+j]          (j = 0..3)
;     sc[2j] = A_j & 0x3F            mn[2j] = B_j & 0x3F
;     sc[2j+1] = (C_j & 0x0F) | ((A_j >> 6) << 4)   mn[2j+1] = (C_j >> 4) | ((B_j >> 6) << 4)
;   w = q * sc - mn, and the super-block contributes  d * SUM(w * x)  with the two
;   factors kept apart:  SUM(q*sc*x)*d  -  SUM(mn*SUM(x))*dmin.
; The activation is the same q8_K vector as for IQ4_XS plus xb = the int32 sum of xq
; over every 16 elements (GGML's bsums) - that is what makes the min term two scalar
; multiplies per group instead of a horizontal reduce per row.
; Instruction shape is the one measured in Measurements/strata/2026-12-13-g27-test-avx2-impl2
; (G27, AVX2, K=4096, 1024 rows: q4_K 106,5-109,6 ns/row): vpmaddubsw over 32 elements,
; then vpmaddwd with the sub-block scale folded into the int16 operand.
; Needs AVX2 + F16C.
; ============================================================================
section .rodata
align 32
q4k_nibble_mask: times 32 db 0x0F

section .text
global q4k_dot_q8k
global q4k_dot_rows_q8k

; float q4k_dot_q8k(const void *row /*rdi*/, const int8_t *xq /*rsi*/, const float *xs /*rdx*/,
;                   const int32_t *xb /*rcx*/, uint64_t K /*r8*/)
q4k_dot_q8k:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov rbp,rsi
    mov r12,rdx
    mov r13,rcx
    shr r8,8
    jz .q_zero
    mov r14,r8
    call q4k_dot_core
    movss xmm0,xmm13
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.q_zero:
    vpxor xmm0,xmm0,xmm0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; void q4k_dot_rows_q8k(float *out /*rdi*/, const void *rows /*rsi*/, uint64 stride /*rdx*/,
;                       const int8_t *xq /*rcx*/, const float *xs /*r8*/, const int32_t *xb /*r9*/,
;                       uint64 n /*[rsp+8]*/, uint64 K /*[rsp+16]*/)
q4k_dot_rows_q8k:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax,[rsp+64]                  ; K - the 8th argument (n is the 7th, below)
    shr rax,8
    mov r10,rax                       ; super-blocks per row
    mov r11,[rsp+56]                  ; rows left
    sub rsp,64
    mov [rsp],rdi                     ; out cursor
    mov [rsp+8],rsi                   ; current row base
    mov [rsp+16],rdx                  ; row stride
    mov [rsp+24],rcx                  ; xq base
    mov [rsp+32],r8                   ; xs base
    mov [rsp+40],r9                   ; xb base
    mov [rsp+48],r10                  ; super-blocks per row
    mov [rsp+56],r11                  ; rows left
    test r11,r11
    jz .q_done
.q_rows:
    mov rbx,[rsp+8]
    mov rbp,[rsp+24]
    mov r12,[rsp+32]
    mov r13,[rsp+40]
    mov r14,[rsp+48]
    test r14,r14
    jz .q_zero_store
    call q4k_dot_core
    mov rax,[rsp]
    movss [rax],xmm13
    jmp .q_next
.q_zero_store:
    mov rax,[rsp]
    mov dword [rax],0
.q_next:
    add qword [rsp],4
    mov rax,[rsp+8]
    add rax,[rsp+16]
    mov [rsp+8],rax
    dec qword [rsp+56]
    jnz .q_rows
.q_done:
    vzeroupper
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; q4k_dot_core - rbx = row, rbp = xq, r12 = xs, r13 = xb, r14 = super-blocks -> xmm13.
; Clobbers rax,rcx,rdx,rsi,rdi,r8..r11,r15 and ymm0..ymm12.
q4k_dot_core:
    sub rsp,16
    vmovdqa ymm7,[rel q4k_nibble_mask]
    vpxor xmm13,xmm13,xmm13
.q_blk:
    vpxor xmm11,xmm11,xmm11             ; int32 accumulator SUM(q*sc*x)
    vpxor xmm12,xmm12,xmm12
    xor r15d,r15d                       ; int32 accumulator SUM(mn*SUM(x))
    ; --- the 8 sub-block scales and mins, ggml's packing (see dot_generic.cpp) ---
    ;   s[0..3]  = sc[0..3] low six bits + sc[4..7] high two bits
    ;   s[4..7]  = mn[0..3] low six bits + mn[4..7] high two bits
    ;   s[8..11] = sc[4..7] low four nibbles | mn[4..7] low four nibbles
    ; The eight bytes of sc and of mn land in [rsp+0..7] / [rsp+8..15], so one
    ; 16-bit load per group yields the pair (sc[2j], sc[2j+1]).
    mov ecx,[rbx+8]                     ; s[4..7]
    mov edx,[rbx+12]                    ; s[8..11]
    mov eax,[rbx+4]                     ; s[0..3]
    mov r8d,eax
    and r8d,0x3F3F3F3F
    mov [rsp],r8d                       ; sc[0..3]
    mov r8d,edx
    and r8d,0x0F0F0F0F
    mov r9d,eax
    shr r9d,2
    and r9d,0x30303030
    or r8d,r9d
    mov [rsp+4],r8d                     ; sc[4..7]
    mov r8d,ecx
    and r8d,0x3F3F3F3F
    mov [rsp+8],r8d                     ; mn[0..3]
    shr edx,4
    and edx,0x0F0F0F0F
    shr ecx,2
    and ecx,0x30303030
    or edx,ecx
    mov [rsp+12],edx                    ; mn[4..7]
    xor r11d,r11d                       ; group j = 0..3
.q_grp:
    movzx r10d,word [rsp+r11*2]         ; sc[2j], sc[2j+1]
    movzx edx,r10b                      ; sc_lo
    shr r10d,8
    movzx r8d,r10b                      ; sc_hi
    movzx r10d,word [rsp+8+r11*2]       ; mn[2j], mn[2j+1]
    movzx r9d,r10b                      ; mn_lo
    shr r10d,8                          ; mn_hi now in r10b
    ; the min term needs nothing but the activation sums (32 elements = two xb entries)
    mov eax,r11d
    shl eax,2
    mov esi,[r13+rax*4]
    add esi,[r13+rax*4+4]
    imul esi,r9d
    add r15d,esi
    mov esi,[r13+rax*4+8]
    add esi,[r13+rax*4+12]
    imul esi,r10d
    add r15d,esi
    ; weights: 32 qs bytes -> 32 low nibbles (elements 64j..64j+31), 32 high nibbles
    mov eax,r11d
    shl eax,5
    vmovdqu ymm1,[rbx+rax+16]
    vpand ymm2,ymm1,ymm7
    vpsrlw ymm3,ymm1,4
    vpand ymm3,ymm3,ymm7
    ; activations: 64 int8, no widening needed for vpmaddubsw
    add eax,eax
    vmovdqu ymm4,[rbp+rax]
    vmovdqu ymm5,[rbp+rax+32]
    vpmaddubsw ymm2,ymm2,ymm4           ; pair sums in int16 (<= 2*15*127 = 3810)
    vpmaddubsw ymm3,ymm3,ymm5
    vmovd xmm6,edx
    vpbroadcastw ymm6,xmm6              ; sc[2j] in every int16
    vmovd xmm8,r8d
    vpbroadcastw ymm8,xmm8              ; sc[2j+1]
    vpmaddwd ymm2,ymm2,ymm6             ; exact in int32
    vpmaddwd ymm3,ymm3,ymm8
    vpaddd ymm11,ymm11,ymm2
    vpaddd ymm12,ymm12,ymm3
    inc r11d
    cmp r11d,4
    jb .q_grp
    ; fold the super-block: total += xs * (d * SUM(q*sc*x) - dmin * SUM(mn*SUM(x)))
    vpaddd ymm11,ymm11,ymm12
    vextracti128 xmm10,ymm11,1
    vpaddd xmm11,xmm11,xmm10
    vpshufd xmm10,xmm11,0x4E
    vpaddd xmm11,xmm11,xmm10
    vpshufd xmm10,xmm11,0xB1
    vpaddd xmm11,xmm11,xmm10            ; lane 0 = SUM(q*sc*x)
    vmovd r9d,xmm11
    cvtsi2ss xmm10,r9d
    vmovd xmm0,[rbx]                    ; {d, dmin} as two f16
    vcvtph2ps xmm0,xmm0
    mulss xmm10,xmm0                    ; * d
    cvtsi2ss xmm9,r15d
    vpshufd xmm12,xmm0,0x55             ; dmin into lane 0
    mulss xmm9,xmm12                    ; * dmin
    subss xmm10,xmm9
    mulss xmm10,[r12]                   ; * the activation scale of this super-block
    addss xmm13,xmm10
    add r12,4
    add rbx,144
    add rbp,256
    add r13,64                          ; 16 xb int32 per super-block
    dec r14
    jnz .q_blk
    add rsp,16
    ret
