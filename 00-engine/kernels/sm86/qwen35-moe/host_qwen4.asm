; ============================================================================
; host_qwen4.asm - Qwen4-35B-A3B (qwen4exp) Host Orchestration:
;   - GGUF metadata & tensor setup (HC, PLE, split QKV/Gate, Beta/Alpha, MTP)
;   - CPU 64-bit XOR N-gram hash + 16-head gather (Q8_0 or IQ4_NL) from the 11-21 GiB RAM shard
;   - 4-stream Hyper-Connection read/write graph emitters
;   - Layer-1 PLE / Engram GPU block emitter
; ============================================================================

section .rodata
align 16
q4_inv_hc:      dd 0.25
q4_out_hc_norm: db 'output_hc_norm.weight',0
q4_out_hc_down: db 'output_hc_down.weight',0
q4_out_hc_up:   db 'output_hc_up.weight',0
q4_ple_key_nm:  db 'blk.1.ple_key.weight',0
q4_ple_val_nm:  db 'blk.1.ple_value.weight',0
q4_ple_nk_nm:   db 'blk.1.ple_norm_key.weight',0
q4_ple_nq_nm:   db 'blk.1.ple_norm_query.weight',0
q4_ple_nc_nm:   db 'blk.1.ple_norm_conv.weight',0
q4_ple_cv_nm:   db 'blk.1.ple_conv1d.weight',0
q4_k_nextn:     db 'nextn_predict_layers',0
q4_k_hcc:       db 'hyper_connection.count',0
q4_k_hclr:      db 'hyper_connection.low_rank',0
q4_k_ple_eos:   db 'ple.eos_token_id',0
q4_k_ple_mult:  db 'ple.layer_multipliers',0
q4_k_ple_off:   db 'ple.head_offsets',0
q4_k_ple_voc:   db 'ple.head_vocab_sizes',0
q4_suf_qkvg:    db 'attn_qkv_gate.weight',0
q4_suf_ba:      db 'ssm_beta_alpha.weight',0
q4_suf_hcan:    db 'hc_attn_norm.weight',0
q4_suf_hcadi:   db 'hc_attn_down_inject.weight',0
q4_suf_hcau:    db 'hc_attn_up.weight',0
q4_suf_hcfn:    db 'hc_ffn_norm.weight',0
q4_suf_hcfdi:   db 'hc_ffn_down_inject.weight',0
q4_suf_hcfu:    db 'hc_ffn_up.weight',0
q4_mtp_enorm:   db 'blk.40.nextn.enorm.weight',0
q4_mtp_hnorm:   db 'blk.40.nextn.hnorm.weight',0
q4_mtp_eh:      db 'blk.40.nextn.eh_proj.weight',0
q4_mtp_hcn:     db 'blk.40.nextn.hc_head_norm.weight',0
q4_mtp_hcd:     db 'blk.40.nextn.hc_head_down.weight',0
q4_mtp_hcu:     db 'blk.40.nextn.hc_head_up.weight',0

%ifndef MTP_K
%define MTP_K 1
%endif
%define MTP_CHUNK 64

section .bss
alignb 8
mtp_disabled:   resb 1
mtp_ready:      resb 1
mtp_verify_snap: resb 1
mtp_has_R:      resb 1
cur_gdn_idx:    resd 1
mtp_n_layers:   resq 1
mtp_enorm_t:    resq 1
mtp_hnorm_t:    resq 1
mtp_eh_t:       resq 1
mtp_hcn_t:      resq 1
mtp_hcd_t:      resq 1
mtp_hcu_t:      resq 1
mtp_pos:        resq 1
mtp_fwd_ids:    resq 1
mtp_fwd_n:      resd 1
mtp_q_head:     resd 1
mtp_q_tail:     resd 1
mtp_q_in:       resd 8
mtp_q_out:      resd 8
mtp_vtoks:      resd 4
ple_prev_snap:  resd 8
mtp_draft_rounds: resq 1
mtp_draft_acc:  resq 1
s_mtp_eh:       resq 1
s_mtp_R_last:   resq 1
s_mtp_R_next:   resq 1
s_mtp_R_save:   resq 1
s_mtp_R_snap:   resq 1
s_ple_snap:     resq 1
s_conv_snap:    resq 1
s_ssm_snap:     resq 1
mtp_verify_pool: resq 1
mtp_draft_pool0: resq 1
mtp_draft_pool1: resq 1
mtp_rst_pools:  resq 4
mtp_verify_cnt: resq 1
mtp_draft_cnt0: resq 1
mtp_draft_cnt1: resq 1
mtp_rst_cnts:   resq 4
mtp_graphs_ready: resb 1
mtp_draft_long: resb 1
mtp_verify_long: resb 1
alignb 8
hc_count:       resq 1
hc_lr:          resq 1
hc_dim:         resq 1
out_hc_norm:    resq 1
out_hc_down:    resq 1
out_hc_up:      resq 1
ple_key_t:      resq 1
ple_val_t:      resq 1
ple_nk_t:       resq 1
ple_nq_t:       resq 1
ple_nc_t:       resq 1
ple_conv_t:     resq 1
ple_eos_id:     resq 1
ple_dequant:    resq 1              ; active PLE row dequantizer (Q8_0 or IQ4_NL)
ple_mult:       resq 3
ple_offset:     resq 16
ple_vocab:      resq 16
ple_prev:       resd 2              ; [oldest (t-2), newest (t-1)], init -1
q4_inv_sqrt_dim: resd 1
alignb 8
; GPU buffers for Qwen4 (allocated in qwen4_alloc)
sR:             resq 1              ; [CHUNK, 4*dim] f32
sR_norm:        resq 1              ; [CHUNK, 4*dim] f32
s_hc_lo:        resq 1              ; [CHUNK, hc_lr] f32
s_hc_inj:       resq 1              ; [CHUNK, 4] f32
s_hc_gate:      resq 1              ; [CHUNK, 4*dim] f32
s_ple_emb:      resq 1              ; [CHUNK, dim] f32 (WC BAR-mapped!)
s_ple_key:      resq 1              ; [CHUNK, 4*dim] f32
s_ple_qry:      resq 1              ; [CHUNK, 4*dim] f32
s_ple_val:      resq 1              ; [CHUNK, dim] f32
s_ple_gated:    resq 1              ; [CHUNK, 4*dim] f32
s_ple_norm:     resq 1              ; [CHUNK, 4*dim] f32
s_ple_hist:     resq 1              ; [4*dim * 9] f32 (288 KiB)
alignb 64
ple_host_buf:   resd CHUNK * 2048   ; 4 MiB host staging for PLE gather

section .text
; Read a GGUF numeric array (U32/I32/U64/I64) into QWORD array.
; RDI = arch-suffix key, RSI = dst qword*, EDX = expected count
qwen4_read_u64_arr:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13d,edx
    call parameter_address
    test rax,rax
    jz bad_shape
    cmp dword [rax],9               ; GGUF_TYPE_ARRAY
    jne bad_shape
    mov ebx,[rax+4]                 ; element type
    mov rcx,[rax+8]                 ; length
    cmp rcx,r13
    jb bad_shape
    lea rsi,[rax+16]
    xor ecx,ecx
.lp:
    cmp ebx,10                      ; U64
    je .q64
    cmp ebx,11                      ; I64
    je .q64
    cmp ebx,4                       ; U32
    je .u32
    cmp ebx,5                       ; I32
    jne bad_shape
    movsxd rax,dword [rsi+rcx*4]
    jmp .st
.u32:
    mov eax,dword [rsi+rcx*4]
    jmp .st
.q64:
    mov rax,qword [rsi+rcx*8]
.st:
    mov [r12+rcx*8],rax
    inc ecx
    cmp ecx,r13d
    jb .lp
    pop r13
    pop r12
    pop rbx
    ret

; Called from graph_init when is_qwen4 == 1 (after nlayer, dim, etc. are read).
qwen4_init_meta:
    push rbx
    ; Subtract in-file MTP blocks (nextn_predict_layers) from trunk nlayer
    lea rdi,[q4_k_nextn]
    call parameter
    mov [mtp_n_layers],rax
    cmp rax,[nlayer]
    jae bad_shape
    sub [nlayer],rax

    lea rdi,[q4_k_hcc]
    call parameter
    cmp rax,4
    jne bad_shape
    mov [hc_count],rax

    lea rdi,[q4_k_hclr]
    call parameter
    cmp rax,32
    jb bad_shape
    mov [hc_lr],rax

    mov rax,[dim]
    shl rax,2
    mov [hc_dim],rax

    ; Precompute 1.0 / sqrt(dim)
    cvtsi2ss xmm0,qword [dim]
    sqrtss xmm0,xmm0
    movss xmm1,[one]
    divss xmm1,xmm0
    movss [q4_inv_sqrt_dim],xmm1

    ; Read PLE metadata
    lea rdi,[q4_k_ple_eos]
    call parameter
    mov [ple_eos_id],rax

    lea rdi,[q4_k_ple_mult]
    lea rsi,[ple_mult]
    mov edx,3
    call qwen4_read_u64_arr

    lea rdi,[q4_k_ple_off]
    lea rsi,[ple_offset]
    mov edx,16
    call qwen4_read_u64_arr

    lea rdi,[q4_k_ple_voc]
    lea rsi,[ple_vocab]
    mov edx,16
    call qwen4_read_u64_arr

    ; Output HC mixer tensors
    lea rdi,[q4_out_hc_norm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [out_hc_norm],rax
    lea rdi,[q4_out_hc_down]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [out_hc_down],rax
    lea rdi,[q4_out_hc_up]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [out_hc_up],rax

    ; Layer-1 PLE tensors
    lea rdi,[q4_ple_key_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_key_t],rax
    lea rdi,[q4_ple_val_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_val_t],rax
    lea rdi,[q4_ple_nk_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_nk_t],rax
    lea rdi,[q4_ple_nq_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_nq_t],rax
    lea rdi,[q4_ple_nc_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_nc_t],rax
    lea rdi,[q4_ple_cv_nm]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [ple_conv_t],rax

    ; Optional in-file MTP layer (blk.40.nextn.*)
    mov byte [mtp_ready],0
    cmp byte [mtp_disabled],0
    jne .no_mtp
    cmp qword [mtp_n_layers],1
    jb .no_mtp
    cmp qword [nlayer],40
    jne .no_mtp
    lea rdi,[q4_mtp_enorm]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_enorm_t],rax
    lea rdi,[q4_mtp_hnorm]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_hnorm_t],rax
    lea rdi,[q4_mtp_eh]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_eh_t],rax
    lea rdi,[q4_mtp_hcn]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_hcn_t],rax
    lea rdi,[q4_mtp_hcd]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_hcd_t],rax
    lea rdi,[q4_mtp_hcu]
    call gg_tensor
    test rax,rax
    jz .no_mtp
    mov [mtp_hcu_t],rax
    mov byte [mtp_ready],1
.no_mtp:
    pop rbx
    ret

; Load per-layer Qwen4 tensors (HC + split attn_qkv_gate + split ssm_beta_alpha)
; R13 = layers[l], R14 = ptr past "blk.<l>." in keybuf
qwen4_init_layer:
    push rbx
    ; 1. HC attn: norm, down_inject -> (HC_AD, HC_AI), up
    mov rdi,r14
    lea rsi,[q4_suf_hcan]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [r13+HC_AN],rax

    mov rdi,r14
    lea rsi,[q4_suf_hcadi]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov rbx,rax
    mov rdi,rbx
    xor esi,esi
    mov edx,[hc_lr]
    call gg_make_slice
    mov [r13+HC_AD],rax
    mov rdi,rbx
    mov esi,[hc_lr]
    mov edx,4
    call gg_make_slice
    mov [r13+HC_AI],rax

    mov rdi,r14
    lea rsi,[q4_suf_hcau]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [r13+HC_AU],rax

    ; 2. HC ffn: norm, down_inject -> (HC_FD, HC_FI), up
    mov rdi,r14
    lea rsi,[q4_suf_hcfn]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [r13+HC_FN],rax

    mov rdi,r14
    lea rsi,[q4_suf_hcfdi]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov rbx,rax
    mov rdi,rbx
    xor esi,esi
    mov edx,[hc_lr]
    call gg_make_slice
    mov [r13+HC_FD],rax
    mov rdi,rbx
    mov esi,[hc_lr]
    mov edx,4
    call gg_make_slice
    mov [r13+HC_FI],rax

    mov rdi,r14
    lea rsi,[q4_suf_hcfu]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [r13+HC_FU],rax

    ; 3. If GDN layer has merged attn_qkv_gate & ssm_beta_alpha, split into QKV/Z and BETA/ALPHA!
    mov rdi,r14
    lea rsi,[q4_suf_qkvg]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz .not_gdn
    mov rbx,rax
    mov rdi,rbx
    xor esi,esi
    mov edx,[convwidth]
    call gg_make_slice
    mov [r13+QKV],rax
    mov rdi,rbx
    mov esi,[convwidth]
    mov edx,[valuewidth]
    call gg_make_slice
    mov [r13+Z],rax

    mov rdi,r14
    lea rsi,[q4_suf_ba]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov rbx,rax
    ; IMPORTANT: in qwen4exp GGUF, ssm_beta_alpha = [BETA (0..hv-1) | ALPHA (hv..2*hv-1)]!
    mov rdi,rbx
    xor esi,esi
    mov edx,[hvalue]
    call gg_make_slice
    mov [r13+BETA],rax
    mov rdi,rbx
    mov esi,[hvalue]
    mov edx,[hvalue]
    call gg_make_slice
    mov [r13+ALPHA],rax
.not_gdn:
    pop rbx
    ret

; Allocate Qwen4 GPU activation buffers + WC s_ple_emb + s_ple_hist.
qwen4_alloc:
    push r12
    xor r12d,r12d
    %macro Q4_SLOT 2
        mov rax,%2
        imul rax,CHUNK*4
        add rax,255
        and rax,~255
        mov [%1],r12
        add r12,rax
    %endmacro
    Q4_SLOT sR,          [hc_dim]
    Q4_SLOT sR_norm,     [hc_dim]
    Q4_SLOT s_hc_lo,     [hc_lr]
    Q4_SLOT s_hc_inj,    4
    Q4_SLOT s_hc_gate,   [hc_dim]
    Q4_SLOT s_ple_key,   [hc_dim]
    Q4_SLOT s_ple_qry,   [hc_dim]
    Q4_SLOT s_ple_val,   [dim]
    Q4_SLOT s_ple_gated, [hc_dim]
    Q4_SLOT s_ple_norm,  [hc_dim]
    ; s_ple_hist = hc_dim * 9 * 4 bytes (288 KiB)
    mov [s_ple_hist],r12
    mov rax,[hc_dim]
    imul rax,36
    add rax,255
    and rax,~255
    add r12,rax

    mov rdi,r12
    xor esi,esi
    call alloc_checked
    add [sR],rax
    add [sR_norm],rax
    add [s_hc_lo],rax
    add [s_hc_inj],rax
    add [s_hc_gate],rax
    add [s_ple_key],rax
    add [s_ple_qry],rax
    add [s_ple_val],rax
    add [s_ple_gated],rax
    add [s_ple_norm],rax
    add [s_ple_hist],rax

    ; WC BAR-mapped s_ple_emb for direct CPU -> VRAM burst writes
    mov rdi,[dim]
    imul rdi,CHUNK*4
    mov esi,2|16
    call alloc_checked
    mov [s_ple_emb],rax

    ; MTP (blk.40) scratch + exact zero-replay rollback snapshots
    cmp byte [mtp_ready],0
    je .no_mtp_alloc
    xor r12d,r12d
    ; s_mtp_eh: [MTP_CHUNK * 4, 2 * dim] f32
    mov [s_mtp_eh],r12
    mov rax,[dim]
    shl rax,5                       ; 2 * dim * 4 * 4 = 32 * dim
    imul rax,MTP_CHUNK
    add rax,255
    and rax,~255
    add r12,rax
    ; s_mtp_R_last, s_mtp_R_next, s_mtp_R_save: 3 * [hc_dim] f32
    mov rcx,[hc_dim]
    shl rcx,2
    add rcx,255
    and rcx,~255
    mov [s_mtp_R_last],r12
    add r12,rcx
    mov [s_mtp_R_next],r12
    add r12,rcx
    mov [s_mtp_R_save],r12
    add r12,rcx
    ; s_mtp_R_snap: MTP_K * [hc_dim] f32
    mov [s_mtp_R_snap],r12
    mov rax,rcx
    imul rax,MTP_K
    add r12,rax
    ; s_ple_snap: MTP_K * hc_dim * 9 * 4 bytes
    mov [s_ple_snap],r12
    mov rax,[hc_dim]
    imul rax,36*MTP_K
    add rax,255
    and rax,~255
    add r12,rax
    ; s_conv_snap: MTP_K * nlinear * conv_bytes
    mov [s_conv_snap],r12
    mov rax,[conv_bytes]
    imul rax,[nlinear]
    imul rax,MTP_K
    add rax,255
    and rax,~255
    add r12,rax
    ; s_ssm_snap: MTP_K * nlinear * ssm_bytes
    mov [s_ssm_snap],r12
    mov rax,[ssm_bytes]
    imul rax,[nlinear]
    imul rax,MTP_K
    add rax,255
    and rax,~255
    add r12,rax

    mov rdi,r12
    xor esi,esi
    call alloc_checked
    add [s_mtp_eh],rax
    add [s_mtp_R_last],rax
    add [s_mtp_R_next],rax
    add [s_mtp_R_save],rax
    add [s_mtp_R_snap],rax
    add [s_ple_snap],rax
    add [s_conv_snap],rax
    add [s_ssm_snap],rax

    ; Single 2624 KiB BAR-mapped WC VRAM block for all 7 pre-baked MTP QMD graphs!
    mov edi,2624*1024
    mov esi,2|8|16
    call alloc_checked
    mov [mtp_verify_pool],rax
%ifdef SASS_SM120
    push rax
    mov rdi,rax
    mov esi,2624*1024
    call qmd5_shadow_alloc
    pop rax
%endif
    add rax,2048*1024
    mov [mtp_draft_pool0],rax
    add rax,64*1024
    mov [mtp_draft_pool1],rax
    add rax,64*1024
    mov [mtp_rst_pools+0],rax
    add rax,128*1024
    mov [mtp_rst_pools+8],rax
    add rax,128*1024
    mov [mtp_rst_pools+16],rax
    add rax,128*1024
    mov [mtp_rst_pools+24],rax
    mov byte [mtp_graphs_ready],0
.no_mtp_alloc:
    pop r12
    ret

; Reset PLE history, prev tokens & MTP state (called from clear_state when is_qwen4 == 1)
qwen4_clear_state:
    mov dword [ple_prev],-1
    mov dword [ple_prev+4],-1
    mov qword [mtp_pos],0
    mov byte [mtp_has_R],0
    mov byte [mtp_verify_snap],0
    mov dword [mtp_q_head],0
    mov dword [mtp_q_tail],0
    mov qword [mtp_draft_rounds],0
    mov qword [mtp_draft_acc],0
    mov rax,[hc_dim]
    imul rax,36
    mov rdi,[stage]
    mov rcx,rax
    shr rcx,3
    xor eax,eax
    rep stosq
    sfence
    mov rdi,[s_ple_hist]
    mov rsi,[stage]
    mov rdx,[hc_dim]
    imul rdx,36
    jmp gpu_dma_copy

; PLE row dequantizers (f16 converter, IQ4_NL and Q8_0 rows) live in
; ple_dequant.inc - host unit tests build against that include alone.
%include "ple_dequant.inc"

; Compute PLE N-gram hashes & gather rows (Q8_0 or IQ4_NL) for a batch of tokens.
; RSI = host u32 token_ids[], EDX = batch (1..CHUNK).
; Updates ple_prev[0..1] and burst-streams [batch, 2048] f32 to [s_ple_emb]!
qwen4_ple_stage:
    cmp qword [ple_table_base],0
    je .done
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi                     ; token_ids ptr
    mov r13d,edx                    ; batch
    ; Pick the row dequantizer once per call: Q8_0 (type 8) or IQ4_NL (type 20).
    cmp qword [ple_type],8
    jne .pd_iq4nl
    lea rax,[q8_0_dequant_128]
    jmp .pd_ready
.pd_iq4nl:
    lea rax,[iq4nl_dequant_128]
.pd_ready:
    mov [ple_dequant],rax
    xor r14d,r14d                   ; i = 0..batch-1
    lea r15,[ple_host_buf]
.tok:
    movsxd r8,dword [r12+r14*4]     ; ctx[0] = tok_i (signed 64-bit)
    mov rbp,[ple_eos_id]
    ; ctx[1]: newest predecessor = ple_prev[1]
    movsxd r9,dword [ple_prev+4]
    xor ebx,ebx                     ; cut = 0
    test r9,r9
    js .cut1
    cmp r9,rbp
    jne .ok1
.cut1:
    mov ebx,1
    mov r9,rbp
.ok1:
    ; ctx[2]: oldest predecessor = ple_prev[0]
    movsxd r10,dword [ple_prev]
    test ebx,ebx
    jnz .cut2
    test r10,r10
    js .cut2
    cmp r10,rbp
    jne .ok2
.cut2:
    mov r10,rbp
.ok2:
    ; Advance sliding window: prev[0] = prev[1], prev[1] = tok_i
    mov eax,[ple_prev+4]
    mov [ple_prev],eax
    mov eax,[r12+r14*4]
    mov [ple_prev+4],eax

    ; mixed_2 = ctx[0]*mult[0] ^ ctx[1]*mult[1]
    mov rax,r8
    imul rax,[ple_mult]
    mov rdx,r9
    imul rdx,[ple_mult+8]
    xor rax,rdx
    mov r8,rax                      ; r8 = mixed_2
    ; mixed_3 = mixed_2 ^ (ctx[2]*mult[2])
    mov rdx,r10
    imul rdx,[ple_mult+16]
    xor rax,rdx
    mov r9,rax                      ; r9 = mixed_3

    ; Gather 16 heads (h=0..7 use mixed_2, h=8..15 use mixed_3)
    xor ebx,ebx                     ; h = 0..15
.head:
    mov rax,r8
    cmp ebx,8
    cmovae rax,r9
    xor edx,edx
    div qword [ple_vocab+rbx*8]     ; rdx = mixed % vocab[h]
    add rdx,[ple_offset+rbx*8]      ; rdx = row_idx
    imul rdx,[ple_row_bytes]        ; row index * row_bytes (72 IQ4_NL / 136 Q8_0)
    mov rsi,[ple_table_base]
    add rsi,rdx
    mov rdi,r15
    push r8
    push r9
    call qword [ple_dequant]
    pop r9
    pop r8
    add r15,512                     ; 128 floats = 512 bytes
    inc ebx
    cmp ebx,16
    jb .head

    inc r14d
    cmp r14d,r13d
    jb .tok

    ; Stream [batch * 2048 * 4] bytes to WC VRAM [s_ple_emb]
    mov rdi,[s_ple_emb]
    lea rsi,[ple_host_buf]
    mov edx,r13d
    shl rdx,13                      ; * 8192 bytes (2048 floats)
    call stream_to_gpu

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.done:
    ret

; ============================================================================
; Emit k_hc_norm4: per-stream RMSNorm [batch, 4, dim] -> [batch, 4, dim]
; RDI = x_va, RSI = w_tensor*, RDX = y_va
; ============================================================================
emit_hc_norm4:
    mov [args+0x00],rdi
    mov rax,[rsi+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    mov [args+0x10],rdx
    mov eax,[dim]
    mov [args+0x18],eax
    mov eax,[epsilon]
    mov [args+0x1c],eax
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [dim]
    divss xmm0,xmm1
    movss [args+0x20],xmm0
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_hc_norm4,4,256,48,1024
    ret

; ============================================================================
; Emit Hyper-Connection read:
;   RDI = R_va, RSI = norm_t*, RDX = down_t*, RCX = up_t*,
;   R8  = inj_t* (or 0 for output_hc), R9 = mixed_out_va
; Leaves inject[batch, 4] in [s_hc_inj] when R8 != 0.
; ============================================================================
emit_hc_read:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx                     ; down_t
    mov r13,rcx                     ; up_t
    mov r14,r8                      ; inj_t (or 0)
    mov r15,r9                      ; mixed_out_va

    ; 1. sR_norm = hc_norm4(R_va, norm_t)
    mov rdx,[sR_norm]
    call emit_hc_norm4

    ; 2. s_hc_lo = sR_norm @ down_t.T  ([batch, 8192] -> [batch, 256])
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    mov rdi,r12
    mov rsi,[sR_norm]
    mov rdx,[s_hc_lo]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; 3. Optional s_hc_inj = sR_norm @ inj_t.T  ([batch, 8192] -> [batch, 4])
    test r14,r14
    jz .no_inj
    mov rdi,r14
    mov rsi,[sR_norm]
    mov rdx,[s_hc_inj]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
.no_inj:

    ; 4. s_hc_lo = silu(s_hc_lo * 0.25)
    ARG64_AT 0x00,[s_hc_lo]
    mov rax,[batch]
    imul rax,[hc_lr]
    mov [args+0x08],eax
    mov edx,[q4_inv_hc]
    mov [args+0x0c],edx
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rax+255]
    shr rsi,8
    OP_EX k_hc_down_silu,rsi,256,32,1024

    ; 5. s_hc_gate = s_hc_lo @ up_t.T  ([batch, 256] -> [batch, 8192])
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    mov rdi,r13
    mov rsi,[s_hc_lo]
    mov rdx,[s_hc_gate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; 6. mixed_out = 0.25 * sum_c (sR_norm[c] * sigmoid(s_hc_gate[c]))
    ARG64_AT 0x00,[sR_norm]
    ARG64_AT 0x08,[s_hc_gate]
    mov [args+0x10],r15
    ARG32_AT 0x18,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_hc_gate_mean,rsi,256,32,1024

    ; Reset quantized activation cache (mixed_out is fresh FP32!)
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit Hyper-Connection residual write: sR += blk_out * 2*sigmoid(s_hc_inj/4)
; RDI = R_va, RSI = blk_out_va, RDX = inj_va
emit_hc_write:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    ARG32_AT 0x18,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_hc_write,rsi,256,32,1024
    ret

; ============================================================================
; Emit Layer-1 PLE / Engram GPU block (modifies sR in-place, advances s_ple_hist)
; ============================================================================
emit_ple_block:
    cmp qword [ple_table_base],0
    je .skip
    ; 1. s_ple_key = ple_key @ s_ple_emb (BF16, 2048 -> 8192)
    mov rdi,[ple_key_t]
    mov rsi,[s_ple_emb]
    mov rdx,[s_ple_key]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; 2. s_ple_val = ple_value @ s_ple_emb (BF16, 2048 -> 2048)
    mov rdi,[ple_val_t]
    mov rsi,[s_ple_emb]
    mov rdx,[s_ple_val]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

    ; 3. s_ple_norm = gnorm4(s_ple_key, ple_norm_key)  [distinct dst, zero alias]
    mov rdi,[s_ple_key]
    mov rsi,[ple_nk_t]
    mov rdx,[s_ple_norm]
    call emit_hc_norm4

    ; 4. s_ple_qry = gnorm4(sR, ple_norm_query)
    mov rdi,[sR]
    mov rsi,[ple_nq_t]
    mov rdx,[s_ple_qry]
    call emit_hc_norm4

    ; 5. s_ple_gated = gate(s_ple_norm, s_ple_qry) * s_ple_val
    ARG64_AT 0x00,[s_ple_norm]
    ARG64_AT 0x08,[s_ple_qry]
    ARG64_AT 0x10,[s_ple_val]
    ARG64_AT 0x18,[s_ple_gated]
    ARG32_AT 0x20,[dim]
    ARG32_AT 0x24,[q4_inv_sqrt_dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX k_ple_gate_bcast,4,256,48,1024

    ; 6. s_ple_norm = gnorm4(s_ple_gated, ple_norm_conv)
    mov rdi,[s_ple_gated]
    mov rsi,[ple_nc_t]
    mov rdx,[s_ple_norm]
    call emit_hc_norm4

    ; 7. sR += s_ple_gated + silu(dilated_conv(s_ple_hist, s_ple_norm, ple_conv1d)) & shift hist
    cmp byte [mtp_verify_snap],0
    jne .ple_snap_loop
    ARG64_AT 0x00,[sR]
    ARG64_AT 0x08,[s_ple_gated]
    ARG64_AT 0x10,[s_ple_norm]
    ARG64_AT 0x18,[s_ple_hist]
    WEIGHT_VA 0x20,[ple_conv_t]
    ARG32_AT 0x28,[hc_dim]
    ARG32_AT 0x2c,[batch]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[hc_dim]
    add rsi,255
    shr rsi,8
    OP_EX k_ple_conv_add,rsi,256,48,1024
.skip:
    ret

.ple_snap_loop:
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d
    mov r14,[hc_dim]
    shl r14,2                       ; row_bytes = hc_dim * 4
    mov r15,[hc_dim]
    imul r15,36                     ; hist_bytes = hc_dim * 9 * 4
.ple_b:
    mov r13,r12
    imul r13,r14
    mov rax,[sR]
    add rax,r13
    mov [args+0x00],rax
    mov rax,[s_ple_gated]
    add rax,r13
    mov [args+0x08],rax
    mov rax,[s_ple_norm]
    add rax,r13
    mov [args+0x10],rax
    ARG64_AT 0x18,[s_ple_hist]
    WEIGHT_VA 0x20,[ple_conv_t]
    ARG32_AT 0x28,[hc_dim]
    mov dword [args+0x2c],1
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[hc_dim]
    add rsi,255
    shr rsi,8
    OP_EX k_ple_conv_add,rsi,256,48,1024
    lea rax,[r12+1]
    cmp rax,[batch]
    jae .ple_b_next
    mov rdi,r12
    imul rdi,r15
    add rdi,[s_ple_snap]
    mov rsi,[s_ple_hist]
    mov rdx,[hc_dim]
    imul rdx,9
    call emit_vram_copy
.ple_b_next:
    inc r12
    cmp r12,[batch]
    jb .ple_b
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; ============================================================================
; High-bandwidth 128-bit GPU->GPU copy: RDI=dst, RSI=src, EDX=n_f32 (mult of 4)
; ============================================================================
emit_vram_copy:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],edx
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,edx
    add esi,1023
    shr esi,10
    OP_EX k_vram_copy_128,rsi,256,32,1024
    ret

; ============================================================================
; Step-by-step GDN conv4 + delta128 with intermediate state snapshots for MTP verify.
; R13 = &layers[l], R14 = &state_ptrs[l*2].
; ============================================================================
qwen4_emit_gdn_snap:
    push rbx
    push r12
    push r15
    xor r12d,r12d
.gdn_b:
    ; 1. k_conv4_l2_fused for single token b = r12
    mov rax,[convwidth]
    imul rax,r12
    shl rax,2
    add rax,[sqkv]
    mov [args+0x00],rax
    WEIGHT_VA 0x08,[r13+CONV]
    ARG64_AT 0x10,[r14]             ; conv_state
    mov rax,[keywidth]
    imul rax,r12
    shl rax,2
    mov rbx,rax
    add rax,[sq]
    mov [args+0x18],rax
    mov rax,[sk]
    add rax,rbx
    mov [args+0x20],rax
    mov rax,[valuewidth]
    imul rax,r12
    shl rax,2
    mov r15,rax
    add rax,[sv]
    mov [args+0x28],rax
    ARG32_AT 0x30,[convwidth]
    ARG32_AT 0x34,[keywidth]
    ARG32_AT 0x38,[valuewidth]
    ARG32_AT 0x3c,[hkey]
    mov dword [args+0x40],1
    ARG32_AT 0x44,[epsilon]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[convwidth]
    shr rsi,7
    OP_EX k_conv4_l2_fused,rsi,128,48,1024

    ; 2. k_delta128_fast for single token b = r12
    mov rax,[sq]
    add rax,rbx
    mov [args+0x00],rax
    mov rax,[sk]
    add rax,rbx
    mov [args+0x08],rax
    mov rax,[sv]
    add rax,r15
    mov [args+0x10],rax
    mov rax,[hvalue]
    imul rax,r12
    shl rax,2
    mov rcx,rax
    add rax,[sa]
    mov [args+0x18],rax
    mov rax,[sb]
    add rax,rcx
    mov [args+0x20],rax
    WEIGHT_VA 0x28,[r13+ACOEF]
    WEIGHT_VA 0x30,[r13+DT]
    ARG64_AT 0x38,[r14+8]           ; ssm_state
    mov rax,[sout]
    add rax,r15
    mov [args+0x40],rax
    ARG32_AT 0x48,[hkey]
    ARG32_AT 0x4c,[hvalue]
    ARG32_AT 0x50,[valuewidth]
    mov dword [args+0x54],1
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[valuewidth]
    shr rsi,2
    OP_EX k_delta128_fast,rsi,128,48,1024

    ; 3. Snapshot conv_state & ssm_state for b < batch - 1
    lea rax,[r12+1]
    cmp rax,[batch]
    jae .gdn_b_next
    mov rbx,r12
    imul rbx,[nlinear]
    mov eax,[cur_gdn_idx]
    add rbx,rax
    mov rdi,rbx
    imul rdi,[conv_bytes]
    add rdi,[s_conv_snap]
    mov rsi,[r14]
    mov rdx,[conv_bytes]
    shr rdx,2
    call emit_vram_copy
    mov rdi,rbx
    imul rdi,[ssm_bytes]
    add rdi,[s_ssm_snap]
    mov rsi,[r14+8]
    mov rdx,[ssm_bytes]
    shr rdx,2
    call emit_vram_copy
.gdn_b_next:
    inc r12
    cmp r12,[batch]
    jb .gdn_b
    inc dword [cur_gdn_idx]
    pop r15
    pop r12
    pop rbx
    ret

; ============================================================================
; Restore PLE + all GDN conv/ssm + s_mtp_R_last + ple_prev from snapshot slot EDI (0..MTP_K-1).
; Emits copy QMDs into current [target_pool]; caller calls flush_graph.
; ============================================================================
mtp_emit_restore_snap:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov ebx,edi                     ; slot (0..MTP_K-1)
    ; Restore host ple_prev
    mov eax,[ple_prev_snap+rbx*8]
    mov [ple_prev],eax
    mov eax,[ple_prev_snap+rbx*8+4]
    mov [ple_prev+4],eax
    ; Restore s_ple_hist (if PLE loaded)
    cmp qword [ple_table_base],0
    je .rst_no_ple
    mov rax,[hc_dim]
    imul rax,36
    imul rax,rbx
    mov rsi,[s_ple_snap]
    add rsi,rax
    mov rdi,[s_ple_hist]
    mov rdx,[hc_dim]
    imul rdx,9
    call emit_vram_copy
.rst_no_ple:
    ; Restore s_mtp_R_last from s_mtp_R_snap[slot]
    mov rax,[hc_dim]
    shl rax,2
    imul rax,rbx
    mov rsi,[s_mtp_R_snap]
    add rsi,rax
    mov rdi,[s_mtp_R_last]
    mov edx,[hc_dim]
    call emit_vram_copy
    ; Restore all GDN conv_state & ssm_state
    xor r12d,r12d                   ; layer idx
    xor r15d,r15d                   ; gdn idx
    lea r13,[layers]
    lea r14,[state_ptrs]
.rst_layer:
    cmp qword [r13+QKV],0
    je .rst_next
    mov rax,rbx
    imul rax,[nlinear]
    add rax,r15
    push rax
    mov rsi,rax
    imul rsi,[conv_bytes]
    add rsi,[s_conv_snap]
    mov rdi,[r14]
    mov rdx,[conv_bytes]
    shr rdx,2
    call emit_vram_copy
    pop rax
    mov rsi,rax
    imul rsi,[ssm_bytes]
    add rsi,[s_ssm_snap]
    mov rdi,[r14+8]
    mov rdx,[ssm_bytes]
    shr rdx,2
    call emit_vram_copy
    inc r15
.rst_next:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .rst_layer
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Run MTP blk.40 on (R_in_va, tok_ids_host[0..n-1]) at KV position kv_pos.
; RDI=R_in_va, RSI=tok_ids_host, EDX=n (1..MTP_CHUNK), RCX=kv_pos, R8D=want_draft (0/1).
; Output: sR holds updated [n, 4*dim]; if want_draft!=0, returns EAX = drafted token ID.
; ============================================================================
mtp_run_block40:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                     ; R_in_va
    mov r13,rsi                     ; tok_ids_host
    mov r14d,edx                    ; n
    mov r15,rcx                     ; kv_pos
    mov ebx,r8d                     ; want_draft
    push qword [position]
    push qword [batch]

    ; Stage token IDs & RoPE for kv_pos .. kv_pos + n - 1
    mov rdi,[token_ids_va]
    mov rsi,r13
    mov ecx,r14d
    rep movsd
    mov [position],r15
    mov [batch],r14
    mov rdx,[state_va]
    mov [rdx+4],r15d                ; start_pos = kv_pos
    mov [rdx+8],r14d                ; batch = n
    call compute_rope_angles
    sfence

    mov rax,[qmd_pool]
    mov [target_pool],rax

    ; 1. Embedding lookup -> sx [n, dim]
    mov rdi,[token_ids_va]
    call emit_embed

    ; 2. enorm(sx) -> sx_norm [n, dim]
    mov rdi,[sx]
    mov rsi,[mtp_enorm_t]
    mov rdx,[sx_norm]
    mov rcx,r14
    call emit_rmsnorm

    ; 3. hnorm(R_in) -> sR_norm [n, 4*dim] (per-stream RMSNorm)
    mov rdi,r12
    mov rsi,[mtp_hnorm_t]
    mov rdx,[sR_norm]
    call emit_hc_norm4

    ; 4. Pack [sx_norm | sR_norm[c]] -> s_mtp_eh [n*4, 2*dim]
    ARG64_AT 0x00,[sx_norm]
    ARG64_AT 0x08,[sR_norm]
    ARG64_AT 0x10,[s_mtp_eh]
    ARG32_AT 0x18,[dim]
    mov dword [grid_y],4
    mov [grid_z],r14d
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_mtp_pack_eh,rsi,256,32,1024
    mov dword [grid_z],1

    ; 5. sR = s_mtp_eh @ eh_proj.T ([n*4, 4096] -> [n*4, 2048] == [n, 8192])
    mov rax,r14
    shl rax,2
    mov [batch],rax
    mov rdi,[mtp_eh_t]
    mov rsi,[s_mtp_eh]
    mov rdx,[sR]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov [batch],r14

    ; 6. Run blk.40 (QSA + MoE + HC) via emit_one_layer!
    mov r12,[nlayer]                ; 40
    mov rax,r12
    imul rax,320
    lea r13,[layers+rax]
    mov rax,r12
    shl rax,4
    lea r14,[state_ptrs+rax]
    call emit_one_layer

    ; 7. Optional draft head + argmax -> [state_va + 0x20]
    test ebx,ebx
    jz .mtp_b40_flush
    mov qword [batch],1
    mov rdi,[sR]
    mov rsi,[mtp_hcn_t]
    mov rdx,[mtp_hcd_t]
    mov rcx,[mtp_hcu_t]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[state_va]
    add rdi,0x20
    call emit_argmax_at
.mtp_b40_flush:
    call flush_graph
    pop qword [batch]
    pop qword [position]
    xor eax,eax
    test ebx,ebx
    jz .mtp_b40_ret
    mov rdx,[state_va]
    mov eax,[rdx+0x20]
.mtp_b40_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Sync/rollback any unconsumed speculative queue before forward() or mismatched decode.
; ============================================================================
mtp_sync_before_forward:
    mov eax,[mtp_q_head]
    cmp eax,[mtp_q_tail]
    jae .sync_done
    mov rdx,[qmd_pool]
    mov [target_pool],rdx
    mov edi,eax
    call mtp_emit_restore_snap
    call flush_graph
    mov dword [mtp_q_head],0
    mov dword [mtp_q_tail],0
    mov rax,[position]
    dec rax
    mov [mtp_pos],rax
    mov byte [mtp_has_R],1
.sync_done:
    ret

; ============================================================================
; Advance MTP (blk.40) KV cache after trunk forward() completes.
; Reads [mtp_fwd_ids], [mtp_fwd_n], [head_in] (= sR[L-1]).
; ============================================================================
mtp_after_forward:
    push rbx
    push r12
    push r13
    push r14
    mov r12,[mtp_fwd_ids]
    mov r13d,[mtp_fwd_n]            ; L >= 1

    ; 1. Save sR[L-1] -> s_mtp_R_next (and sR[0] -> s_mtp_R_save if L>1 && has_R)
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[s_mtp_R_next]
    mov rsi,[head_in]
    mov edx,[hc_dim]
    call emit_vram_copy
    cmp r13d,1
    jbe .af_no_save0
    cmp byte [mtp_has_R],0
    je .af_no_save0
    mov rdi,[s_mtp_R_save]
    mov rsi,[sR]
    mov edx,[hc_dim]
    call emit_vram_copy
.af_no_save0:
    call flush_graph

    ; 2. Bridge pair (s_mtp_R_last, tok[0]) if mtp_has_R != 0
    cmp byte [mtp_has_R],0
    je .af_pairs
    mov rdi,[s_mtp_R_last]
    mov rsi,r12
    mov edx,1
    mov rcx,[mtp_pos]
    xor r8d,r8d
    call mtp_run_block40
    inc qword [mtp_pos]
    cmp r13d,1
    jbe .af_fin
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[sR]
    mov rsi,[s_mtp_R_save]
    mov edx,[hc_dim]
    call emit_vram_copy
    call flush_graph

.af_pairs:
    ; 3. Intra-chunk pairs (sR[idx], tok[idx+1]) for idx = 0 .. L-2 in MTP_CHUNK batches
    cmp r13d,1
    jbe .af_fin
    xor ebx,ebx                     ; idx = 0
    lea r14d,[r13d-1]               ; total_pairs = L - 1
.af_lp:
    cmp ebx,r14d
    jae .af_fin
    mov edx,r14d
    sub edx,ebx
    cmp edx,MTP_CHUNK
    jbe .af_n_ok
    mov edx,MTP_CHUNK
.af_n_ok:
    push rdx
    mov rdi,[hc_dim]
    shl rdi,2
    imul rdi,rbx
    add rdi,[sR]
    lea rsi,[r12+rbx*4+4]
    mov rcx,[mtp_pos]
    xor r8d,r8d
    call mtp_run_block40
    pop rdx
    add [mtp_pos],rdx
    add ebx,edx
    jmp .af_lp

.af_fin:
    ; 4. s_mtp_R_last = s_mtp_R_next, head_in = s_mtp_R_last, mtp_has_R = 1
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[s_mtp_R_last]
    mov rsi,[s_mtp_R_next]
    mov edx,[hc_dim]
    call emit_vram_copy
    call flush_graph
    mov rax,[s_mtp_R_last]
    mov [head_in],rax
    mov byte [mtp_has_R],1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Pre-bake all static MTP QMD graphs (verify, draft0, draft1, restore0..3) into VRAM!
; ============================================================================
build_mtp_draft_graphs:
    push rbx
    push r12
    push r13
    push r14
    push qword [batch]
    cmp qword [mtp_pos],512
    setae byte [mtp_draft_long]

    ; Helper inline: bake draft0 (R_in = s_mtp_R_last) then draft1 (R_in = sR)
    xor ebx,ebx
.bmd_lp:
    mov rax,[mtp_draft_pool0]
    mov rdx,[s_mtp_R_last]
    test ebx,ebx
    jz .bmd_sel
    mov rax,[mtp_draft_pool1]
    mov rdx,[sR]
.bmd_sel:
    push rax
    push rdx
    mov [target_pool],rax
    mov qword [pending],0
    mov qword [batch],1
    mov rdi,[token_ids_va]
    call emit_embed
    mov rdi,[sx]
    mov rsi,[mtp_enorm_t]
    mov rdx,[sx_norm]
    mov ecx,1
    call emit_rmsnorm
    pop rdi                         ; R_in
    mov rsi,[mtp_hnorm_t]
    mov rdx,[sR_norm]
    call emit_hc_norm4
    ARG64_AT 0x00,[sx_norm]
    ARG64_AT 0x08,[sR_norm]
    ARG64_AT 0x10,[s_mtp_eh]
    ARG32_AT 0x18,[dim]
    mov dword [grid_y],4
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_mtp_pack_eh,rsi,256,32,1024
    mov qword [batch],4
    mov rdi,[mtp_eh_t]
    mov rsi,[s_mtp_eh]
    mov rdx,[sR]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov qword [batch],1
    mov r12,[nlayer]
    mov rax,r12
    imul rax,320
    lea r13,[layers+rax]
    mov rax,r12
    shl rax,4
    lea r14,[state_ptrs+rax]
    push qword [position]
    mov rax,[mtp_pos]
    mov [position],rax
    call emit_one_layer
    pop qword [position]
    mov qword [batch],1
    mov rdi,[sR]
    mov rsi,[mtp_hcn_t]
    mov rdx,[mtp_hcd_t]
    mov rcx,[mtp_hcu_t]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[state_va]
    add rdi,0x20
    call emit_argmax_at
    pop rdi                         ; pool VA
    call bake_static_pool
    test ebx,ebx
    jnz .bmd_st1
    mov [mtp_draft_cnt0],rax
    jmp .bmd_nxt
.bmd_st1:
    mov [mtp_draft_cnt1],rax
.bmd_nxt:
    inc ebx
    cmp ebx,2
    jb .bmd_lp

    mov rax,[qmd_pool]
    mov [target_pool],rax
    pop qword [batch]
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

build_mtp_verify_graph:
    push rbx
    push qword [batch]
    cmp qword [position],512
    setae byte [mtp_verify_long]
    mov rax,[mtp_verify_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov qword [batch],MTP_K+1
    mov byte [mtp_verify_snap],1
    mov rdi,[token_ids_va]
    call emit_forward_layers
    mov byte [mtp_verify_snap],0
    mov rdi,[s_mtp_R_snap]
    mov rsi,[sR]
    mov edx,[hc_dim]
    imul edx,MTP_K
    call emit_vram_copy
    mov qword [batch],MTP_K+1
    mov rdi,[sR]
    mov rsi,[out_hc_norm]
    mov rdx,[out_hc_down]
    mov rcx,[out_hc_up]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    xor ebx,ebx
.bmg_am:
    mov rsi,[vocab]
    shl rsi,2
    imul rsi,rbx
    add rsi,[logits]
    mov rdi,[state_va]
    lea rdi,[rdi+0x20+rbx*4]
    call emit_argmax_from
    inc ebx
    cmp ebx,MTP_K+1
    jb .bmg_am
    mov rdi,[mtp_verify_pool]
    call bake_static_pool
    mov [mtp_verify_cnt],rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    pop qword [batch]
    pop rbx
    ret

build_mtp_graphs:
    cmp byte [mtp_graphs_ready],0
    jne .bmg_done
    push rbx
    push qword [batch]

    ; 1. Bake mtp_verify_pool (batch=4 trunk + snapshots + R_snap + batched head + 4 argmaxes)
    call build_mtp_verify_graph

    ; 2. Bake mtp_rst_pools[0..2] (restore snap[slot]) and mtp_rst_pools[3] (sR[3] -> s_mtp_R_last)
    xor ebx,ebx
.bmg_rst:
    mov rax,[mtp_rst_pools+rbx*8]
    mov [target_pool],rax
    mov qword [pending],0
    cmp ebx,MTP_K
    jae .bmg_rst_all
    mov edi,ebx
    call mtp_emit_restore_snap
    jmp .bmg_rst_bake
.bmg_rst_all:
    mov rsi,[hc_dim]
    shl rsi,2
    imul rsi,MTP_K
    add rsi,[sR]
    mov rdi,[s_mtp_R_last]
    mov edx,[hc_dim]
    call emit_vram_copy
.bmg_rst_bake:
    mov rdi,[mtp_rst_pools+rbx*8]
    call bake_static_pool
    mov [mtp_rst_cnts+rbx*8],rax
    inc ebx
    cmp ebx,MTP_K+1
    jb .bmg_rst

    ; 3. Bake mtp_draft_pool0 & mtp_draft_pool1
    call build_mtp_draft_graphs

    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov byte [mtp_graphs_ready],1
    pop qword [batch]
    pop rbx
.bmg_done:
    ret

; Fast static-pool single draft step: EDI = tok_id, RSI = kv_pos, EDX = pool_idx (0 or 1) -> EAX = draft_tok
mtp_run_static_draft:
    push rbx
    push r12
    push qword [position]
    push qword [batch]
    mov ebx,edx
    mov r12,rsi
    ; Rebake draft pools once if kv_pos crosses 512
    cmp r12,512
    setae al
    cmp al,[mtp_draft_long]
    je .msd_ready
    push rdi
    push qword [mtp_pos]
    mov [mtp_pos],r12
    call build_mtp_draft_graphs
    pop qword [mtp_pos]
    pop rdi
.msd_ready:
    mov rdx,[token_ids_va]
    mov [rdx],edi
    mov [position],r12
    mov qword [batch],1
    mov rdx,[state_va]
    mov [rdx+4],r12d
    mov dword [rdx+8],1
    call compute_rope_angles
    mov rdi,[mtp_draft_pool0]
    mov rsi,[mtp_draft_cnt0]
    test ebx,ebx
    jz .msd_go
    mov rdi,[mtp_draft_pool1]
    mov rsi,[mtp_draft_cnt1]
.msd_go:
    call run_static_pool
    pop qword [batch]
    pop qword [position]
    mov rdx,[state_va]
    mov eax,[rdx+0x20]
    pop r12
    pop rbx
    ret

; ============================================================================
; MTP Speculative Decode: EDI = input token ID -> EAX = next greedy token ID.
; ============================================================================
mtp_decode_step_and_head:
    ; 1. Fast queue check (zero GPU launches on accepted drafts!)
    mov eax,[mtp_q_head]
    cmp eax,[mtp_q_tail]
    jae .mtp_need_round
    cmp edi,[mtp_q_in+rax*4]
    jne .mtp_q_mismatch
    mov ecx,[mtp_q_out+rax*4]
    inc eax
    mov [mtp_q_head],eax
    inc qword [position]
    mov eax,ecx
    ret
.mtp_q_mismatch:
    push rdi
    call mtp_sync_before_forward
    pop rdi

.mtp_need_round:
    ; Fallback to single-token decode if mtp_has_R == 0 or near max_seq
    cmp byte [mtp_has_R],0
    je .mtp_single_fb
    mov rax,[position]
    add rax,MTP_K+2
    cmp rax,[max_seq]
    ja .mtp_single_fb

    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov [mtp_vtoks],edi             ; vtoks[0] = tok_0

    ; 2. Draft MTP_K tokens via pre-baked blk.40 pools (zero QMD rebuild!)
    mov edi,[mtp_vtoks+0]
    mov rsi,[mtp_pos]
    xor edx,edx
    call mtp_run_static_draft
    mov [mtp_vtoks+4],eax           ; d1
%if MTP_K >= 2
    mov edi,eax
    mov rsi,[mtp_pos]
    inc rsi
    mov edx,1
    call mtp_run_static_draft
    mov [mtp_vtoks+8],eax           ; d2
%endif
%if MTP_K >= 3
    mov edi,eax
    mov rsi,[mtp_pos]
    add rsi,2
    mov edx,1
    call mtp_run_static_draft
    mov [mtp_vtoks+12],eax          ; d3
%endif

    ; 3. Record ple_prev snapshots before staging PLE for [tok_0, d1..dK]
    mov eax,[ple_prev+4]
    mov [ple_prev_snap+0],eax
    mov eax,[mtp_vtoks+0]
    mov [ple_prev_snap+4],eax       ; snap[0] = [old_prev1, tok_0]
%if MTP_K >= 2
    mov [ple_prev_snap+8],eax
    mov eax,[mtp_vtoks+4]
    mov [ple_prev_snap+12],eax      ; snap[1] = [tok_0, d1]
%endif
%if MTP_K >= 3
    mov [ple_prev_snap+16],eax
    mov eax,[mtp_vtoks+8]
    mov [ple_prev_snap+20],eax      ; snap[2] = [d1, d2]
%endif

    lea rsi,[mtp_vtoks]
    mov edx,MTP_K+1
    call qwen4_ple_stage

    ; 4. Trunk verify batch = K + 1 (= 4) via pre-baked mtp_verify_pool (ONE doorbell ring!)
    ; Rebake verify pool once if position crosses 512 (activates 8-way split-K stripes!)
    cmp qword [position],512
    setae al
    cmp al,[mtp_verify_long]
    je .mtp_ver_ready
    call build_mtp_verify_graph
.mtp_ver_ready:
    mov rdi,[token_ids_va]
    lea rsi,[mtp_vtoks]
    mov ecx,MTP_K+1
    rep movsd
    mov qword [batch],MTP_K+1
    mov rdx,[state_va]
    mov eax,[position]
    mov [rdx+4],eax
    mov dword [rdx+8],MTP_K+1
    call compute_rope_angles
    mov rdi,[mtp_verify_pool]
    mov rsi,[mtp_verify_cnt]
    call run_static_pool

    ; 5. Compare verified predictions p[0..K] against drafts d[1..K]
    mov rdx,[state_va]
    mov r12d,[rdx+0x20]             ; p0
    mov r13d,[rdx+0x24]             ; p1
    mov r14d,[rdx+0x28]             ; p2
    mov r15d,[rdx+0x2c]             ; p3
    xor ebx,ebx                     ; n_acc = 0
    cmp r12d,[mtp_vtoks+4]
    jne .mtp_acc_done
    mov ebx,1
%if MTP_K >= 2
    cmp r13d,[mtp_vtoks+8]
    jne .mtp_acc_done
    mov ebx,2
%endif
%if MTP_K >= 3
    cmp r14d,[mtp_vtoks+12]
    jne .mtp_acc_done
    mov ebx,3
%endif
.mtp_acc_done:
    inc qword [mtp_draft_rounds]
    add [mtp_draft_acc],rbx

    ; 6. Finalize GPU state at slot n_acc (0..K) via pre-baked mtp_rst_pools[n_acc]!
    cmp ebx,MTP_K
    jae .mtp_rst_go
    mov eax,[ple_prev_snap+rbx*8]
    mov [ple_prev],eax
    mov eax,[ple_prev_snap+rbx*8+4]
    mov [ple_prev+4],eax
.mtp_rst_go:
    mov rdi,[mtp_rst_pools+rbx*8]
    mov rsi,[mtp_rst_cnts+rbx*8]
    call run_static_pool

    ; 7. Advance mtp_pos by 1 + n_acc and populate verified lookahead queue!
    lea rax,[rbx+1]
    add [mtp_pos],rax
    mov dword [mtp_q_head],0
    mov [mtp_q_tail],ebx
    mov [mtp_q_in+0],r12d
    mov [mtp_q_out+0],r13d
    mov [mtp_q_in+4],r13d
    mov [mtp_q_out+4],r14d
    mov [mtp_q_in+8],r14d
    mov [mtp_q_out+8],r15d

    inc qword [position]
    mov rax,[s_mtp_R_last]
    mov [head_in],rax
    mov eax,r12d                    ; return p0!
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.mtp_single_fb:
    ; Single-token decode fallback (keeps MTP KV & s_mtp_R_last aligned!)
    push rbx
    push r12
    mov ebx,edi                     ; save tok_0
    call decode_step_and_head.single
    mov r12d,eax                    ; save next_tok
    mov [mtp_vtoks],ebx
    mov rax,[qmd_pool]
    mov [target_pool],rax
    cmp byte [mtp_has_R],0
    je .fb_first
    mov rdi,[s_mtp_R_next]
    mov rsi,[sR]
    mov edx,[hc_dim]
    call emit_vram_copy
    call flush_graph
    mov rdi,[s_mtp_R_last]
    lea rsi,[mtp_vtoks]
    mov edx,1
    mov rcx,[mtp_pos]
    xor r8d,r8d
    call mtp_run_block40
    inc qword [mtp_pos]
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[s_mtp_R_last]
    mov rsi,[s_mtp_R_next]
    mov edx,[hc_dim]
    call emit_vram_copy
    call flush_graph
    jmp .fb_done
.fb_first:
    mov rdi,[s_mtp_R_last]
    mov rsi,[sR]
    mov edx,[hc_dim]
    call emit_vram_copy
    call flush_graph
    mov rax,[position]
    dec rax
    mov [mtp_pos],rax
    mov byte [mtp_has_R],1
.fb_done:
    mov rax,[s_mtp_R_last]
    mov [head_in],rax
    mov eax,r12d
    pop r12
    pop rbx
    ret
