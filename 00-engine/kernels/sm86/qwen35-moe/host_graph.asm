%ifndef NO_P21_ROUTER_SK4
%ifndef P21_ROUTER_SK4
%define P21_ROUTER_SK4
%endif
%endif
; [GHI] Default-off P20 cuts that regressed on RTX 5090 silicon (opt-in via -DP20_*)
%ifndef P20_MOE_UNROLL
%define NO_P20_MOE_UNROLL
%endif
%ifndef P20_IMMA_64X64
%define NO_P20_IMMA_64X64
%endif
%define MAX_WIDTH 32768
%define DWY_REC_BYTES 34832           ; kernels_sm120.asm DWY_REC
%ifdef SASS_SM120
; D3: the D2 fused router (k_router_(norm_)gemv2048_rank, 257 CTAs + one-CTA rank) ran
; slower than k_router_gemv2048 + k_router_rank256 on the RTX 5090, so it is now
; opt-in with -DD2_ROUTER. -DNO_D2_ROUTER is still accepted.
%ifndef D2_ROUTER
%ifndef NO_D2_ROUTER
%define NO_D2_ROUTER
%endif
%endif
; D4: four D3 cuts measured slower on the RTX 5090 bisect of 9fe510f (X staged in SMEM
; behind BAR.SYNC, or more than 64 registers): k_gemv_q8_dp4a_k2048 (+97 us),
; k_moe_gu_shared_dp4a_smem (+88 us), k_moe_down_q5k_shared_pf (+18 us) and
; k_gemv_q8_dp4a_k4096_2w (+8 us). Each is now opt-in: -DD3_Q8_K2048, -DD3_MOE_GU_SMEM,
; -DD3_MOE_DOWN_PF, -DD3_Q8_K4096_2W. The -DNO_D3_* names are still accepted.
%ifndef D3_Q8_K2048
%ifndef NO_D3_Q8_K2048
%define NO_D3_Q8_K2048
%endif
%endif
%ifndef D3_MOE_GU_SMEM
%ifndef NO_D3_MOE_GU_SMEM
%define NO_D3_MOE_GU_SMEM
%endif
%endif
%ifndef D3_MOE_DOWN_PF
%ifndef NO_D3_MOE_DOWN_4W
%define NO_D3_MOE_DOWN_4W
%endif
%endif
%ifndef D3_Q8_K4096_2W
%ifndef NO_D3_Q8_K4096_4W
%define NO_D3_Q8_K4096_4W
%endif
%endif
; D6: four D5 cuts regressed tg128 on the RTX 5090 and the D6 baseline (434.5 tok/s)
; runs without them: k_moe_down_q5k_shared_4w, k_matvec_q6_k_q8_1_argmax46,
; k_router_norm_bf16_rank_pf and k_gemv_q8_dp4a_k4096_l1w2. Each is now opt-in:
; -DD5_MOE_DOWN_4W, -DD5_LMHEAD_46R, -DD5_ROUTER_FAST, -DD5_K4096_4W. The -DNO_D5_*
; names are still accepted.
%ifndef D5_MOE_DOWN_4W
%ifndef NO_D5_MOE_DOWN_4W
%define NO_D5_MOE_DOWN_4W
%endif
%endif
%ifndef D5_LMHEAD_46R
%ifndef NO_D5_LMHEAD_46R
%define NO_D5_LMHEAD_46R
%endif
%endif
%ifndef D5_ROUTER_FAST
%ifndef NO_D5_ROUTER_FAST
%define NO_D5_ROUTER_FAST
%endif
%endif
%ifndef D5_K4096_4W
%ifndef NO_D5_K4096_4W
%define NO_D5_K4096_4W
%endif
%endif
%endif
section .rodata
recurrent_key: db 'attention.recurrent_layers',0
one: dd 1.0
state_err: db 'Unsupported model geometry or tensor',10,0
seq_err: db 'Maximum sequence length exceeded',10,0
emb_name: db 'token_embd.weight',0
lm_name: db 'output.weight',0
final_norm_name: db 'output_norm.weight',0
%macro TABLE 1
    dq %1 %+ _f32,%1 %+ _f16,0,0,0,0,0,0,%1 %+ _q8,0,0,0
    dq %1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k
    dq 0,0,0,0,0,0,0,0,%1 %+ _iq4xs,0,0,0,0,0,0,%1 %+ _bf16
%endmacro
gemv_types: TABLE k_gemv
embed_types: TABLE k_embed
expert_gate_up_types: TABLE k_moe_expert_gate_up_swiglu
expert_down_types: TABLE k_moe_expert_down_accum
section .bss
nlayer: resq 1
nlinear: resq 1
interval: resq 1
recurrent_flags: resq 1
dim: resq 1
nhead: resq 1
nkv: resq 1
gqa_shift: resq 1
hdim: resq 1
rope_dim: resq 1
theta: resq 1
epsilon: resq 1
hkey: resq 1
hvalue: resq 1
experts: resq 1
topk: resq 1
qwidth: resq 1
kvwidth: resq 1
keywidth: resq 1
valuewidth: resq 1
convwidth: resq 1
vocab: resq 1
ffwidth: resq 1
sharedwidth: resq 1
expert_scale: resq 1
embed: resq 1
lm_head: resq 1
final_norm: resq 1
max_seq: resq 1
position: resq 1
batch: resq 1
keybuf: resb 128
layers: resq 64*40
state_ptrs: resq 64*2
ssm_bytes: resq 1
conv_bytes: resq 1
kv_bytes: resq 1
; expert placement plan (expert_place, --placement): per-layer bytes of ONE routed
; expert and the residency map (expert_slot[layer*experts + expert] = VRAM slot, -1 = CPU)
expert_bytes: resq 64
expert_slot: resd 64*512
plan_payload: resq 1
plan_expert_bytes: resq 1
plan_must_stay: resq 1
plan_kv_bytes: resq 1
plan_state_bytes: resq 1
plan_free_bytes: resq 1
plan_resident: resq 1
plan_resident_bytes: resq 1
temp: resq 1
; 20 activation buffers (CHUNK * MAX_WIDTH * 4 each)
sx: resq 1
sx_norm: resq 1
sqkv: resq 1
sz: resq 1
sa: resq 1
sb: resq 1
sconv: resq 1
sq: resq 1
sk: resq 1
sv: resq 1
sout: resq 1
snorm: resq 1
sgate: resq 1
sup: resq 1
sdn: resq 1
sroute: resq 1
ssroute: resq 1
sids: resq 1
sprob: resq 1
srouted: resq 1
s_exp_cnt: resq 1
s_exp_off: resq 1
s_sorted_tok: resq 1
s_sorted_slot: resq 1
s_sorted_prob: resq 1
s_moe_out: resq 1
route_deferred: resd 1
alignb 8
decode_q_input: resq 1
imma_input: resq 1
imma_q: resq 1
imma_sc: resq 1
logits: resq 1
state_va: resq 1
token_ids_va: resq 1
%ifdef SASS_SM120
sk_part: resq 1
sk_ctr: resq 1
bk_hist: resq 1                     ; P22: router block histogram [32, 256] u32
bk_fused: resd 1                    ; P22: this layer's router built bk_hist
delta_ws: resq 1
sab: resq 1                         ; P20: [CHUNK, 2 Hv] f32 alpha | beta GEMM output
pair_tensor: resb tensor_size       ; P20: stacked two-tensor view for emit_fast_gemv
p20_force: resb 1                   ; P20: 1 = IMMA 16x16 split-K tile, 2 = IMMA, any tile
p20_ab_fused: resb 1                ; P20: this layer's alpha | beta came from sab
%ifndef NO_P21_IMMA_MULTI
alignb 8
p21_seg: resq 6                     ; P21: up to three (tensor, Y_va) GEMM segments
p21_tile: resd 3                    ; P21: first 64-row tile of each segment
p21_nseg: resd 1
%endif
%ifdef P21_XF16
alignb 8
sx_norm_f16: resq 1                 ; P21: [CHUNK, dim] FP16 copy of the post-attention norm
rms_f16_va: resq 1                  ; P21: emit_rmsnorm's FP16 copy target (0 = none)
x_f16_ok: resb 1                    ; P21: sx_norm_f16 holds this layer's sx_norm
%endif
d2_shared_gu_done: resb 1
d2_norm_folded: resb 1
d4_norm_folded: resb 1
d4_conv_folded: resb 1
d7_gu_ranks: resb 1
d7_q8_sup: resb 1
d8_qk_fused: resb 1
alignb 8
router_bf16_base: resq 1            ; D3/D4: contiguous [nlayer * (1048576+4096)] BF16 decode router slab (separate from prefill tensor.imma!)
%endif
rope_va: resq 1
head_in: resq 1
kv_at: resq 1
rope_freq: resd 256
alignb 64
rope_host: resd CHUNK*256
%define ROPE_CACHE_N 1024
rope_cache: resd ROPE_CACHE_N*256
section .text
bad_shape:
    lea rdi,[state_err]
    jmp fatal
; Append a null-terminated string. Leave RDI on the terminating byte.
append_str:
    lodsb
    stosb
    test al,al
    jnz append_str
    dec rdi
    ret
; Read architecture-specific U32 or F32 scalar metadata, default zero.
parameter_address:
    push rdi
    lea rdi,[key_arch]
    call gg_meta
    mov rcx,[rax+4]
    lea rsi,[rax+12]
    lea rdi,[keybuf]
    rep movsb
    mov al,'.'
    stosb
    pop rsi
    call append_str
    lea rdi,[keybuf]
    jmp gg_meta
parameter:
    call parameter_address
    test rax,rax
    jz .done
    mov ecx,[rax]
    cmp ecx,4
    je .load
    cmp ecx,6
    jne bad_shape
.load:
    mov eax,[rax+4]
.done:
    ret
%macro PARAM 2
section .rodata
%%key: db %2,0
section .text
    lea rdi,[%%key]
    call parameter
    mov [%1],rax
%endmacro
%macro RANGE 3
    cmp qword [%1],%2
    jb bad_shape
    cmp qword [%1],%3
    ja bad_shape
%endmacro
%macro REQUIRED 2
    lea rdi,[%2]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [%1],rax
%endmacro
graph_init:
    PARAM nlayer,'block_count'
    PARAM interval,'full_attention_interval'
    cmp qword [interval],0
    jne .interval
    mov qword [interval],4
.interval:
    lea rdi,[recurrent_key]
    call parameter_address
    mov [recurrent_flags],rax
    test rax,rax
    jz .schedule
    cmp dword [rax],9
    jne bad_shape
    cmp dword [rax+4],7
    jne bad_shape
    mov rcx,[rax+8]
    cmp rcx,[nlayer]
    jb bad_shape
.schedule:
    PARAM dim,'embedding_length'
    PARAM nhead,'attention.head_count'
    PARAM nkv,'attention.head_count_kv'
    PARAM hdim,'attention.key_length'
    PARAM rope_dim,'rope.dimension_count'
    PARAM theta,'rope.freq_base'
    PARAM epsilon,'attention.layer_norm_rms_epsilon'
    PARAM hkey,'ssm.group_count'
    PARAM hvalue,'ssm.time_step_rank'
    PARAM experts,'expert_count'
    PARAM topk,'expert_used_count'
    PARAM expert_scale,'expert_weights_scale'
    cmp dword [expert_scale],0
    jne .scale
    mov dword [expert_scale],0x3f800000
.scale:
    cmp qword [experts],0
    jne .expert_width
    PARAM ffwidth,'feed_forward_length'
    jmp .ff_size
.expert_width:
    PARAM ffwidth,'expert_feed_forward_length'
    PARAM sharedwidth,'expert_shared_feed_forward_length'
    RANGE sharedwidth,32,MAX_WIDTH
    test byte [sharedwidth],31
    jnz bad_shape
.ff_size:
    RANGE ffwidth,32,MAX_WIDTH
    test byte [ffwidth],31
    jnz bad_shape
    PARAM temp,'ssm.state_size'
    RANGE temp,128,128
    PARAM temp,'ssm.conv_kernel'
    RANGE temp,4,4
    RANGE nlayer,1,64
    RANGE dim,32,4096
    RANGE nhead,1,64
    RANGE nkv,1,64
    RANGE hkey,1,32
    RANGE hvalue,1,64
    RANGE rope_dim,2,256
    RANGE max_seq,1,65536
    ; A VRAM-bounded run caps the context: the KV cache is the part that grows with it,
    ; and 16384 tokens of it is what the expert-sharing budget on a 12 GiB card allows.
    cmp qword [vram_mib],0
    je .max_seq_ok
    cmp qword [max_seq],16384
    jbe .max_seq_ok
    mov qword [max_seq],16384
.max_seq_ok:
    test byte [dim],31
    jnz bad_shape
    test byte [rope_dim],1
    jnz bad_shape
    RANGE experts,0,512
    RANGE topk,0,16
    mov rax,[experts]
    cmp rax,[topk]
    jb bad_shape
    test rax,rax
    jnz .has_experts
    cmp qword [topk],0
    jne bad_shape
    jmp .dense
.has_experts:
    mov rax,[topk]
    imul rax,[dim]
    cmp rax,MAX_WIDTH
    ja bad_shape
    mov rax,[topk]
    imul rax,[ffwidth]
    cmp rax,MAX_WIDTH
    ja bad_shape
    cmp qword [topk],0
    je bad_shape
.dense:
    cmp qword [hdim],128
    je .hdim
    cmp qword [hdim],256
    jne bad_shape
.hdim:
    mov rax,[hdim]
    cmp rax,[rope_dim]
    jb bad_shape
    imul rax,[nhead]
    cmp rax,MAX_WIDTH/2
    ja bad_shape
    mov [qwidth],rax
    mov rax,[hdim]
    imul rax,[nkv]
    mov [kvwidth],rax
    imul rax,[max_seq]
    shl rax,2
    mov cl,[kv_half]
    shr rax,cl
    mov [kv_bytes],rax
    mov rax,[hkey]
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    shl rax,7
    mov [keywidth],rax
    mov rcx,[hvalue]
    shl rcx,7
    mov [valuewidth],rcx
    lea rax,[rcx+rax*2]
    mov [convwidth],rax
    imul rax,12
    mov [conv_bytes],rax
    shl rcx,9
    mov [ssm_bytes],rcx
    mov rax,[nhead]
    xor edx,edx
    div qword [nkv]
    test rdx,rdx
    jnz bad_shape
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    bsf rax,rax
    mov [gqa_shift],rax
    REQUIRED embed,emb_name
    mov ecx,[rax+tensor.n]
    mov [vocab],rcx
    cmp ecx,262144
    ja bad_shape
    lea rdi,[lm_name]
    call gg_tensor
    test rax,rax
    cmovz rax,[embed]
    mov [lm_head],rax
    cmp byte [is_qwen4],0
    jne .q4_meta
    REQUIRED final_norm,final_norm_name
    jmp .meta_done
.q4_meta:
    call qwen4_init_meta
.meta_done:
%macro SHAPE 4-5 0
    mov rdi,%1
    test rdi,rdi
    jz bad_shape
    mov rax,%2
    cmp [rdi+tensor.k],eax
    jne bad_shape
    mov rax,%3
    cmp [rdi+tensor.n],eax
    jne bad_shape
    mov rax,%4
    cmp [rdi+tensor.experts],eax
    jne bad_shape
    mov eax,[rdi+tensor.type]
    %if %5
        test eax,eax
        jnz bad_shape
    %else
        cmp qword [gemv_types+rax*8],0
        je bad_shape
    %endif
%endmacro
    SHAPE [embed],[dim],[vocab],1
    SHAPE [lm_head],[dim],[vocab],1
    cmp byte [is_qwen4],0
    jne .skip_fnorm_shape
    SHAPE [final_norm],[dim],1,1,1
.skip_fnorm_shape:
    xor r12d,r12d
    lea r13,[layers]
.layer:
    lea rdi,[keybuf]
    mov dword [rdi],'blk.'
    add rdi,4
    mov eax,r12d
    cmp eax,10
    jb .digit
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.digit:
    add al,'0'
    stosb
    mov al,'.'
    stosb
    mov r14,rdi
    %assign field 0
%macro FIELD 2
    %xdefine %1 (8*field)
    %assign field field+1
section .rodata
%%name: db %2,0
section .text
    mov rdi,r14
    lea rsi,[%%name]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    mov [r13+%1],rax
%endmacro
    FIELD AN,'attn_norm.weight'
    FIELD PN,'post_attention_norm.weight'
    FIELD QKV,'attn_qkv.weight'
    FIELD Z,'attn_gate.weight'
    FIELD ALPHA,'ssm_alpha.weight'
    FIELD BETA,'ssm_beta.weight'
    FIELD CONV,'ssm_conv1d.weight'
    FIELD ACOEF,'ssm_a'
    FIELD DT,'ssm_dt.bias'
    FIELD SN,'ssm_norm.weight'
    FIELD SO,'ssm_out.weight'
    FIELD WQ,'attn_q.weight'
    FIELD WK,'attn_k.weight'
    FIELD WV,'attn_v.weight'
    FIELD WO,'attn_output.weight'
    FIELD QN,'attn_q_norm.weight'
    FIELD KN,'attn_k_norm.weight'
    FIELD DG,'ffn_gate.weight'
    FIELD DU,'ffn_up.weight'
    FIELD DDW,'ffn_down.weight'
    FIELD ROUTER,'ffn_gate_inp.weight'
    FIELD EG,'ffn_gate_exps.weight'
    FIELD EU,'ffn_up_exps.weight'
    FIELD ED,'ffn_down_exps.weight'
    FIELD SG,'ffn_gate_shexp.weight'
    FIELD SU,'ffn_up_shexp.weight'
    FIELD SD,'ffn_down_shexp.weight'
    FIELD SROUTER,'ffn_gate_inp_shexp.weight'
    %xdefine HC_AN (8*28)
    %xdefine HC_AD (8*29)
    %xdefine HC_AI (8*30)
    %xdefine HC_AU (8*31)
    %xdefine HC_FN (8*32)
    %xdefine HC_FD (8*33)
    %xdefine HC_FI (8*34)
    %xdefine HC_FU (8*35)
    cmp byte [is_qwen4],0
    je .no_q4_layer
    call qwen4_init_layer
.no_q4_layer:
    cmp r12,[nlayer]
    jae .mtp_layer_flag
    mov rcx,[recurrent_flags]
    test rcx,rcx
    jz .interval_flag
    movzx edx,byte [rcx+r12+16]
    jmp .validate_flag
.interval_flag:
    lea rax,[r12+1]
    xor edx,edx
    div qword [interval]
.validate_flag:
    test edx,edx
    setnz al
    cmp qword [r13+QKV],0
    setne cl
    cmp al,cl
    jne bad_shape
    movzx eax,al
    add [nlinear],rax
    jmp .layer_flag_ok
.mtp_layer_flag:
    cmp qword [r13+QKV],0
    jne bad_shape
.layer_flag_ok:
    cmp byte [is_qwen4],0
    jne .skip_an_pn_shape
    SHAPE [r13+AN],[dim],1,1,1
    SHAPE [r13+PN],[dim],1,1,1
.skip_an_pn_shape:
    cmp qword [r13+QKV],0
    je .full_shapes
    SHAPE [r13+QKV],[dim],[convwidth],1
    SHAPE [r13+Z],[dim],[valuewidth],1
    SHAPE [r13+ALPHA],[dim],[hvalue],1
    SHAPE [r13+BETA],[dim],[hvalue],1
    SHAPE [r13+CONV],4,[convwidth],1,1
    SHAPE [r13+ACOEF],[hvalue],1,1,1
    SHAPE [r13+DT],[hvalue],1,1,1
    SHAPE [r13+SN],128,1,1,1
    SHAPE [r13+SO],[valuewidth],[dim],1
    jmp .ff_shapes
.full_shapes:
    mov rcx,[qwidth]
    add rcx,rcx
    SHAPE [r13+WQ],[dim],rcx,1
    SHAPE [r13+WK],[dim],[kvwidth],1
    SHAPE [r13+WV],[dim],[kvwidth],1
    SHAPE [r13+WO],[qwidth],[dim],1
    SHAPE [r13+QN],[hdim],1,1,1
    SHAPE [r13+KN],[hdim],1,1,1
.ff_shapes:
    cmp qword [experts],0
    je .ff_dense
    SHAPE [r13+ROUTER],[dim],[experts],1
    SHAPE [r13+EG],[dim],[ffwidth],[experts]
    SHAPE [r13+EU],[dim],[ffwidth],[experts]
    SHAPE [r13+ED],[ffwidth],[dim],[experts]
    SHAPE [r13+SG],[dim],[sharedwidth],1
    SHAPE [r13+SU],[dim],[sharedwidth],1
    SHAPE [r13+SD],[sharedwidth],[dim],1
    SHAPE [r13+SROUTER],[dim],1,1
    jmp .checked
.ff_dense:
    SHAPE [r13+DG],[dim],[ffwidth],1
    SHAPE [r13+DU],[dim],[ffwidth],1
    SHAPE [r13+DDW],[ffwidth],[dim],1
.checked:
    add r13,320
    inc r12
    mov rax,[nlayer]
    movzx ecx,byte [mtp_ready]
    add rax,rcx
    cmp r12,rax
    jb .layer
    ret

; Allocate compact exact-sized token-major activation buffers for CHUNK=512
; (~141 MiB on 35B, ~72 MiB on 0.8B -> keeps peak VRAM < 22.2 GiB at 32K!)
; and exact per-layer persistent hybrid state.
%macro ACT_SLOT_BYTES 2
    ; Computes 256B-aligned bytes = ((CHUNK * (%2) * 4) + 255) & ~255, adds to R12
    mov rax,%2
    imul rax,CHUNK*4
    add rax,255
    and rax,~255
    mov [%1],r12
    add r12,rax
%endmacro

graph_alloc:
    push r12
    push r13
    push r14
    push r15
    ; Compute exact per-token max widths across DeltaNet, Full-Attn, and MoE
    mov r8,[convwidth]
    mov rax,[qwidth]
    add rax,rax
    cmp r8,rax
    cmovb r8,rax                    ; r8 = w_qkv = max(convwidth, 2*qwidth)
    test r8,r8
    jnz .w_qkv_ok
    mov r8d,1
.w_qkv_ok:
    mov r9,[valuewidth]
    cmp r9,[qwidth]
    cmovb r9,[qwidth]
    cmp r9,[keywidth]
    cmovb r9,[keywidth]
    cmp r9,[kvwidth]
    cmovb r9,[kvwidth]              ; r9 = w_val = max(valuewidth, qwidth, keywidth, kvwidth)
    test r9,r9
    jnz .w_val_ok
    mov r9d,1
.w_val_ok:
    mov r10,[keywidth]
    cmp r10,[kvwidth]
    cmovb r10,[kvwidth]             ; r10 = w_key = max(keywidth, kvwidth)
    test r10,r10
    jnz .w_key_ok
    mov r10d,1
.w_key_ok:
    mov r11,[topk]
    test r11,r11
    jnz .w_tk_ok
    mov r11d,1                      ; r11 = w_tk = max(topk, 1)
.w_tk_ok:
    mov rcx,[ffwidth]
    imul rcx,r11
    cmp rcx,[sharedwidth]
    cmovb rcx,[sharedwidth]
    cmp rcx,256
    jae .w_ff_ok
    mov ecx,256                     ; >= 1024B for argmax scratch in sgate
.w_ff_ok:                           ; rcx = w_ff
    mov rdx,[experts]
    cmp rdx,256
    jae .w_exp_ok
    mov edx,256                     ; rdx = w_exp = max(experts, 256)
.w_exp_ok:
    mov rsi,[hvalue]
    test rsi,rsi
    jnz .w_hv_ok
    mov esi,1                       ; rsi = w_hv = max(hvalue, 1)
.w_hv_ok:
    ; Pass 1: compute offsets relative to 0 in R12 (stored temporarily in slot vars)
    xor r12d,r12d
    ACT_SLOT_BYTES sx,[dim]
    ACT_SLOT_BYTES sx_norm,[dim]
    ACT_SLOT_BYTES sdn,[dim]
    ACT_SLOT_BYTES srouted,[dim]
    ACT_SLOT_BYTES sqkv,r8
    ACT_SLOT_BYTES sconv,r8
    ACT_SLOT_BYTES sz,r9
    ACT_SLOT_BYTES sout,r9
    ACT_SLOT_BYTES snorm,r9
    ACT_SLOT_BYTES sq,r9
    ACT_SLOT_BYTES sv,r9
    ACT_SLOT_BYTES sk,r10
    ACT_SLOT_BYTES sa,rsi
    ACT_SLOT_BYTES sb,rsi
    ACT_SLOT_BYTES sgate,rcx
    ACT_SLOT_BYTES sup,rcx
    ACT_SLOT_BYTES sroute,rdx
    ACT_SLOT_BYTES ssroute,1
    ACT_SLOT_BYTES sids,r11
    ACT_SLOT_BYTES sprob,r11
    ACT_SLOT_BYTES s_sorted_tok,r11
    ACT_SLOT_BYTES s_sorted_slot,r11
    ACT_SLOT_BYTES s_sorted_prob,r11
    ; Small fixed-size bucketing arrays (s_exp_cnt, s_exp_off: 4096 B each)
    mov [s_exp_cnt],r12
    add r12,4096
    mov [s_exp_off],r12
    add r12,10240                   ; offsets plus up to 512 four-word tile descriptors
    ; Deterministic routed MoE prefill output buffer: [CHUNK * topk * dim] f32 (only if MoE!)
    mov [s_moe_out],r12
    cmp qword [experts],0
    je .act_alloc_now
    mov rax,[dim]
    imul rax,r11
    imul rax,CHUNK*4
    add rax,255
    and rax,~255
    add r12,rax
.act_alloc_now:
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    ; Rebase all 26 activation/MoE pointers by base VA in RAX
    lea rdi,[sx]
    mov ecx,26
.rebase_act:
    add [rdi],rax
    add rdi,8
    loop .rebase_act
    pop r15
    pop r14
    pop r13
    pop r12

    cmp byte [is_qwen4],0
    je .no_q4_alloc
    call qwen4_alloc
.no_q4_alloc:
    cmp byte [use_imma],0
    je .have_imma
    mov rdi,MAX_WIDTH*CHUNK*9/8
    xor esi,esi
    call alloc_checked
    mov [imma_q],rax
    add rax,MAX_WIDTH*CHUNK
    mov [imma_sc],rax
    call prepare_imma_weights
.have_imma:
%ifdef SASS_SM120
%ifndef NO_D3_ROUTER_FP16
    call d3_prepare_router_bf16
%endif
%endif
    mov edi,4<<20
    xor esi,esi
    call alloc_checked
    mov [logits],rax
%ifdef SASS_SM120
    ; Place GPU-read state_va & token_ids_va in BAR-mapped WC VRAM (+0x100 so state_va-8 stays in page)
    mov edi,16384
    mov esi,2|16
    call alloc_checked
    add rax,0x100
    mov [state_va],rax
    add rax,0x100
    mov [token_ids_va],rax
    ; Split-K partial tiles (8 MiB = 512 x 64x64 f32 tiles) + 16 KiB zeroed arrival counters
%ifdef P22_SSM_SK4
    mov edi,16<<20                  ; P22: four splits at M = 2048
%else
    mov edi,8<<20
%endif
    xor esi,esi
    call alloc_checked
    mov [sk_part],rax
    mov edi,16384
    xor esi,esi
    call alloc_checked
    mov [sk_ctr],rax
%ifndef NO_P22_BUCKET_FUSE
    mov edi,32768
    xor esi,esi
    call alloc_checked
    mov [bk_hist],rax
%endif
%ifndef NO_P20_AB_FUSE
    imul rdi,[hvalue],CHUNK*8
    test rdi,rdi
    jz .no_sab
    xor esi,esi
    call alloc_checked
    mov [sab],rax
.no_sab:
%endif
%ifdef P21_XF16
    cmp qword [experts],0
    je .no_xf16
    imul rdi,[dim],CHUNK*2
    xor esi,esi
    call alloc_checked
    mov [sx_norm_f16],rax
.no_xf16:
%endif
    ; Zero 16 KiB sk_ctr in VRAM once via stage + gpu_dma_copy (ATOMG.INC auto-wraps to 0)
    mov rdi,[stage]
    xor eax,eax
    mov ecx,16384/8
    rep stosq
    sfence
    mov rdi,[sk_ctr]
    mov rsi,[stage]
    mov edx,16384
    call gpu_dma_copy
%ifndef NO_P22_BUCKET_FUSE
    ; P22: bk_hist starts zero; k_moe_bucket_fast_p2z zeroes it behind each use.
    mov rdi,[bk_hist]
    mov rsi,[stage]
    mov edx,16384
    call gpu_dma_copy
    mov rdi,[bk_hist]
    add rdi,16384
    mov rsi,[stage]
    mov edx,16384
    call gpu_dma_copy
%endif
%ifndef NO_P20_ROUTER_F16
    cmp qword [experts],0
    je .no_router_f16
    call router_f16_weights
.no_router_f16:
%endif
%ifndef NO_DELTA_WY
    ; Chunkwise WY DeltaNet workspace: log2 g [CHUNK x Hv] f32, then Hv x CHUNK/32
    ; chunk records (17.9 MB at Hv = 32). A failed allocation leaves delta_ws = 0
    ; and the layers on k_delta128_prefill_c2.
    cmp qword [nlayer],0
    je .no_delta_ws
    imul rdi,[hvalue],CHUNK*4+(CHUNK/32)*DWY_REC_BYTES
    xor esi,esi
    call gpu_alloc
    mov [delta_ws],rax
.no_delta_ws:
%endif
%else
    mov rax,[ctrl]
    add rax,0x3000
    mov [state_va],rax
    add rax,0x100
    mov [token_ids_va],rax
%endif
    mov edi,CHUNK*1024
    mov esi,2|16                    ; BAR-mapped WC VRAM for fast GPU RoPE reads + NT burst writes
    call alloc_checked
    mov [rope_va],rax
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    mov rdi,[kv_bytes]
    mov r15,rdi
    cmp qword [r13+QKV],0
    je .alloc
    mov rdi,[conv_bytes]
    mov r15,[ssm_bytes]
.alloc:
    xor esi,esi
    call alloc_checked
    mov [r14],rax
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov [r14+8],rax
    inc r12
    add r13,320
    add r14,16
    mov rax,[nlayer]
    movzx ecx,byte [mtp_ready]
    add rax,rcx
    cmp r12,rax
    jb .layer
    ; Cache inverse frequencies for partial RoPE.
    xor ecx,ecx
.freq:
    cvtsi2ss xmm0,ecx
    addss xmm0,xmm0
    cvtsi2ss xmm1,qword [rope_dim]
    divss xmm0,xmm1
    movss [temp],xmm0
    fld dword [temp]
    fchs
    fld dword [theta]
    fyl2x
    fld st0
    frndint
    fxch st1
    fsub st0,st1
    f2xm1
    fld1
    faddp
    fscale
    fstp st1
    fstp dword [rope_freq+rcx*4]
    inc ecx
    lea eax,[rcx*2]
    cmp rax,[rope_dim]
    jb .freq
    call precompute_rope_cache
    call clear_state
    ; Build the persistent graph for the initial context length.
    jmp build_decode_graph
; ============================================================================
; expert_place() - VRAM budget and routed-expert residency plan, host side only.
; Runs after graph_init() when --placement is given, before any GPU call.
;
; Fill order (llm.asm-Tools/improvement-simonx200-expert-sharing-cpu-3080ti-10G/PLAN.md):
;   1. everything that is not a routed expert (attention, hyper-connections, PLE
;      heads, norms, embeddings, lm_head, shared expert, router) stays resident,
;   2. the KV cache (kv_bytes twice per full-attention layer, width from kv_half)
;      and the persistent DeltaNet state,
;   3. activations + fixed pools as --overhead (M2.3 replaces that constant with
;      the allocator's running total in host_device.asm::alloc_checked),
;   4. what is left goes to whole routed experts, a uniform random subset per
;      layer (LCG + multiply-shift), repeatable with --expert-seed.
; An expert that is not chosen stays in the host mapping of the GGUF and is
; computed on the CPU (moe_cpu.asm, M6). Never overshoots: each layer's room is
; divided by that layer's own per-expert size.
; ============================================================================
section .rodata
place_hdr:        db 'expert placement (--vram in MiB, sizes in MiB):',10,0
place_budget:     db '  vram budget      : ',0
place_payload:    db '  trunk payload    : ',0
place_experts:    db '  routed experts   : ',0
place_must:       db '  must stay in VRAM: ',0
place_kv:         db '  kv cache         : ',0
place_state:      db '  deltanet state   : ',0
place_overhead:   db '  act+fixed pools  : ',0
place_room:       db '  room for experts : ',0
place_resident:   db '  resident experts : ',0
place_of:         db ' of ',0
place_cpu:        db '  cpu traffic/tok  : ',0
place_kv_unit:    db '  kv/conv/ssm B    : ',0
place_slash:      db ' / ',0
place_too_small:  db '  NOT ENOUGH VRAM for the weights that must stay resident',10,0
place_mib_nl:     db ' MiB',10,0
place_nl:         db 10,0
section .text
; expert_row_bytes(rdi = tensor*) -> rax = bytes of ONE expert (row * n), 0 if rdi = 0
expert_row_bytes:
    xor eax,eax
    test rdi,rdi
    jz .erb_ret
    mov rax,[rdi+tensor.row]
    mov ecx,[rdi+tensor.n]
    imul rax,rcx
.erb_ret:
    ret

; place_mib(rdi = label, rsi = bytes) - print "label N MiB\n"
place_mib:
    sub rsp,16
    mov [rsp],rsi
    mov [rsp+8],rdi
    call sys_write_str              ; label
    mov rdi,[rsp]
    shr rdi,20
    call sys_print_u64              ; value in MiB
    lea rdi,[place_mib_nl]
    call sys_write_str              ; " MiB\n"
    add rsp,16
    ret

expert_place:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    ; --- payload, and the routed-expert share of it ------------------------
    xor r12,r12
    lea r13,[tensor_index]
    mov r14,[tensor_count]
.payload:
    add r12,[r13+tensor.bytes]
    add r13,tensor_size
    dec r14
    jnz .payload
    mov [plan_payload],r12
    xor r13d,r13d                   ; layer
    lea r14,[expert_bytes]
    lea rbx,[layers]
    xor r15,r15                     ; expert bytes over all layers
.scan:
    xor r10d,r10d
    mov rdi,[rbx+EG]
    test rdi,rdi
    jz .scan_store                  ; dense layer: no routed experts
    call expert_row_bytes
    mov r10,rax
    mov rdi,[rbx+EU]
    call expert_row_bytes
    test rax,rax
    jz bad_shape
    add r10,rax
    mov rdi,[rbx+ED]
    call expert_row_bytes
    test rax,rax
    jz bad_shape
    add r10,rax
    mov eax,[rdi+tensor.experts]
    cmp rax,[experts]
    jne bad_shape
.scan_store:
    mov [r14],r10
    mov rax,[experts]
    imul rax,r10                    ; this layer's routed-expert bytes
    add r15,rax
    add r14,8
    add rbx,320
    inc r13
    mov rax,[nlayer]
    movzx ecx,byte [mtp_ready]
    add rax,rcx
    cmp r13,rax
    jb .scan
    mov [plan_expert_bytes],r15
    ; --- budget: everything but the experts, in fill order -----------------
    mov r15,[vram_mib]
    shl r15,20
    mov rax,[plan_payload]
    sub rax,[plan_expert_bytes]
    mov [plan_must_stay],rax
    sub r15,rax
    mov rdx,[kv_bytes]
    add rdx,rdx                     ; K and V
    mov rcx,[nlayer]
    sub rcx,[nlinear]               ; full-attention layers of the trunk
    movzx eax,byte [mtp_ready]
    add rcx,rax                     ; ... plus the MTP block when it runs
    imul rdx,rcx
    mov [plan_kv_bytes],rdx
    sub r15,rdx
    mov rdx,[conv_bytes]
    add rdx,[ssm_bytes]
    imul rdx,[nlinear]
    mov [plan_state_bytes],rdx
    sub r15,rdx
    mov rdx,[overhead_mib]
    shl rdx,20
    sub r15,rdx
    test r15,r15
    jns .room_ok
    lea rdi,[place_too_small]
    call sys_write_str
    xor r15d,r15d
.room_ok:
    mov [plan_free_bytes],r15
    ; --- residency map: -1 = stays in RAM and runs on the CPU --------------
    mov rax,[experts]
    mov rcx,[nlayer]
    movzx edx,byte [mtp_ready]
    add rcx,rdx
    imul rcx,rax
    lea rdi,[expert_slot]
    mov eax,-1
    rep stosd
    lea r14,[expert_bytes]
    lea rbx,[expert_slot]
    xor r12d,r12d                   ; resident experts, all layers
    xor ebp,ebp                     ; layer
    mov r13,[expert_seed]
    test r13,r13
    jnz .lcg_ready
    mov r13,0x9e3779b97f4a7c15      ; default LCG state
.lcg_ready:
    test r15,r15
    jle .pick_end                   ; nothing fits: every expert stays on the CPU
    mov r10,[experts]
    shl r10,2                       ; slot-array bytes per layer
.pick_layer:
    mov rdi,[r14]                   ; one expert of this layer, bytes
    test rdi,rdi
    jz .pick_next
    mov rax,r15
    xor edx,edx
    div rdi
    cmp rax,[experts]
    cmova rax,[experts]
    mov r11,rax                     ; how many still fit in this layer
    test r11,r11
    jz .pick_next
    xor r9d,r9d                     ; expert index
    xor r8d,r8d                     ; slots handed out in this layer
.pick:
    mov rax,r13
    mov rcx,6364136223846793005
    imul rax,rcx
    mov rcx,1442695040888963407
    add rax,rcx
    mov r13,rax                     ; LCG step (PCG's constants, 64-bit)
    mov rax,r13
    mov rcx,[experts]
    sub rcx,r9                      ; experts of this layer not looked at yet
    mul rcx                         ; rdx = floor(rand * remaining / 2^64)
    cmp rdx,r11
    jae .pick_skip                  ; uniform subset: reject
    mov [rbx+r9*4],r8d              ; this expert is resident in slot r8
    inc r8
    dec r11
    inc r12
    sub r15,rdi                     ; pay for it
.pick_skip:
    inc r9
    test r11,r11
    jz .pick_next
    cmp r9,[experts]
    jb .pick
.pick_next:
    add r14,8
    add rbx,r10
    inc rbp
    mov rax,[nlayer]
    movzx ecx,byte [mtp_ready]
    add rax,rcx
    cmp rbp,rax
    jb .pick_layer
.pick_end:
    mov [plan_resident],r12
    mov r12,[plan_free_bytes]
    sub r12,r15                     ; bytes spent on resident experts
    mov [plan_resident_bytes],r12
    ; --- report ------------------------------------------------------------
    lea rdi,[place_hdr]
    call sys_write_str
    lea rdi,[place_budget]
    mov rsi,[vram_mib]
    shl rsi,20
    call place_mib
    lea rdi,[place_payload]
    mov rsi,[plan_payload]
    call place_mib
    lea rdi,[place_experts]
    mov rsi,[plan_expert_bytes]
    call place_mib
    lea rdi,[place_must]
    mov rsi,[plan_must_stay]
    call place_mib
    lea rdi,[place_kv]
    mov rsi,[plan_kv_bytes]
    call place_mib
    lea rdi,[place_state]
    mov rsi,[plan_state_bytes]
    call place_mib
    lea rdi,[place_overhead]
    mov rsi,[overhead_mib]
    shl rsi,20
    call place_mib
    lea rdi,[place_room]
    mov rsi,[plan_free_bytes]
    call place_mib
    lea rdi,[place_resident]
    call sys_write_str
    mov rdi,[plan_resident]
    call sys_print_u64
    lea rdi,[place_of]
    call sys_write_str
    mov rax,[experts]
    mov rcx,[nlayer]
    movzx edx,byte [mtp_ready]
    add rcx,rdx
    imul rax,rcx
    mov rdi,rax
    call sys_print_u64
    lea rdi,[place_nl]
    call sys_write_str
    ; the per-layer sizes graph_alloc() really reserves: kv / conv / ssm bytes / nlinear
    lea rdi,[place_kv_unit]
    call sys_write_str
    mov rdi,[kv_bytes]
    call sys_print_u64
    lea rdi,[place_slash]
    call sys_write_str
    mov rdi,[conv_bytes]
    call sys_print_u64
    lea rdi,[place_slash]
    call sys_write_str
    mov rdi,[ssm_bytes]
    call sys_print_u64
    lea rdi,[place_slash]
    call sys_write_str
    mov rdi,[nlinear]
    call sys_print_u64
    lea rdi,[place_nl]
    call sys_write_str
    ; expected traffic on the CPU: the non-resident expert bytes, topk of `experts`
    mov rsi,[plan_expert_bytes]
    sub rsi,[plan_resident_bytes]
    imul rsi,[topk]
    mov rax,rsi
    xor edx,edx
    div qword [experts]
    mov rsi,rax
    lea rdi,[place_cpu]
    call place_mib
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret



clear_state:
    mov qword [position],0
    mov rdi,[stage]
    xor eax,eax
    mov rcx,[ssm_bytes]
    cmp rcx,[conv_bytes]
    cmovb rcx,[conv_bytes]
    shr rcx,3
    rep stosq
    sfence
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.zero:
    cmp qword [r13+QKV],0
    je .skip
    mov rdi,[r14]
    mov rsi,[stage]
    mov rdx,[conv_bytes]
    call gpu_dma_copy
    mov rdi,[r14+8]
    mov rsi,[stage]
    mov rdx,[ssm_bytes]
    call gpu_dma_copy
.skip:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .zero
    cmp byte [is_qwen4],0
    je .clear_done
    call qwen4_clear_state
.clear_done:
    ret

%macro Q8_DECODE_WEIGHT 2
    mov %1,[%2+tensor.offset]
    add %1,[weights]
    cmp qword [%2+tensor.imma],0
    cmovne %1,[%2+tensor.imma]
%endmacro

; --- Graph Construction Helpers ---
%macro ARG 2
    mov rax,%2
    mov [args+8*%1],rax
%endmacro
%macro ARG32_AT 2
    mov eax,%2
    mov [args+%1],eax
%endmacro
%macro ARG64_AT 2
    mov rax,%2
    mov [args+%1],rax
%endmacro
%macro WEIGHT_VA 2
    mov rax,%2
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+%1],rax
%endmacro
%macro WEIGHT 2
    mov rax,%2
    test rax,rax
    jz bad_shape
    cmp dword [rax+tensor.type],0
    jne bad_shape
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+8*%1],rax
%endmacro
%macro OP 2
    mov edi,%1
    mov rsi,%2
    call launch
%endmacro
%macro OP_EX 5
    ; %1=sym, %2=grid_x, %3=block_x, %4=regs, %5=shmem
    mov dword [k_block_x],%3
    mov dword [k_regs],%4
    mov dword [k_shmem],%5
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,%1
    mov rsi,%2
    call launch_ex
%endmacro

; D8 Cut 1 (-DNO_D8_ROUTER_FAST): the rank-free BF16 router with the post-attention norm
; runs as k_router_norm_bf16_c130 (CTA 129 publishes sx_norm). RSI = 129 on entry.
%macro D8_ROUTER_NORM 0
%ifdef SASS_SM120
%ifndef NO_D8_ROUTER_FAST
    mov esi,130
    OP_EX k_router_norm_bf16_c130,rsi,256,58,1024
%else
    OP_EX k_router_norm_bf16,rsi,256,58,1024
%endif
%else
    OP_EX k_router_norm_bf16,rsi,256,58,1024
%endif
%endmacro

; Legacy fallback GEMV macro (used for cold synthetic formats like F16 MoE)
%macro GEMV 3-7 1,1,0,gemv_types
    mov rdx,%1
    test rdx,rdx
    jz bad_shape
    ARG 0,[rdx+tensor.offset]
    mov rax,[weights]
    add [args],rax
    ARG 1,%2
    ARG 2,%3
    ARG 3,[sids]
    mov eax,[rdx+tensor.k]
    mov [args+32],rax
    mov rcx,[rdx+tensor.row]
    mov [args+40],rcx
    mov esi,[rdx+tensor.n]
    mov [args+48],rsi
    ARG 7,%4
    %ifnidn %7,expert_down_types
        mov [grid_z],eax
    %endif
    ARG 8,%5
    ARG 9,%6
    mov ecx,[rdx+tensor.type]
    mov edi,[%7+rcx*8]
    test edi,edi
    jz bad_shape
    call launch
    mov dword [grid_z],1
%endmacro

%macro VECTOR 6
    ARG 0,%2
    ARG 1,%3
    ARG 2,%4
    ARG 3,%5
    ARG 4,%6
    mov rsi,[args+24]
    add rsi,31
    shr rsi,5
    OP %1,rsi
%endmacro

; Vectorized RMSNorm using k_rmsnorm_256 (works for any dim % 4 == 0, any batch!)
; RDI=x_va, RSI=w_tensor, RDX=y_va, RCX=batch
emit_rmsnorm:
    mov qword [imma_input],0
    mov qword [decode_q_input],0
%ifdef SASS_SM120
%ifdef P21_XF16
    mov byte [x_f16_ok],0
%endif
%endif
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
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp ecx,1
    jne .float
    cmp byte [use_imma],0
    je .float
    cmp dword [dim],2048
    je .packed
    cmp dword [dim],1024
    jne .float
.packed:
    ; The decode quantizer and normalized FP32 view share the same reduction.
    mov [decode_q_input],rdx
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
%ifdef SASS_SM120
%ifndef NO_D7_NORM_L2EL
    ; D7 Cut 3b: dim == 2048: sx read, sx_norm and its Q8_1 copy written L2::evict_last.
    cmp dword [dim],2048
    jne .packed_plain
    OP_EX k_norm_quant256_l2el,1,256,46,1024
    ret
.packed_plain:
%endif
%endif
    OP_EX k_norm_quant256,1,256,56,1024
    ret
.float:
%ifdef SASS_SM120
%ifndef NO_P20_RMS_QUANT
    ; Prefill at dim 2048: the norm also writes the Q8_0 IMMA input, so the GEMMs
    ; that read y find imma_input == y and skip k_quant_q8_batch.
    cmp ecx,16
    jb .float_plain
    cmp byte [use_imma],0
    je .float_plain
    cmp dword [dim],2048
    jne .float_plain
    mov [imma_input],rdx
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x38],rax
    lea rsi,[rcx+127]
    and rsi,-128
%ifdef P21_XF16
    ; P21: the norm also writes the FP16 copy when the caller asked for one.
    mov rax,[rms_f16_va]
    mov [args+0x40],rax
    test rax,rax
    setnz byte [x_f16_ok]
    OP_EX k_rmsnorm_quant_q8_batch,rsi,256,58,1024
%else
    OP_EX k_rmsnorm_quant_q8_batch,rsi,256,52,1024
%endif
    mov eax,[batch]
    mov [grid_y],eax
    ret
.float_plain:
%endif
%endif
    OP_EX k_rmsnorm_256,rcx,256,48,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; Vectorized residual add: dst = a + b for total_elems floats (multiple of 4)
; RDI=a_va, RSI=b_va, RDX=dst_va, RCX=total_elems
emit_vec_add:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    mov [args+0x18],ecx
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rcx+511]
    shr rsi,9
    OP_EX k_vec_add_128,rsi,128,24,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

%ifdef SASS_SM120
%ifndef NO_P22_BUCKET_FUSE
; p22_bk_fused_ok: EAX = 1 when layer R13's MoE at [batch] tokens takes the grouped
; HMMA path and the fast bucketing with at most 32 blocks (the 32 KiB bk_hist):
; the conditions .moe_gu and the SM120 bucketing test, in the same order.
p22_bk_fused_ok:
    push rbx
    push rcx
    push rdx
    xor eax,eax
    cmp qword [batch],16
    jb .no
    cmp qword [experts],256
    ja .no
    cmp qword [topk],1
    jb .no
    cmp qword [topk],32
    ja .no
    test dword [ffwidth],255
    jnz .no
    test dword [dim],255
    jnz .no
    mov rbx,[r13+EG]
    mov rcx,[r13+EU]
    mov edx,[rbx+tensor.type]
    cmp edx,[rcx+tensor.type]
    jne .no
    cmp edx,12
    je .gu_ok
    cmp edx,13
    je .gu_ok
    cmp edx,23
    jne .no
.gu_ok:
    mov rcx,[r13+ED]
    cmp dword [rcx+tensor.type],13
    je .dn_ok
    cmp dword [rcx+tensor.type],12
    jne .no
.dn_ok:
    mov rdx,[batch]
    imul rdx,[topk]
    cmp rdx,32*128
    ja .no
    mov eax,1
.no:
    pop rdx
    pop rcx
    pop rbx
    ret
%endif
%ifndef NO_IMMA_SK
; EAX = 1 when tensor RBX's Q8_0 IMMA GEMM at [batch] tokens may split K in two on
; k_gemm_imma_64x128_sk_q8_0: M % 64 == 0, M <= 2048 (P = 2 x 512 x M f32 fills
; the 8 MiB sk_part at most), K % 256 == 0 and the doubled 64x128 grid fits one
; wave (two 256-thread CTAs per SM on 170 SMs). Every other register is kept.
imma_sk_ok:
    push rcx
    push rdx
    xor eax,eax
    cmp qword [sk_part],0
    je .no
    mov ecx,[rbx+tensor.n]
    test ecx,63
    jnz .no
    cmp ecx,2048
    ja .no
    test dword [rbx+tensor.k],255
    jnz .no
    shr ecx,6
    mov edx,[batch]
    add edx,127
    shr edx,7
    imul ecx,edx
    cmp ecx,170
    ja .no
    mov eax,1
.no:
    pop rdx
    pop rcx
    ret
%endif
%endif

%ifdef SASS_SM120
%define AB_IMMA  (8*36)             ; P20 stacked ssm_alpha | ssm_beta planar Q8 view
%define SGU_IMMA (8*37)             ; P20 stacked ffn_gate_shexp | ffn_up_shexp view

; P20_PAIR_OK: R13 layer, [rsp+16] first field, [rsp+8] second field -> RAX, RBX
; the two tensors; ZF set when they cannot share a stacked planar view.
%macro P20_PAIR_OK 0
    mov rcx,[rsp+16]
    mov rax,[r13+rcx]
    mov rcx,[rsp+8]
    mov rbx,[r13+rcx]
    test rax,rax
    jz %%no
    test rbx,rbx
    jz %%no
    cmp qword [rax+tensor.imma],0
    je %%no
    cmp qword [rbx+tensor.imma],0
    je %%no
    mov ecx,[rax+tensor.k]
    cmp ecx,[rbx+tensor.k]
    jne %%no
    mov rcx,[rax+tensor.row]
    cmp rcx,[rbx+tensor.row]
    jne %%no
    or ecx,1
    jmp %%end
%%no:
    xor ecx,ecx
%%end:
%endmacro

; pair_imma_weights: ESI, EDX = layer fields of two Q8_0 tensors with planar views,
; ECX = layer slot. For every layer where both have the same K and row, builds one
; planar view of the first's rows followed by the second's and stores it in the slot.
pair_imma_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rsi
    push rdx
    push rcx
    xor r15d,r15d
    xor r12d,r12d
    lea r13,[layers]
.sz:
    cmp r12,[nlayer]
    jae .alloc
    P20_PAIR_OK
    jz .sz_next
    add r15,[rax+tensor.bytes]
    add r15,[rbx+tensor.bytes]
.sz_next:
    add r13,320
    inc r12
    jmp .sz
.alloc:
    test r15,r15
    jz .done
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov r14,rax
    xor r12d,r12d
    lea r13,[layers]
.pk:
    cmp r12,[nlayer]
    jae .done
    P20_PAIR_OK
    jz .pk_next
    mov rcx,[rsp]
    mov [r13+rcx],r14
    mov r15,rbx
    mov rbx,rax
    call .planar
    mov rbx,r15
    call .planar
.pk_next:
    add r13,320
    inc r12
    jmp .pk
.done:
    pop rcx
    pop rdx
    pop rsi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.planar:                            ; tensor RBX -> planar rows at R14, R14 advances
    mov [args+0x00],r14
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    ARG32_AT 0x10,[rbx+tensor.k]
    ARG32_AT 0x14,[rbx+tensor.row]
    mov eax,[rbx+tensor.n]
    mov [grid_y],eax
    mov dword [grid_z],1
    add r14,[rbx+tensor.bytes]
    mov esi,[rbx+tensor.k]
    shr esi,8
    OP_EX k_q8_planar,rsi,256,32,1024
    ret

%ifndef NO_P20_ROUTER_F16
; P20_F16W: an F32 tensor with an FP16 copy (tensor.imma, router_f16_weights) runs
; the split-K HMMA on the copy: same Y, half the weight bytes.
%macro P20_F16W 0
    mov rdx,[rbx+tensor.imma]
    test rdx,rdx
    jz %%keep
    mov [args+0x08],rdx             ; W_va: FP16 rows
    mov edx,[rbx+tensor.k]
    add edx,edx
    mov [args+0x28],edx             ; W_row_stride = 2 K
    mov edi,k_gemm_f16w_hmma_sk
%ifndef NO_P21_ROUTER_F16X
    ; P21: X = sx_norm with its FP16 copy current -> read the copy.
    cmp byte [x_f16_ok],0
    je %%keep
    cmp r12,[sx_norm]
    jne %%keep
    mov rdx,[sx_norm_f16]
    mov [args+0x10],rdx
    mov edi,k_gemm_f16wx_hmma_sk
%endif
%%keep:
%endmacro

; router_f16_weights: an FP16 copy (round to nearest even, as the HMMA kernels'
; F2FP) of each layer's F32 ffn_gate_inp.weight with M % 64 == 0, K % 256 == 0 and
; dense rows, in tensor.imma, which F32 tensors do not otherwise use.
router_f16_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d
    xor r12d,r12d
    lea r13,[layers]
.sz:
    cmp r12,[nlayer]
    jae .alloc
    call .ok
    jz .sz_next
    mov eax,[rbx+tensor.n]
    imul eax,[rbx+tensor.k]
    lea r15,[r15+rax*2]
.sz_next:
    add r13,320
    inc r12
    jmp .sz
.alloc:
    test r15,r15
    jz .done
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov r14,rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
    lea r13,[layers]
.cv:
    cmp r12,[nlayer]
    jae .flush
    call .ok
    jz .cv_next
    mov [rbx+tensor.imma],r14
    mov [args+0x00],r14
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    mov eax,[rbx+tensor.n]
    imul eax,[rbx+tensor.k]
    mov [args+0x10],eax
    lea r14,[r14+rax*2]
    lea esi,[eax+2047]
    shr esi,11
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_f32_to_f16,rsi,256,32,1024
.cv_next:
    add r13,320
    inc r12
    jmp .cv
.flush:
    call flush_graph
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.ok:                                ; RBX = layer R13's router; ZF set when not converted
    mov rbx,[r13+ROUTER]
    test rbx,rbx
    jz .ok_no
    cmp dword [rbx+tensor.type],0
    jne .ok_no
    cmp qword [rbx+tensor.imma],0
    jne .ok_no
    test dword [rbx+tensor.n],63
    jnz .ok_no
    mov eax,[rbx+tensor.k]
    test eax,255
    jnz .ok_no
    shl eax,2
    cmp [rbx+tensor.row],rax
    jne .ok_no
    or eax,1
    ret
.ok_no:
    xor eax,eax
    ret
%endif

; p20_pair_gemm: RSI = first tensor of a stacked pair whose view is RAX, ECX = M,
; RDX = Y. One Q8_0 IMMA GEMM of sx_norm on the 16x16 split-K tile (M = 2 Hv).
; p20_pair_gemm_force: the same with [p20_force] already set by the caller.
p20_pair_gemm:
    mov byte [p20_force],1
p20_pair_gemm_force:
    push rdx
    push rcx
    push rax
    lea rdi,[pair_tensor]
    mov ecx,tensor_size
    rep movsb
    pop rax
    pop rcx
    mov [pair_tensor+tensor.imma],rax
    mov [pair_tensor+tensor.n],ecx
    pop rdx
    lea rdi,[pair_tensor]
    mov rsi,[sx_norm]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov byte [p20_force],0
    ret

%ifndef NO_P21_IMMA_MULTI
; p21_imma_multi: ECX = segment count (2 or 3) in p21_seg as (tensor, Y_va) pairs.
; One k_gemm_imma_64x128_multi_q8_0 launch of their Q8_0 GEMMs on sx_norm when each
; would take the 64x128 IMMA tile on its own path: planar Q8_0 copy, M % 64 == 0,
; one K (= dim, % 256 == 0, <= MAX_WIDTH) and row stride, batch > 192. EAX = 1 when
; it launched (p21_nseg = ECX), else 0 with nothing emitted. RBX, R12..R15 kept.
p21_imma_multi:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [p21_nseg],ecx
    cmp byte [use_imma],0
    je .fail
    cmp qword [batch],192
    jbe .fail
    mov r15d,ecx
    mov rbx,[p21_seg]
    mov r12d,[rbx+tensor.k]
    cmp r12d,[dim]
    jne .fail
    test r12d,255
    jnz .fail
    cmp r12d,MAX_WIDTH
    ja .fail
    mov r13,[rbx+tensor.row]
    xor r14d,r14d                   ; tiles before this segment
    lea rdx,[p21_seg]
    xor ecx,ecx
.chk:
    mov rbx,[rdx]
    cmp dword [rbx+tensor.type],8
    jne .fail
    cmp qword [rbx+tensor.imma],0
    je .fail
    cmp [rbx+tensor.k],r12d
    jne .fail
    cmp [rbx+tensor.row],r13
    jne .fail
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .fail
    mov [p21_tile+rcx*4],r14d
    shr eax,6
    add r14d,eax
    add rdx,16
    inc ecx
    cmp ecx,r15d
    jb .chk
    ; X: the packed Q8_0 sx_norm (the fused norm usually wrote it already)
    mov rax,[sx_norm]
    cmp rax,[imma_input]
    je .quantized
    mov [imma_input],rax
    mov [args+0x10],rax             ; before ARG64_AT, which overwrites RAX
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x18],rax
    mov [args+0x20],r12d
    mov esi,[batch]
    add esi,127
    and esi,-128
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_quant_q8_batch,rsi,256,32,1024
.quantized:
    mov rbx,[p21_seg]
    mov rax,[p21_seg+0x08]
    mov [args+0x00],rax             ; Y0
    mov rax,[rbx+tensor.imma]
    mov [args+0x08],rax             ; W0
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x18,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x20],rax
    mov eax,[rbx+tensor.n]
    mov [args+0x28],eax             ; M0
    mov [args+0x2c],r12d            ; K
    mov [args+0x30],r13d            ; W row stride
    mov dword [args+0x34],0         ; no residual add
    mov eax,[p21_tile+4]
    mov [args+0x38],eax             ; t1
    mov eax,r14d
    cmp r15d,3
    jb .t2
    mov eax,[p21_tile+8]
.t2:
    mov [args+0x3c],eax             ; t2 (the tile count with two segments)
    mov rbx,[p21_seg+0x10]
    mov rax,[p21_seg+0x18]
    mov [args+0x40],rax             ; Y1
    mov rax,[rbx+tensor.imma]
    mov [args+0x48],rax             ; W1
    mov eax,[rbx+tensor.n]
    mov [args+0x50],eax             ; M1
    cmp r15d,3
    jb .launch
    mov rbx,[p21_seg+0x20]
    mov rax,[p21_seg+0x28]
    mov [args+0x58],rax             ; Y2
    mov rax,[rbx+tensor.imma]
    mov [args+0x60],rax             ; W2
    mov eax,[rbx+tensor.n]
    mov [args+0x68],eax             ; M2
.launch:
    mov [grid_y],r14d
    mov dword [grid_z],1
    mov dword [k_block_x],256
    mov dword [k_regs],126          ; max R125 -> 126+2=128 (2 CTAs/SM)
    mov dword [k_shmem],0x7800
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],8192
    mov esi,[batch]
    add esi,127
    shr esi,7
    mov edi,k_gemm_imma_64x128_multi_q8_0
    call launch_ex
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif

; p20_ab_fuse_ok: RAX = layer R13's stacked alpha | beta view when this chunk takes
; the WY DeltaNet path (the gates kernel that reads sab), else 0.
p20_ab_fuse_ok:
    xor eax,eax
%ifndef NO_DELTA_WY
    cmp byte [is_qwen4],0
    jne .no
    cmp byte [mtp_verify_snap],0
    jne .no
    cmp byte [use_imma],0
    je .no
    cmp qword [sab],0
    je .no
    cmp qword [delta_ws],0
    je .no
    cmp qword [batch],64
    jb .no
    test dword [batch],31
    jnz .no
    test dword [valuewidth],31
    jnz .no
    mov rcx,[hvalue]
    lea rdx,[rcx-1]
    test rcx,rdx
    jnz .no
    test ecx,7                      ; 2 Hv % 16 == 0
    jnz .no
    cmp ecx,256                     ; 2 Hv <= 512 (16x16 tile)
    ja .no
    mov rdx,[r13+ALPHA]
    cmp [rdx+tensor.n],ecx
    jne .no
    mov rdx,[r13+BETA]
    cmp [rdx+tensor.n],ecx
    jne .no
    mov rax,[r13+AB_IMMA]
%endif
.no:
    ret

; p20_sgu_ok: RAX = layer R13's stacked shared Gate | Up view when the shared down
; projection (flags 3) will take the split-K IMMA GEMM, which reads only the packed
; Q8_0 input, else 0. Mirrors emit_fast_gemv's .try_q8 conditions for it.
p20_sgu_ok:
    xor eax,eax
%ifndef NO_IMMA_SK
    push rbx
    cmp byte [use_imma],0
    je .no
    cmp qword [batch],64
    jb .no
    mov rcx,[sharedwidth]
    test ecx,255
    jnz .no
    add rcx,rcx
    mov rdx,[ffwidth]
    imul rdx,[topk]
    cmp rcx,rdx                     ; [B, Gate | Up] fits sup
    ja .no
    mov rbx,[r13+SD]
    test rbx,rbx
    jz .no
    cmp dword [rbx+tensor.type],8
    jne .no
    cmp qword [rbx+tensor.imma],0
    je .no
    test dword [rbx+tensor.n],63
    jnz .no
    mov ecx,[rbx+tensor.k]
    test ecx,255
    jnz .no
    cmp ecx,MAX_WIDTH
    ja .no
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,7
    jnz .no
    call imma_sk_ok
    test eax,eax
    mov eax,0
    jz .no
    mov rax,[r13+SGU_IMMA]
.no:
    pop rbx
%endif
    ret
%endif

; Fast single-matrix GEMV dispatcher:
;   RDI = tensor ptr, RSI = x_va, RDX = y_va, ECX = flags (bit0=add_res, bit1=mul_sig),
;   R8  = scale_va (for bit1), R9D = prefer_4w (1 = use 4w when K>=1024 & Q8_0)
; Uses turbo 128-thread Zero-I2FP kernels for Q8_0, Q4_K, Q6_K, F32; fallback otherwise.
emit_fast_gemv:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                     ; tensor
    mov r12,rsi                     ; x_va
    mov r13,rdx                     ; y_va
    mov r14d,ecx                    ; flags
    mov r15,r8                      ; scale_va
    mov eax,[rbx+tensor.type]
    mov ecx,[rbx+tensor.k]
    cmp eax,8
    je .try_q8
    cmp eax,12
    je .try_q4k
    cmp eax,13
    je .try_q5k
    cmp eax,14
    je .try_q6k
    test r14d,r14d
    jnz .fallback                   ; F32/F16/Q5K with add_res -> fallback
    cmp eax,0
    je .try_f32
    cmp eax,30
    je .try_bf16
    jmp .fallback

.try_q8:
    ; Use 4-step 8B-aligned LDG.E.64 HMMA.16816.F32.F16 when batch >= 16, M % 64 == 0, K % 128 == 0, W_va % 8 == 0!
    cmp qword [batch],16
    jb .try_q8_gemv
    mov eax,[rbx+tensor.n]
%ifdef SASS_SM120
    ; P20 stacked views (pair_tensor) exist only as planar IMMA weights.
    cmp byte [p20_force],0
    jne .imma_prep
    ; Route M % 16 == 0 (e.g. ssm_alpha/beta M=32) directly to IMMA 16x16_sk4!
    ; Only that tile covers rows past the last multiple of 64, so M > 512 stays on the GEMV.
    test eax,63
    jz .try_q8_m64
    test eax,15
    jnz .try_q8_gemv
    cmp eax,512
    ja .try_q8_gemv
    cmp byte [use_imma],0
    je .try_q8_gemv
    cmp qword [rbx+tensor.imma],0
    je .try_q8_gemv
    test r14d,2
    jnz .try_q8_gemv
    test ecx,255
    jnz .try_q8_gemv
    cmp ecx,MAX_WIDTH
    ja .try_q8_gemv
    jmp .imma_prep
.try_q8_m64:
%else
    test eax,63
    jnz .try_q8_gemv
%endif
    test ecx,127
    jnz .try_q8_gemv
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,7
    jnz .try_q8_gemv
    cmp qword [batch],64
    jb .hmma
    cmp byte [use_imma],0
    je .hmma
    cmp qword [rbx+tensor.imma],0
    je .hmma
    test r14d,2                     ; scaled residual uses the HMMA epilogue
%ifdef SASS_SM120
%ifndef NO_IMMA_SK
    jz .q8_imma_flags_ok
    call imma_sk_ok                 ; or the split-K IMMA reduce (shared_down)
    test eax,eax
    jz .hmma
.q8_imma_flags_ok:
%else
    jnz .hmma
%endif
%else
    jnz .hmma
%endif
    test ecx,255
    jnz .hmma
    cmp ecx,MAX_WIDTH
    ja .hmma
.imma_prep:
    cmp r12,[imma_input]
    je .quantized
    mov [imma_input],r12
    ; The shared quantizer and GEMMs read B at state + 16.
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov [args+0x10],r12
    mov rax,[state_va]
    sub rax,8
    mov [args+0x18],rax
    mov [args+0x20],ecx
    mov esi,[batch]
    add esi,127
    and esi,-128
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_quant_q8_batch,rsi,256,32,1024
.quantized:
    mov [args+0x00],r13
    mov rax,[rbx+tensor.imma]
    mov [args+0x08],rax
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x18,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x20],rax
    mov eax,[rbx+tensor.n]
    mov [args+0x28],eax
    shr eax,6
    mov [grid_y],eax
    ARG32_AT 0x2c,[rbx+tensor.k]
    ARG32_AT 0x30,[rbx+tensor.row]
    mov [args+0x34],r14d
    mov esi,[batch]
    add esi,127
    shr esi,7
    mov eax,[grid_y]
    imul eax,esi
    mov edi,k_gemm_imma_64x128_q8_0
    mov dword [k_block_x],256
%ifdef SASS_SM120
    mov dword [k_regs],120          ; max R117 -> 120+2=122 <= 128 (2 CTAs/SM)
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x7800
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],8192
%ifdef SASS_SM120
    ; M % 64 != 0 (M <= 512: ssm_alpha/beta) needs the 16x16 tile. Small batches
    ; (B <= 192, M <= 1024) keep the 16x16 in-CTA split-K tile. Larger GEMMs split K
    ; in two on the 64x128 tile when the doubled grid fits one wave (shared_gate/up
    ; and K/V at M = 512, ssm_out and O at M = 2048, shared_down), else take the
    ; 64x128 tile at >= 40 tiles or the 64x64 tile. The 16x16 tile's atomics made
    ; M = 512 at B = 512 its slowest shape. -DNO_SMALL_IMMA restores M <= 512 -> 16x16,
    ; -DNO_IMMA_SK drops the split.
    mov edx,eax                     ; 64x128 tiles
    mov eax,[rbx+tensor.n]
    cmp byte [p20_force],1
    je .imma_sk4
    test eax,63
    jnz .imma_sk4
%ifndef NO_IMMA_SK
    test r14d,2
    jnz .imma_sk2                   ; mul_sigmoid: only the split-K reduce applies it
%endif
%ifdef NO_SMALL_IMMA
    cmp eax,512
    jbe .imma_sk4
%endif
    cmp qword [batch],192
    ja .imma_large
    cmp eax,1024
    jbe .imma_sk4
.imma_large:
%ifndef NO_IMMA_SK
    call imma_sk_ok
    test eax,eax
%ifndef NO_P20_IMMA_64X64
    ; P20: where K would split in two (M <= 2048), the 64x64 tile launches as many
    ; CTAs over the whole K, with no sk_part round trip or arrival atomics. Only
    ; mul_sigmoid (shared down, above) still needs the split-K reduce.
    jnz .imma64
%else
    jnz .imma_sk2
%endif
%endif
    cmp edx,40
    jae .imma_launch
    jmp .imma64
%else
    cmp eax,40
    jae .imma_launch
    cmp qword [batch],192
    ja .imma64
    mov eax,[rbx+tensor.n]
    cmp eax,1024
    ja .imma64
%endif
.imma_sk4:
    mov edi,k_gemm_imma_16x16_sk4_q8_0
    mov esi,eax
    shr esi,4
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x2400
    jmp .imma_launch
.imma64:
    mov edi,k_gemm_imma_q8_0
    mov esi,[batch]
    add esi,63
    shr esi,6
    mov dword [k_regs],80
    mov dword [k_shmem],0x4800
%ifdef SASS_SM120
%ifndef NO_IMMA_SK
    jmp .imma_launch
.imma_sk2:
    ; k_gemm_imma_64x128_sk_q8_0: grid depth 2, each z takes half of K. The
    ; 64x128 launch fields above (256 threads, 120 regs, 0x7800 shared) apply.
    mov edi,k_gemm_imma_64x128_sk_q8_0
    mov esi,[batch]
    add esi,127
    shr esi,7
    mov eax,[rbx+tensor.k]
    shr eax,7
    mov [args+0x38],eax             ; BK=64 steps per split
    mov dword [args+0x3c],1         ; splits - 1
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov [args+0x50],r15             ; scale_va (flags bit 1)
    mov dword [grid_z],2
%ifndef NO_P22_SHARED_NOSK
    ; P22: mul_sigmoid (shared down) on one CTA per tile, epilogue applies the scale.
    test r14d,2
    jz .imma_sk_n
    mov edi,k_gemm_imma_64x128_sig_q8_0
    shl dword [args+0x38],1         ; every BK=64 step in the one split
    mov dword [args+0x3c],0
    mov dword [grid_z],1
    jmp .imma_sk_go
.imma_sk_n:
%ifdef P22_SHARED_GU_SK4
    cmp byte [p20_force],2          ; the stacked shared Gate | Up (M = 2 S <= 1024)
    jne .imma_sk_gu_no
    cmp dword [rbx+tensor.n],1024
    ja .imma_sk_gu_no
    test dword [rbx+tensor.k],511
    jnz .imma_sk_gu_no
    jmp .imma_sk_four
.imma_sk_gu_no:
%endif
%ifdef P22_SSM_SK4
    cmp dword [rbx+tensor.n],2048   ; ssm_out, attn_output (P = 4 x 512 x 2048 f32)
    jne .imma_sk_go
    test dword [rbx+tensor.k],511
    jnz .imma_sk_go
    jmp .imma_sk_four
%endif
    jmp .imma_sk_go
.imma_sk_four:
    shr dword [args+0x38],1         ; BK=64 steps per split
    mov dword [args+0x3c],3
    mov dword [grid_z],4
.imma_sk_go:
%endif
    call launch_ex
    mov dword [grid_z],1
    jmp .done
%endif
%endif
.imma_launch:
    call launch_ex
    jmp .done
.hmma:
    mov eax,[rbx+tensor.n]
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags (bit0=add_res, bit1=mul_sigmoid)
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d                ; ceil(B / 64)
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],126          ; +2=128 -> 4 CTAs/SM
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17       ; 64 KB SMEM -> 4 CTAs/SM!
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6                       ; M / 64
    mov edi,k_gemm_q8_0_hmma_sm86
    call launch_ex
    jmp .done

.try_q8_gemv:
    test ecx,255
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax             ; M
    mov [args+0x1c],ecx             ; K
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax             ; row_stride
    mov [args+0x24],r14d            ; flags
    mov [args+0x28],r15             ; scale_va
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    test r9d,r9d
    jz .q8_1w
    cmp ecx,1024
    jb .q8_1w
    mov esi,[rbx+tensor.n]
    OP_EX k_gemv_q8_4w,rsi,128,48,1024
    jmp .done
.q8_1w:
    cmp qword [rbx+tensor.imma],0
    jne .q8_has_imma
    mov edi,k_gemv_q8_1w
    jmp .q8_layout
.q8_has_imma:
    ARG64_AT 0x00,[rbx+tensor.imma]
    mov edi,k_gemv_q8_planar
    cmp qword [batch],1
    jne .q8_layout
    test ecx,1023
    jnz .q8_layout
    ; Preserve the matrix arguments while the quantizer uses the common cbuf.
    mov rsi,args
    sub rsp,48
    mov rdi,rsp
    mov ecx,6
    rep movsq
    mov rdi,r12
    mov ecx,[rbx+tensor.k]
    call emit_decode_quant
    mov rsi,rsp
    mov rdi,args
    mov ecx,6
    rep movsq
    add rsp,48
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    mov edi,k_gemv_q8_dp4a
%ifdef SASS_SM120
%ifndef NO_D4_Q8_L1_P2
    ; D4 Cut 4: K == 2048: both trips' W in one burst, X a plain per-lane LDG (L1).
    ; K == 4096: two rows per 64-thread CTA, two-stage W, y prefetched.
    cmp dword [rbx+tensor.k],2048
    jne .q8_not_k2048_l1
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_dp4a_k2048_l1,rsi,128,56,1024
    jmp .done
.q8_not_k2048_l1:
    cmp dword [rbx+tensor.k],4096
    jne .q8_not_k4096_l1
    mov esi,[rbx+tensor.n]
%ifndef NO_D7_K4096_OCC
    ; D7 Cut 3a: l1w2 (two warps per row, 24 warps per SM) with D6's 256-bit W loads and
    ; L2 policies (M even).
    test esi,1
    jnz .q8_k4096_l1_1w
    shr esi,1
    OP_EX k_gemv_q8_dp4a_k4096_2w_l2,rsi,128,46,1024
    jmp .done
%endif
%ifndef NO_D5_K4096_4W
    ; D5 Cut 6a: two warps per row (trips 0-1 / 2-3), 2 rows per 128-thread CTA (M even).
    test esi,1
    jnz .q8_k4096_l1_1w
    shr esi,1
    OP_EX k_gemv_q8_dp4a_k4096_l1w2,rsi,128,46,1024
    jmp .done
%endif
.q8_k4096_l1_1w:
    add esi,1
    shr esi,1
    OP_EX k_gemv_q8_dp4a_k4096_l1,rsi,64,56,1024
    jmp .done
.q8_not_k4096_l1:
%endif
%ifndef NO_D3_Q8_K2048
    ; D3 Cut 2: K == 2048: both trips' W in one burst, X staged once per CTA in SMEM.
    cmp dword [rbx+tensor.k],2048
    jne .q8_not_k2048
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_dp4a_k2048,rsi,128,56,0xc00
    jmp .done
.q8_not_k2048:
%endif
%ifndef NO_D3_Q8_K4096_4W
    ; D3 Cut 3: K == 4096: one row per CTA, the four trips split over 2 (or 4) warps.
    cmp dword [rbx+tensor.k],4096
    jne .q8_layout
    mov esi,[rbx+tensor.n]
%ifdef D3_K4096_4W
    OP_EX k_gemv_q8_dp4a_k4096_4w,rsi,128,52,1024
%else
    OP_EX k_gemv_q8_dp4a_k4096_2w,rsi,64,68,1024
%endif
    jmp .done
%endif
%ifndef NO_D2_Q8_PF
    ; D2 Cut 1: K == 4096 (ssm_out, attn_output): all four trips' loads in one burst.
    cmp dword [rbx+tensor.k],4096
    jne .q8_layout
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_dp4a_k4096,rsi,128,118,1024
    jmp .done
%endif
%endif
.q8_layout:
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
%ifdef SASS_SM120
    OP_EX edi,rsi,128,50,1024
%else
    OP_EX edi,rsi,128,64,1024
%endif
    jmp .done

.try_q4k:
%ifdef SASS_SM120
    cmp qword [batch],16
    jb .try_q4k_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q4k_gemv
    test ecx,255
    jnz .try_q4k_gemv
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,15
    jnz .try_q4k_gemv
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],122          ; max R119 -> 122+2=124 <= 128 (4 CTAs/SM)
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_q4k_hmma_sm86
    cmp qword [batch],512
    ja .q4k_hmma_go
    cmp eax,2048
    ja .q4k_hmma_go
    test ecx,511
    jnz .q4k_hmma_go
    mov edx,ecx
    shr edx,1
    mov [args+0x38],edx
    mov dword [args+0x3c],1
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov dword [grid_z],2
    mov edi,k_gemm_q4k_hmma_sk
.q4k_hmma_go:
    call launch_ex
    jmp .done
.try_q4k_gemv:
%endif
    test r14d,2
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q4k_1w,rsi,128,48,1024
    jmp .done

.try_q5k:
    cmp qword [batch],16
    jb .try_q5k_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q5k_gemv
    test ecx,255
    jnz .try_q5k_gemv
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,15
    jnz .try_q5k_gemv
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],126
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_q5k_hmma_sm86
%ifdef SASS_SM120
    cmp qword [batch],512
    ja .q5k_hmma_go
    cmp eax,2048
    ja .q5k_hmma_go
    test ecx,511
    jnz .q5k_hmma_go
    mov edx,ecx
    shr edx,1
    mov [args+0x38],edx
    mov dword [args+0x3c],1
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov dword [grid_z],2
    mov edi,k_gemm_q5k_hmma_sk
.q5k_hmma_go:
%endif
    call launch_ex
    jmp .done
.try_q5k_gemv:
    test r14d,2
    jnz .fallback
    test ecx,255
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    mov dword [grid_z],1
    cmp dword [rbx+tensor.n],256
    jb .q5_1w
    mov edi,k_gemv_q5k_b4
    cmp qword [batch],4
    je .q5_bn_go
    mov edi,k_gemv_q5k_b2
    cmp qword [batch],2
    jne .q5_1w
.q5_bn_go:
    mov dword [grid_y],1
    OP_EX edi,rsi,128,64,1024
    jmp .done
.q5_1w:
    mov eax,[batch]
    mov [grid_y],eax
    OP_EX k_gemv_q5k_1w,rsi,128,64,1024
    jmp .done

.try_q6k:
    cmp qword [batch],16
    jb .try_q6k_dec
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q6k_dec
    test ecx,255
    jnz .try_q6k_dec
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,1
    jnz .try_q6k_dec
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],126
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_q6k_hmma_sm86
%ifdef SASS_SM120
    cmp qword [batch],512
    ja .q6k_hmma_go
    cmp eax,2048
    ja .q6k_hmma_go
    test ecx,511
    jnz .q6k_hmma_go
    mov edx,ecx
    shr edx,1
    mov [args+0x38],edx
    mov dword [args+0x3c],1
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov dword [grid_z],2
    mov edi,k_gemm_q6k_hmma_sk
.q6k_hmma_go:
%endif
    call launch_ex
    jmp .done
.try_q6k_dec:
    cmp byte [use_imma],0
    je .q6_f32
    cmp qword [batch],1
    jne .q6_f32
    test ecx,255
    jnz .q6_f32
    test r14d,2
    jnz .fallback
    mov rdi,r12
    call emit_decode_quant
    mov [args],r13
    WEIGHT_VA 0x08,rbx
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[rbx+tensor.n]
    ARG32_AT 0x1c,[rbx+tensor.k]
    ARG32_AT 0x20,[rbx+tensor.row]
    mov [args+0x24],r14d
    ARG64_AT 0x28,[imma_sc]
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_matvec_q6_k_q8_1,rsi,128,48,1024
    jmp .done
.q6_f32:
    test r14d,2
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    mov dword [grid_z],1
    cmp dword [rbx+tensor.n],256
    jb .q6_1w
    mov edi,k_gemv_q6k_b4
    cmp qword [batch],4
    je .q6_bn_go
    mov edi,k_gemv_q6k_b2
    cmp qword [batch],2
    jne .q6_1w
.q6_bn_go:
    mov dword [grid_y],1
    OP_EX edi,rsi,128,64,1024
    jmp .done
.q6_1w:
    mov eax,[batch]
    mov [grid_y],eax
    OP_EX k_gemv_q6k_1w,rsi,128,48,1024
    jmp .done

.try_f32:
    ; Use Tensor Core HMMA.16816.F32.F16 when batch >= 16, M % 64 == 0, K % 32 == 0!
    cmp qword [batch],16
    jb .try_f32_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_f32_gemv
    test ecx,31
    jnz .try_f32_gemv
    mov [args+0x00],r13             ; Y_va
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],126
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_f32_hmma_sm86
%ifdef SASS_SM120
    cmp qword [batch],512
    ja .f32_hmma_go
    cmp eax,512
    ja .f32_sk2
    test ecx,255
    jnz .f32_sk2
    mov edx,ecx
    shr edx,3
    mov [args+0x38],edx
    mov dword [args+0x3c],7
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov dword [grid_z],8
    mov edi,k_gemm_f32_hmma_sk
%ifndef NO_P20_ROUTER_F16
    P20_F16W
%ifndef NO_P21_ROUTER_F16X
%ifdef P21_ROUTER_SK4
    ; opt-in: split K in 4 for the FP16X router (128 CTAs at M = 256, B = 512)
    cmp edi,k_gemm_f16wx_hmma_sk
    jne .f32_hmma_go
    shl dword [args+0x38],1
    mov dword [args+0x3c],3
    mov dword [grid_z],4
%endif
%endif
%endif
    jmp .f32_hmma_go
.f32_sk2:
    cmp eax,2048
    ja .f32_hmma_go
    test ecx,63
    jnz .f32_hmma_go
    mov edx,ecx
    shr edx,1
    mov [args+0x38],edx
    mov dword [args+0x3c],1
    ARG64_AT 0x40,[sk_part]
    ARG64_AT 0x48,[sk_ctr]
    mov dword [grid_z],2
    mov edi,k_gemm_f32_hmma_sk
%ifndef NO_P20_ROUTER_F16
    P20_F16W
%endif
.f32_hmma_go:
%endif
    call launch_ex
    jmp .done

.try_f32_gemv:
    test ecx,31
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    OP_EX k_gemv_f32_4w,rsi,128,48,1024
    jmp .done

.try_bf16:
    cmp qword [batch],2
    jb .fallback
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .fallback
    test ecx,31
    jnz .fallback
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,15
    jnz .fallback
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_bf16_hmma_sm86
    call launch_ex
    jmp .done

.fallback:
    ; Legacy 32-thread fallback (handles F16/F32 with flags cleanly)
    mov r10,r13
    test r14d,r14d
    jz .fb_run
    mov r10,[sdn]                   ; temp output before scale/add
.fb_run:
    push r10
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    GEMV rbx,r12,r10
    pop r10
    test r14d,2
    jz .fb_add
    mov eax,[rbx+tensor.n]
    mov [temp],rax
    push r10
    VECTOR k_shared_gate,r10,r15,r10,[temp],1
    pop r10
.fb_add:
    test r14d,1
    jz .done
    mov ecx,[rbx+tensor.n]
    imul rcx,[batch]
    mov rdi,r13
    mov rsi,r10
    mov rdx,r13
    call emit_vec_add
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Compute RoPE cos/sin table in cached host RAM, then burst-stream to WC VRAM [rope_va].
precompute_rope_cache:
    push rbx
    push r12
    xor ebx,ebx
    lea rdi,[rope_cache]
    lea r12,[rope_freq]
    mov rdx,[rope_dim]
    shr rdx,1
.pc_tok:
    cvtsi2ss xmm0,rbx
    xor ecx,ecx
.pc_pair:
    movss xmm1,[r12+rcx*4]
    mulss xmm1,xmm0
    movss [temp],xmm1
    fld dword [temp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r8,[rdi+rdx*4]
    fstp dword [r8+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .pc_pair
    lea rdi,[rdi+rdx*8]
    inc rbx
    cmp rbx,ROPE_CACHE_N
    jb .pc_tok
    pop r12
    pop rbx
    ret

compute_rope_angles:
    push rbx
    mov rax,[position]
    mov rcx,[batch]
    lea rdx,[rax+rcx]
    cmp rdx,ROPE_CACHE_N
    ja .live_rope
    mov rdx,[rope_dim]
    shl rdx,2                       ; bytes per token = rope_dim * 4
    imul rax,rdx                    ; start byte offset = position * rope_dim * 4
    lea rsi,[rope_cache]
    add rsi,rax
    imul rdx,rcx                    ; total bytes = batch * rope_dim * 4
    mov rdi,[rope_va]
    call stream_to_gpu
    pop rbx
    ret
.live_rope:
    xor ebx,ebx
    lea rdi,[rope_host]
    lea r9,[rope_freq]
.angle_token:
    mov rax,[position]
    add rax,rbx
    cvtsi2ss xmm0,rax
    xor ecx,ecx
    mov rdx,[rope_dim]
    shr rdx,1
.angle_pair:
    movss xmm1,[r9+rcx*4]
    mulss xmm1,xmm0
    movss [temp],xmm1
    fld dword [temp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r8,[rdi+rdx*4]
    fstp dword [r8+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .angle_pair
    lea rdi,[rdi+rdx*8]
    inc rbx
    cmp rbx,[batch]
    jb .angle_token
    mov rdx,rdi
    lea rsi,[rope_host]
    sub rdx,rsi
    mov rdi,[rope_va]
    call stream_to_gpu
    pop rbx
    ret

; Emit token embedding lookup (RDI = ids_va, uses [batch], writes [sx]).
emit_embed:
    push r15
    mov r15,rdi
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rdx,[embed]
    cmp dword [rdx+tensor.type],8
    jne .emb_legacy
    test dword [dim],255
    jnz .emb_legacy
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov rax,[sx]
    mov [args+0x08],rax
    mov [args+0x10],r15
    mov eax,[dim]
    mov [args+0x18],eax
    mov rax,[rdx+tensor.row]
    mov [args+0x1c],eax
    mov rsi,[dim]
    shr rsi,8
    OP_EX k_embed_q8_fast,rsi,256,32,1024
    pop r15
    ret
.emb_legacy:
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args],rax
    ARG 2,[sx]
    ARG 3,r15
    ARG 4,[dim]
    ARG 5,[rdx+tensor.row]
    mov eax,[rdx+tensor.type]
    mov edi,[embed_types+rax*8]
    test edi,edi
    jz bad_shape
    mov esi,1
    call launch
    pop r15
    ret

%ifdef SASS_SM120
; D2: EAX = 1 when this layer's decode router runs as k_router_(norm_)gemv2048_rank
; (R13 = layer tensor table). Clobbers RAX only.
d2_router_rank_ok:
%ifdef NO_D2_ROUTER
    xor eax,eax
    ret
%else
    cmp qword [batch],1
    jne .no
    cmp byte [is_qwen4],0
    jne .no
    cmp byte [use_imma],0
    je .no
    cmp qword [dim],2048
    jne .no
    cmp qword [experts],256
    jne .no
    cmp qword [topk],8
    jne .no
    mov rax,[r13+ROUTER]
    cmp dword [rax+tensor.type],0
    jne .no
    mov rax,[r13+SROUTER]
    cmp dword [rax+tensor.type],0
    jne .no
    mov rax,[r13+EG]
    cmp dword [rax+tensor.type],12
    jne .no
    mov rax,[r13+EU]
    cmp dword [rax+tensor.type],12
    jne .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
%endif
%endif

%ifdef SASS_SM120
%ifndef NO_D4_ROUTER_NORM_BF16
; D4 Cut 1: eax = 1 when the layer's router runs as one 129-CTA BF16 QMD with the rank
; (and, unless -DD4_ROUTER_NO_NORM, the post-attention norm) folded in.
d4_router_ok:
    cmp qword [batch],1
    jne .no
    cmp byte [is_qwen4],0
    jne .no
    cmp byte [use_imma],0
    je .no
    cmp qword [dim],2048
    jne .no
    cmp qword [experts],256
    jne .no
    cmp qword [topk],8
    jne .no
    cmp qword [router_bf16_base],0
    je .no
    mov rax,[r13+EG]
    cmp dword [rax+tensor.type],12
    jne .no
    mov rax,[r13+EU]
    cmp dword [rax+tensor.type],12
    jne .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
%endif
%endif

%ifdef SASS_SM120
%ifndef NO_D7_MOE_Q5K_DP4A
%define D7_SUP_DS_OFF 0x8000
; D7 Cut 2: eax = 1 when the layer's MoE down will run as k_moe_down_q5k_q8_shared_2w
; (called on the way to k_moe_gu_shared_dp4a_bal, where batch == 1, topk == 8 and
; dim == 2048 hold): every other condition the down site checks before it. Clobbers RAX, RCX.
d7_q8_down_ok:
%ifdef NO_D2_MOE_DOWN_SH
    xor eax,eax
    ret
%elifdef NO_D4_MOE_DOWN_2W
    xor eax,eax
    ret
%elifndef NO_D5_MOE_DOWN_4W
    xor eax,eax
    ret
%else
    cmp byte [is_qwen4],0
    jne .no
    cmp qword [ffwidth],512
    jne .no
    mov rax,[r13+ED]
    cmp dword [rax+tensor.type],13
    jne .no
    cmp dword [rax+tensor.row],352
    jne .no
    mov rcx,[r13+SD]
    test rcx,rcx
    jz .no
    cmp dword [rcx+tensor.type],8
    jne .no
    cmp dword [rcx+tensor.k],512
    jne .no
    mov eax,[rcx+tensor.n]
    cmp eax,[dim]
    jne .no
    cmp qword [rcx+tensor.imma],0
    je .no
    cmp dword [rcx+tensor.row],544
    jne .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
%endif
%endif

%ifndef NO_D7_ROUTER_IN_MOE_GU
; D7 Cut 1: eax = 1 when the layer's MoE gate/up will run as k_moe_gu_shared_dp4a_bal_rank
; (called where d4_router_ok already holds): every condition .moe_decode_gu checks on
; the way to k_moe_gu_shared_dp4a_bal. Clobbers RAX, RCX.
d7_gu_rank_ok:
%ifdef NO_D2_MOE_GU_SH
    xor eax,eax
    ret
%elifdef NO_D5_MOE_GU_BALANCED
    xor eax,eax
    ret
%else
    mov rax,[ffwidth]
    test eax,3
    jnz .no
    cmp rax,[sharedwidth]
    jne .no
    mov rax,[r13+SG]
    test rax,rax
    jz .no
    cmp dword [rax+tensor.type],8
    jne .no
    cmp qword [rax+tensor.imma],0
    je .no
    mov rcx,[r13+SU]
    test rcx,rcx
    jz .no
    cmp dword [rcx+tensor.type],8
    jne .no
    cmp qword [rcx+tensor.imma],0
    je .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
%endif
%endif
%endif

; ============================================================================
; Emit the complete trunk forward pass QMDs for current [batch] and
; RDI = ids_va (state_va for persistent decode, token_ids_va for dynamic).
; ============================================================================
emit_forward_layers:
    push rbx
    push r12
    push r13
    push r14
    push r15
%ifdef SASS_SM120
    mov byte [d2_shared_gu_done],0
%endif
    call emit_embed
    cmp byte [is_qwen4],0
    je .emb_q35
    ARG64_AT 0x00,[sx]
    ARG64_AT 0x08,[sR]
    ARG32_AT 0x10,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,255
    shr rsi,8
    OP_EX k_hc_broadcast,rsi,256,32,1024
.emb_q35:

    ; 2. Layer loop
    mov dword [cur_gdn_idx],0
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    call emit_one_layer
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .layer

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit one transformer/GDN layer (R12=layer_idx, R13=&layers[l], R14=&state_ptrs[l*2]).
emit_one_layer:
    push rbx
    push r12
    push r13
    push r14
    push r15
    cmp byte [is_qwen4],0
    je .q35_attn_norm
    cmp r12,1
    jne .q4_no_ple
    call emit_ple_block
.q4_no_ple:
    mov rdi,[sR]
    mov rsi,[r13+HC_AN]
    mov rdx,[r13+HC_AD]
    mov rcx,[r13+HC_AU]
    mov r8,[r13+HC_AI]
    mov r9,[sx_norm]
    call emit_hc_read
    jmp .attn_norm_done
.q35_attn_norm:
    ; Attention RMSNorm: sx -> sx_norm
    mov rdi,[sx]
    mov rsi,[r13+AN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm
.attn_norm_done:

    cmp qword [r13+QKV],0
    je .attention

    ; --- Gated DeltaNet Layer ---
    ; Try 4-projection fused Q8_0 multi-GEMV when batch == 1!
    cmp qword [batch],1
    jne .dn_sep_proj
    test dword [dim],255
    jnz .dn_sep_proj
    mov rax,[r13+QKV]
    cmp dword [rax+tensor.type],8
    jne .dn_sep_proj
    mov rbx,[r13+Z]
    cmp dword [rbx+tensor.type],8
    jne .dn_sep_proj
    mov rcx,[r13+ALPHA]
    cmp dword [rcx+tensor.type],8
    jne .dn_sep_proj
    mov rdx,[r13+BETA]
    cmp dword [rdx+tensor.type],8
    jne .dn_sep_proj

    call quant_multi_input
    ; Fused QKV + Z + ALPHA + BETA in ONE QMD!
    Q8_DECODE_WEIGHT r9,rax
    mov [args+0x00],r9              ; w0 = QKV
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sqkv]
    mov [args+0x10],r9              ; y0 = sqkv
    mov r9d,[convwidth]
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov dword [args+0x24],4         ; flags = multi_proj!
    mov qword [args+0x28],0
    Q8_DECODE_WEIGHT r10,rbx
    mov [args+0x30],r10             ; w1 = Z
    mov r10,[sz]
    mov [args+0x38],r10             ; y1 = sz
    add r9d,[valuewidth]
    mov [args+0x40],r9d             ; M01
    Q8_DECODE_WEIGHT r10,rcx
    mov [args+0x48],r10             ; w2 = ALPHA
    mov r10,[sa]
    mov [args+0x50],r10             ; y2 = sa
    add r9d,[hvalue]
    mov [args+0x58],r9d             ; M012
    Q8_DECODE_WEIGHT r10,rdx
    mov [args+0x60],r10             ; w3 = BETA
    mov r10,[sb]
    mov [args+0x68],r10             ; y3 = sb
    add r9d,[hvalue]
    mov [args+0x44],r9d             ; total_M
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea esi,[r9d+3]
    shr esi,2
    mov edi,k_gemv_q8_1w
    mov eax,k_gemv_q8_planar
    mov edx,k_gemv_q8_dp4a
    test dword [dim],1023
    cmovz eax,edx
    cmp byte [use_imma],0
    cmovne edi,eax
%ifdef SASS_SM120
%ifndef NO_D4_Q8_L1_P2
    ; D4 Cut 4: multi_proj K == 2048, both trips' W in one burst, X from L1.
    cmp edi,k_gemv_q8_dp4a
    jne .dn_mp_std_d4
    cmp dword [dim],2048
    jne .dn_mp_std_d4
    OP_EX k_gemv_q8_dp4a_k2048_l1,rsi,128,56,1024
    jmp .dn_conv
.dn_mp_std_d4:
%endif
%ifndef NO_D3_Q8_K2048
    cmp edi,k_gemv_q8_dp4a
    jne .dn_mp_std
    cmp dword [dim],2048
    jne .dn_mp_std
    OP_EX k_gemv_q8_dp4a_k2048,rsi,128,56,0xc00
    jmp .dn_conv
.dn_mp_std:
%endif
    OP_EX edi,rsi,128,50,1024
%else
    OP_EX edi,rsi,128,64,1024
%endif
    jmp .dn_conv

.dn_sep_proj:
%ifdef SASS_SM120
%ifndef NO_P21_IMMA_MULTI
    ; P21: attn_qkv | attn_gate (| the stacked alpha | beta into sab) as one launch.
    mov rax,[r13+QKV]
    mov [p21_seg+0x00],rax
    mov rax,[sqkv]
    mov [p21_seg+0x08],rax
    mov rax,[r13+Z]
    mov [p21_seg+0x10],rax
    mov rax,[sz]
    mov [p21_seg+0x18],rax
    mov ecx,2
%ifndef NO_P20_AB_FUSE
    call p20_ab_fuse_ok
    test rax,rax
    jz .dn_multi_two
    mov ecx,[hvalue]
    test ecx,31                     ; 2 Hv % 64 == 0
    jnz .dn_multi_two
    push rax
    mov rsi,[r13+ALPHA]
    lea rdi,[pair_tensor]
    mov ecx,tensor_size
    rep movsb
    pop rax
    mov [pair_tensor+tensor.imma],rax
    mov eax,[hvalue]
    add eax,eax
    mov [pair_tensor+tensor.n],eax
    lea rax,[pair_tensor]
    mov [p21_seg+0x20],rax
    mov rax,[sab]
    mov [p21_seg+0x28],rax
    mov ecx,3
    jmp .dn_multi_go
.dn_multi_two:
    mov ecx,2
.dn_multi_go:
%endif
    call p21_imma_multi
    test eax,eax
    jz .dn_multi_no
%ifndef NO_P20_AB_FUSE
    mov byte [p20_ab_fused],0
    cmp dword [p21_nseg],3
    jne .dn_after_z
    mov byte [p20_ab_fused],1
    jmp .dn_conv
%else
    jmp .dn_after_z
%endif
.dn_multi_no:
%endif
%endif
    mov rdi,[r13+QKV]
    mov rsi,[sx_norm]
    mov rdx,[sqkv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+Z]
    mov rsi,[sx_norm]
    mov rdx,[sz]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
.dn_after_z:
%ifdef SASS_SM120
%ifndef NO_P20_AB_FUSE
    ; P20: alpha and beta as one M = 2 Hv GEMM into sab; the WY gates kernel reads
    ; both from there.
    mov byte [p20_ab_fused],0
    call p20_ab_fuse_ok
    test rax,rax
    jz .dn_ab_sep
    mov byte [p20_ab_fused],1
    mov rsi,[r13+ALPHA]
    mov ecx,[hvalue]
    add ecx,ecx
    mov rdx,[sab]
    call p20_pair_gemm
    jmp .dn_conv
.dn_ab_sep:
%endif
%endif
    mov rdi,[r13+ALPHA]
    mov rsi,[sx_norm]
    mov rdx,[sa]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+BETA]
    mov rsi,[sx_norm]
    mov rdx,[sb]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.dn_conv:
    cmp byte [mtp_verify_snap],0
    je .dn_conv_normal
    call qwen4_emit_gdn_snap
    jmp .dn_after_delta
.dn_conv_normal:
%ifdef SASS_SM120
%ifndef NO_D4_DELTA_CONV4
%ifndef NO_D2_INLINE_Q8
    ; D4 Cut 2: conv4 + SiLU + L2 run inside k_delta128_conv4_dec (no conv QMD); the
    ; q/k conv history shift rides k_rmsnorm_swiglu_heads_q8_1_cs. 35B shape only.
    mov byte [d4_conv_folded],0
    cmp qword [batch],1
    jne .dn_conv_d4_no
    cmp byte [is_qwen4],0
    jne .dn_conv_d4_no
    cmp byte [use_imma],0
    je .dn_conv_d4_no
    cmp qword [hkey],16
    jne .dn_conv_d4_no
    cmp qword [hvalue],32
    jne .dn_conv_d4_no
    cmp qword [keywidth],2048
    jne .dn_conv_d4_no
    cmp qword [valuewidth],4096
    jne .dn_conv_d4_no
    cmp qword [convwidth],8192
    jne .dn_conv_d4_no
    mov byte [d4_conv_folded],1
    jmp .dn_conv_done
.dn_conv_d4_no:
%endif
%endif
%endif
    ; Fused Conv4 + SiLU + Q/K head L2-norm -> sq, sk, sv!
    ARG64_AT 0x00,[sqkv]
    WEIGHT_VA 0x08,[r13+CONV]
    ARG64_AT 0x10,[r14]             ; conv_state
    ARG64_AT 0x18,[sq]
    ARG64_AT 0x20,[sk]
    ARG64_AT 0x28,[sv]
    ARG32_AT 0x30,[convwidth]
    ARG32_AT 0x34,[keywidth]
    ARG32_AT 0x38,[valuewidth]
    ARG32_AT 0x3c,[hkey]
    ARG32_AT 0x40,[batch]
    ARG32_AT 0x44,[epsilon]
%ifdef SASS_SM120
%ifndef NO_D2_CONV4
    ; D2 Cut 6b: single-token conv4 + SiLU + L2, one warp per CTA.
    cmp qword [batch],1
    jne .dn_conv_fused
    mov rax,[hkey]
    shl rax,7
    cmp rax,[keywidth]
    jne .dn_conv_fused
    test dword [valuewidth],31
    jnz .dn_conv_fused
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[hkey]
    add rsi,rsi
    mov rax,[valuewidth]
    shr rax,5
    add rsi,rax                     ; 2*hkey + valuewidth/32
    OP_EX k_conv4_l2_dec,rsi,32,54,1024
    jmp .dn_conv_done
.dn_conv_fused:
%endif
%endif
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[convwidth]
    shr rsi,7
    OP_EX k_conv4_l2_fused,rsi,128,48,1024
%ifdef SASS_SM120
.dn_conv_done:
%endif

    ; Turbo DeltaNet recurrence:
    ; For prefill (batch >= 16, valuewidth % 16 == 0, hvalue pow2):
    ;   precompute the gates once and update eight state columns per warp.
    cmp qword [batch],16
    jb .dn_delta_fast
    test dword [valuewidth],31
    jnz .dn_delta_fast
    mov rax,[hvalue]
    lea rcx,[rax-1]
    test rax,rcx
    jnz .dn_delta_fast

%ifdef SASS_SM120
%ifndef NO_DELTA_WY
    ; Chunkwise WY form (kernels_sm120.asm) for T >= 64, T % 32 == 0: gates and
    ; log2 g, one record per (head, 32-token chunk), then the state carried through
    ; the chunks on HMMA. Other T stay on k_delta128_prefill_c2.
    cmp qword [delta_ws],0
    je .dn_c2
    cmp qword [batch],64
    jb .dn_c2
    test dword [batch],31
    jnz .dn_c2
    ARG64_AT 0x00,[sa]
    ARG64_AT 0x08,[sb]
    WEIGHT_VA 0x10,[r13+ACOEF]
    WEIGHT_VA 0x18,[r13+DT]
    mov rax,[batch]
    imul rax,[hvalue]
    mov [args+0x20],eax             ; total_elems = batch * hvalue
    lea rsi,[rax+127]
    shr rsi,7
    mov rcx,[hvalue]
    dec rcx
    mov [args+0x24],ecx             ; hv_mask = hvalue - 1
    ARG64_AT 0x28,[delta_ws]        ; log2 g (clobbers rax!)
%ifndef NO_P20_AB_FUSE
    xor eax,eax
    cmp byte [p20_ab_fused],0
    cmovne rax,[sab]
    mov [args+0x30],rax             ; alpha | beta rows (0: sa and sb)
%endif
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_delta_gates_log_precompute,rsi,128,32,1024

    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[delta_ws]        ; log2 g
    ARG64_AT 0x20,[sb]              ; beta_sig
    mov rax,[hvalue]
    shl rax,11                      ; CHUNK * 4 bytes of log2 g per head
    add rax,[delta_ws]
    mov [args+0x28],rax             ; chunk records
    ARG32_AT 0x30,[hkey]
    ARG32_AT 0x34,[hvalue]
    ARG32_AT 0x38,[valuewidth]      ; v_stride
    mov eax,[batch]
    shr eax,5
    mov [args+0x3c],eax             ; nC
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],96
    mov dword [k_shmem],0xab00
    mov dword [k_smem_cfg],26       ; 100 KB carveout: two 43.75 KB CTAs per SM
    mov dword [k_prefetch],4096
    mov edi,k_delta_chunk_prep
    mov rsi,[hvalue]
    call launch_ex

    mov rax,[args+0x28]
    mov [args+0x00],rax             ; chunk records
    ARG64_AT 0x08,[r14+8]           ; ssm_state
    ARG64_AT 0x10,[sout]
    ARG32_AT 0x18,[valuewidth]
    mov eax,[batch]
    shr eax,5
    mov [args+0x1c],eax             ; nC
    mov dword [grid_y],8            ; 16 value columns per CTA
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],120
    mov dword [k_shmem],0x8000
    mov dword [k_smem_cfg],26       ; 32 KB + the 1 KB reserve: three CTAs per SM
    mov dword [k_prefetch],4096
    mov edi,k_delta_chunk_state
    mov rsi,[hvalue]
    call launch_ex
    jmp .dn_after_delta
.dn_c2:
%endif
%endif
    ARG64_AT 0x00,[sa]
    ARG64_AT 0x08,[sb]
    WEIGHT_VA 0x10,[r13+ACOEF]
    WEIGHT_VA 0x18,[r13+DT]
    mov rax,[batch]
    imul rax,[hvalue]
    mov [args+0x20],eax             ; total_elems = batch * hvalue
    mov rcx,[hvalue]
    dec rcx
    mov [args+0x24],ecx             ; hv_mask = hvalue - 1
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rax+127]
    shr rsi,7
    OP_EX k_delta_gates_precompute,rsi,128,32,1024

    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sa]
    ARG64_AT 0x20,[sb]
    ARG64_AT 0x28,[r14+8]           ; ssm_state
    ARG64_AT 0x30,[sout]
    ARG32_AT 0x38,[hkey]
    ARG32_AT 0x3c,[hvalue]
    ARG32_AT 0x40,[valuewidth]
    ARG32_AT 0x44,[batch]
    mov dword [grid_y],1
    mov dword [grid_z],1
%ifdef SASS_SM120
    mov rsi,[valuewidth]
    shr rsi,3
    OP_EX k_delta128_prefill_c2,rsi,128,116,1024
%else
    mov rsi,[valuewidth]
    shr rsi,5
    OP_EX k_delta128_prefill,rsi,128,128,1024
%endif
    jmp .dn_after_delta

.dn_delta_fast:
    ; Turbo 4-warp/CTA LDG.E.128 DeltaNet recurrence (decode & fallback!)
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sa]
    ARG64_AT 0x20,[sb]
    WEIGHT_VA 0x28,[r13+ACOEF]
    WEIGHT_VA 0x30,[r13+DT]
    ARG64_AT 0x38,[r14+8]           ; ssm_state
    ARG64_AT 0x40,[sout]
    ARG32_AT 0x48,[hkey]
    ARG32_AT 0x4c,[hvalue]
    ARG32_AT 0x50,[valuewidth]      ; contiguous sv stride!
    ARG32_AT 0x54,[batch]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[valuewidth]
    shr rsi,2
%ifdef SASS_SM120
%ifndef NO_D4_DELTA_CONV4
%ifndef NO_D2_INLINE_Q8
    cmp byte [d4_conv_folded],0
    je .dn_delta_d4_no
    ARG64_AT 0x00,[sqkv]
    WEIGHT_VA 0x08,[r13+CONV]
    ARG64_AT 0x10,[r14]             ; conv_state
    ARG64_AT 0x18,[sa]
    ARG64_AT 0x20,[sb]
    WEIGHT_VA 0x28,[r13+ACOEF]
    WEIGHT_VA 0x30,[r13+DT]
    ARG64_AT 0x38,[r14+8]           ; ssm_state
    ARG64_AT 0x40,[sout]
    ARG32_AT 0x48,[hkey]
    ARG32_AT 0x4c,[epsilon]
%ifndef NO_D5_DELTA_SMEM
%ifndef NO_D8_DELTA_HEADNORM
    ; D8 Cut 2: the last CTA of each value head runs the head norm + SiLU(z) + Q8_1 and
    ; the second head of each key head shifts its q/k history: no head-norm QMD.
    WEIGHT_VA 0x50,[r13+SN]         ; 0x1b0 snw_va
    ARG64_AT 0x58,[sz]              ; 0x1b8
    ARG64_AT 0x60,[snorm]           ; 0x1c0
    ARG64_AT 0x68,[imma_q]          ; 0x1c8
    ARG64_AT 0x70,[imma_sc]         ; 0x1d0
    mov rax,[sk_ctr]
    add rax,0x3f00
    mov [args+0x78],rax             ; 0x1d8 head counters (+0x80: key-head counters)
    OP_EX k_delta128_conv4_smem_norm,rsi,128,44,0x800
    mov byte [d4_conv_folded],0
    mov rax,[snorm]
    mov [decode_q_input],rax
    jmp .dn_sn_done
%endif
    ; D5 Cut 4: each warp convolves one q/k channel pair, shared through SMEM; 44 registers.
    OP_EX k_delta128_conv4_smem,rsi,128,44,1024
%else
    OP_EX k_delta128_conv4_dec,rsi,128,64,1024
%endif
    jmp .dn_after_delta
.dn_delta_d4_no:
%endif
%endif
%ifndef NO_D2_DELTA_DEC
    ; D2 Cut 6a: single-token recurrence, one load burst per warp.
    cmp qword [batch],1
    jne .dn_delta_loop
    OP_EX k_delta128_dec,rsi,128,48,1024
    jmp .dn_after_delta
.dn_delta_loop:
%endif
%endif
    OP_EX k_delta128_fast,rsi,128,48,1024

.dn_after_delta:

    ; Fused ssm_norm + SiLU(sz) gate -> snorm
    ARG64_AT 0x00,[sout]
    WEIGHT_VA 0x08,[r13+SN]
    ARG64_AT 0x10,[sz]
    ARG64_AT 0x18,[snorm]
    ARG32_AT 0x20,[valuewidth]
    ARG32_AT 0x24,[epsilon]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
%ifdef SASS_SM120
%ifndef NO_P23_RMS_SWIGLU_Q8
    ; P23: at batch % 128 == 0 the head norm also packs ssm_out's Q8_0 input, so
    ; the IMMA GEMM finds imma_input == snorm and skips k_quant_q8_batch.
    cmp byte [is_qwen4],0
    jne .dn_norm_plain
    cmp byte [use_imma],0
    je .dn_norm_plain
    test dword [batch],127
    jnz .dn_norm_plain
    test dword [valuewidth],255
    jnz .dn_norm_plain
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x38],rax
    OP_EX k_rmsnorm_swiglu_heads_q8_batch,[hvalue],128,36,1024
    mov rax,[snorm]
    mov [imma_input],rax
    jmp .dn_norm_done
.dn_norm_plain:
%endif
%ifndef NO_D2_INLINE_Q8
    ; D2 Cut 5a: head norm writes snorm and its Q8_1 copy (no k_quant_q8_1_vec QMD).
    cmp qword [batch],1
    jne .dn_sn_std
    cmp byte [is_qwen4],0
    jne .dn_sn_std
    cmp byte [use_imma],0
    je .dn_sn_std
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
    mov rax,[snorm]
    mov [decode_q_input],rax
%ifndef NO_D4_DELTA_CONV4
    cmp byte [d4_conv_folded],0
    je .dn_sn_q8_plain
    mov byte [d4_conv_folded],0
    ARG64_AT 0x38,[sqkv]
    ARG64_AT 0x40,[r14]             ; conv_state
    OP_EX k_rmsnorm_swiglu_heads_q8_1_cs,[hvalue],128,42,1024
    jmp .dn_sn_done
.dn_sn_q8_plain:
%endif
    OP_EX k_rmsnorm_swiglu_heads_q8_1,[hvalue],128,34,1024
    jmp .dn_sn_done
.dn_sn_std:
%endif
%endif
    mov edi,k_rmsnorm_swiglu_heads
    mov eax,k_rmsnorm_sigmoid_heads
    cmp byte [is_qwen4],0
    cmovne edi,eax
    OP_EX edi,[hvalue],128,32,1024
.dn_norm_done:
.dn_sn_done:

    ; ssm_out + fused residual add directly into sx (or HC write for Qwen4)!
    mov rdi,[r13+SO]
    mov rsi,[snorm]
    mov rdx,[sx]
    mov ecx,1                       ; flags = add_res
    cmp byte [is_qwen4],0
    je .dn_so_go
    xor ecx,ecx                     ; Qwen4: write clean block_out to sx
.dn_so_go:
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC, 512 CTAs)
    call emit_fast_gemv
    cmp byte [is_qwen4],0
    je .ffn
    mov rdi,[sR]
    mov rsi,[sx]
    mov rdx,[s_hc_inj]
    call emit_hc_write
    jmp .ffn

.attention:
    ; --- Full Gated Attention Layer ---
    ; Try 3-projection fused Q8_0 multi-GEMV when batch == 1!
    cmp qword [batch],1
    jne .fa_sep_proj
    test dword [dim],255
    jnz .fa_sep_proj
    mov rax,[r13+WQ]
    cmp dword [rax+tensor.type],8
    jne .fa_sep_proj
    mov rbx,[r13+WK]
    cmp dword [rbx+tensor.type],8
    jne .fa_sep_proj
    mov rcx,[r13+WV]
    cmp dword [rcx+tensor.type],8
    jne .fa_sep_proj

    call quant_multi_input
    Q8_DECODE_WEIGHT r9,rax
    mov [args+0x00],r9              ; w0 = WQ
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sqkv]
    mov [args+0x10],r9              ; y0 = sqkv
    mov r9d,[qwidth]
    add r9d,r9d                     ; 2 * qwidth
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov dword [args+0x24],4         ; flags = multi_proj!
    mov qword [args+0x28],0
    Q8_DECODE_WEIGHT r10,rbx
    mov [args+0x30],r10             ; w1 = WK
    mov r10,[sk]
    mov [args+0x38],r10             ; y1 = sk
    add r9d,[kvwidth]
    mov [args+0x40],r9d             ; M01
    Q8_DECODE_WEIGHT r10,rcx
    mov [args+0x48],r10             ; w2 = WV
    mov r10,[sv]
    mov [args+0x50],r10             ; y2 = sv
    add r9d,[kvwidth]
    mov [args+0x58],r9d             ; M012
    mov [args+0x44],r9d             ; total_M == M012 (3 matrices!)
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea esi,[r9d+3]
    shr esi,2
    mov edi,k_gemv_q8_1w
    mov eax,k_gemv_q8_planar
    mov edx,k_gemv_q8_dp4a
    test dword [dim],1023
    cmovz eax,edx
    cmp byte [use_imma],0
    cmovne edi,eax
%ifdef SASS_SM120
%ifndef NO_D4_Q8_L1_P2
    ; D4 Cut 4: multi_proj K == 2048, both trips' W in one burst, X from L1.
    cmp edi,k_gemv_q8_dp4a
    jne .fa_mp_std_d4
    cmp dword [dim],2048
    jne .fa_mp_std_d4
    OP_EX k_gemv_q8_dp4a_k2048_l1,rsi,128,56,1024
    jmp .fa_qk_rope
.fa_mp_std_d4:
%endif
%ifndef NO_D3_Q8_K2048
    cmp edi,k_gemv_q8_dp4a
    jne .fa_mp_std
    cmp dword [dim],2048
    jne .fa_mp_std
    OP_EX k_gemv_q8_dp4a_k2048,rsi,128,56,0xc00
    jmp .fa_qk_rope
.fa_mp_std:
%endif
    OP_EX edi,rsi,128,50,1024
%else
    OP_EX edi,rsi,128,64,1024
%endif
    jmp .fa_qk_rope

.fa_sep_proj:
%ifdef SASS_SM120
%ifndef NO_P21_IMMA_MULTI
    ; P21: q | k | v as one launch.
    mov rax,[r13+WQ]
    mov [p21_seg+0x00],rax
    mov rax,[sqkv]
    mov [p21_seg+0x08],rax
    mov rax,[r13+WK]
    mov [p21_seg+0x10],rax
    mov rax,[sk]
    mov [p21_seg+0x18],rax
    mov rax,[r13+WV]
    mov [p21_seg+0x20],rax
    mov rax,[sv]
    mov [p21_seg+0x28],rax
    mov ecx,3
    call p21_imma_multi
    test eax,eax
    jnz .fa_qk_rope
%endif
%endif
    mov rdi,[r13+WQ]
    mov rsi,[sx_norm]
    mov rdx,[sqkv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WK]
    mov rsi,[sx_norm]
    mov rdx,[sk]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WV]
    mov rsi,[sx_norm]
    mov rdx,[sv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.fa_qk_rope:
%ifdef SASS_SM120
%ifndef NO_D8_QKNORM_IN_ATTN
%ifndef NO_D2_INLINE_Q8
    ; D8 Cut 3: decode attention below runs k_attn_gate_256_half_q8_1 (batch 1, hdim 256,
    ; FP16 KV, position < 512 at bake): its _qk form norms, ropes and caches Q/K/V itself.
    mov byte [d8_qk_fused],0
    cmp qword [batch],1
    jne .fa_qk_std
    cmp byte [is_qwen4],0
    jne .fa_qk_std
    cmp byte [use_imma],0
    je .fa_qk_std
    cmp byte [kv_half],0
    je .fa_qk_std
    cmp qword [hdim],256
    jne .fa_qk_std
    cmp qword [position],512
    jae .fa_qk_std
    mov rax,[rope_dim]
    test eax,1
    jnz .fa_qk_std
    cmp rax,256
    ja .fa_qk_std
    mov byte [d8_qk_fused],1
    jmp .fa_qk_done
.fa_qk_std:
%endif
%endif
%endif
    ; Fused Q-norm + K-norm + Partial RoPE + V-cache store (reads start_pos from state_va+4!)
    ARG64_AT 0x00,[sqkv]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sq]
    ARG64_AT 0x20,[r14]             ; k_cache
    ARG64_AT 0x28,[r14+8]           ; v_cache
    WEIGHT_VA 0x30,[r13+QN]
    WEIGHT_VA 0x38,[r13+KN]
    ARG64_AT 0x40,[rope_va]
    ARG64_AT 0x48,[state_va]
    ARG32_AT 0x50,[nhead]
    ARG32_AT 0x54,[nkv]
    ARG32_AT 0x58,[hdim]
    ARG32_AT 0x5c,[rope_dim]
    ARG32_AT 0x60,[epsilon]
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [hdim]
    divss xmm0,xmm1
    movss [args+0x64],xmm0
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[nkv]
    add rsi,rsi
    add rsi,[nhead]
    mov edi,k_qk_norm_rope_kv
    mov eax,k_qk_norm_rope_kv_half
    cmp byte [kv_half],0
    cmovne edi,eax
    OP_EX edi,rsi,128,40,1024
%ifdef SASS_SM120
.fa_qk_done:
%endif

    ; 4-Warp FlashDecoding (decode) OR 4-Query Shared-KV Prefill (batch >= 16, hdim == 256)
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[r14]             ; k_cache
    ARG64_AT 0x10,[r14+8]           ; v_cache
    ARG64_AT 0x18,[sqkv]            ; interleaved gate
    ARG64_AT 0x20,[snorm]
    ARG64_AT 0x28,[state_va]
    ARG32_AT 0x30,[nhead]
    ARG32_AT 0x34,[nkv]
    ARG32_AT 0x38,[gqa_shift]
    cvtsi2ss xmm0,qword [hdim]
    sqrtss xmm0,xmm0
    movss xmm1,[one]
    divss xmm1,xmm0
    movss [args+0x3c],xmm1
    cmp qword [hdim],256
    jne .fa_attn_dec
    cmp qword [batch],16
    jb .fa_attn_dec
    ARG32_AT 0x40,[batch]
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax                ; ceil(B / 16)
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],12288
    mov rsi,[nhead]
    cmp byte [kv_half],0
    je .fa_simt
    mov eax,[position]
    or eax,[batch]
    test eax,15
    jnz .fa_simt
    ARG32_AT 0x44,[qwidth]
    ARG32_AT 0x48,[kvwidth]
    ARG32_AT 0x4c,[position]
    mov dword [grid_z],4
    mov dword [k_block_x],32
    mov dword [k_regs],224
    mov dword [k_shmem],2048
    mov edi,k_flash256_half
%ifdef SASS_SM120
%ifndef NO_P22_FLASH_PF
    mov edi,k_flash256_half_pf      ; P22: next K/V tile loaded during this one
%endif
%ifndef NO_P23_FLASH_4W
    ; P23: four query tiles per CTA share each K/V tile through shared memory
    mov edi,k_flash256_half_4w
    mov eax,[batch]
    add eax,63
    shr eax,6
    mov [grid_y],eax                ; ceil(B / 64)
    mov dword [k_block_x],128
    mov dword [k_shmem],0x6800
    mov dword [k_smem_cfg],17
%endif
%endif
    call launch_ex
    jmp .fa_wo
.fa_simt:
    mov edi,k_attn_gate_256_prefill
    mov eax,k_attn_gate_256_prefill_half
    cmp byte [kv_half],0
    cmovne edi,eax
    call launch_ex
    jmp .fa_wo

.fa_attn_dec:
    cmp qword [batch],4
    ja .fa_vector
    cmp qword [position],512
    jb .fa_vector
    cmp qword [hdim],256
    jne .fa_vector
    cmp byte [kv_half],0
    je .fa_vector
    ; The V projection is already cached. Reuse its CHUNK-row arena for stripes.
    ; For batch=1..4: 4 * 16 * 32 * 1056 = 2.16 MiB <= sv (8 MiB at CHUNK=512).
    ARG64_AT 0x40,[sv]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],8
    OP_EX k_attn_gate_256_stripes,[nhead],128,56,1024
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
%ifdef SASS_SM120
%ifndef NO_D2_INLINE_Q8
    cmp qword [batch],1
    jne .fa_merge_std
    cmp byte [use_imma],0
    je .fa_merge_std
    ARG64_AT 0x48,[imma_q]
    ARG64_AT 0x50,[imma_sc]
    mov rax,[snorm]
    mov [decode_q_input],rax
    OP_EX k_attn_merge_stripes_q8_1,[nhead],256,34,1024
    jmp .fa_wo
.fa_merge_std:
%endif
%endif
    OP_EX k_attn_merge_stripes,[nhead],256,40,1024
    jmp .fa_wo
.fa_vector:
%ifdef SASS_SM120
%ifndef NO_D2_INLINE_Q8
    cmp qword [batch],1
    jne .fa_vec_std
    cmp qword [hdim],256
    jne .fa_vec_std
    cmp byte [kv_half],0
    je .fa_vec_std
    cmp byte [use_imma],0
    je .fa_vec_std
    ARG64_AT 0x40,[imma_q]
    ARG64_AT 0x48,[imma_sc]
    mov rax,[snorm]
    mov [decode_q_input],rax
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],50
    mov dword [k_shmem],0x1400
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,k_attn_gate_256_half_q8_1
%ifndef NO_D8_QKNORM_IN_ATTN
    cmp byte [d8_qk_fused],0
    je .fa_vec_d8_no
    mov byte [d8_qk_fused],0
    ARG64_AT 0x50,[sk]              ; 0x1b0
    ARG64_AT 0x58,[sv]              ; 0x1b8
    WEIGHT_VA 0x60,[r13+QN]         ; 0x1c0
    WEIGHT_VA 0x68,[r13+KN]         ; 0x1c8
    ARG64_AT 0x70,[rope_va]         ; 0x1d0
    ARG32_AT 0x78,[epsilon]         ; 0x1d8
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [hdim]
    divss xmm0,xmm1
    movss [args+0x7c],xmm0          ; 0x1dc 1 / hdim
    mov rax,[rope_dim]
    shr eax,1
    mov [args+0x80],eax             ; 0x1e0 rope_dim / 2
    mov ecx,[gqa_shift]
    mov eax,1
    shl eax,cl
    dec eax
    mov [args+0x84],eax             ; 0x1e4 gqa mask
    mov dword [k_regs],64
    mov dword [k_shmem],0x2000
    mov edi,k_attn_gate_256_half_q8_1_qk
.fa_vec_d8_no:
%endif
    mov rsi,[nhead]
    call launch_ex
    jmp .fa_wo
.fa_vec_std:
%endif
%endif
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov edi,k_attn_gate_128
    mov eax,k_attn_gate_128_half
    cmp qword [hdim],128
    je .fa_launch_attn
    mov edi,k_attn_gate_256
    mov eax,k_attn_gate_256_half
.fa_launch_attn:
    cmp byte [kv_half],0
    cmovne edi,eax
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x1400
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov rsi,[nhead]
    call launch_ex

.fa_wo:

    ; WO + fused residual add directly into sx (or HC write for Qwen4)!
    mov rdi,[r13+WO]
    mov rsi,[snorm]
    mov rdx,[sx]
    mov ecx,1                       ; flags = add_res
    cmp byte [is_qwen4],0
    je .fa_wo_go
    xor ecx,ecx
.fa_wo_go:
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC)
    call emit_fast_gemv
    cmp byte [is_qwen4],0
    je .ffn
    mov rdi,[sR]
    mov rsi,[sx]
    mov rdx,[s_hc_inj]
    call emit_hc_write

.ffn:
    cmp byte [is_qwen4],0
    je .q35_ffn_norm
    mov rdi,[sR]
    mov rsi,[r13+HC_FN]
    mov rdx,[r13+HC_FD]
    mov rcx,[r13+HC_FU]
    mov r8,[r13+HC_FI]
    mov r9,[sx_norm]
    call emit_hc_read
    jmp .ffn_norm_done
.q35_ffn_norm:
%ifdef SASS_SM120
%ifndef NO_D4_ROUTER_NORM_BF16
%ifndef D4_ROUTER_NO_NORM
    ; D4 Cut 1: the BF16 router QMD normalizes sx itself; no k_norm_quant256 QMD here.
    mov byte [d4_norm_folded],0
    call d4_router_ok
    test eax,eax
    jz .q35_ffn_norm_d4_no
    mov rax,[r13+PN]
    cmp dword [rax+tensor.type],0
    jne .q35_ffn_norm_d4_no
    mov byte [d4_norm_folded],1
    mov qword [imma_input],0
    mov rax,[sx_norm]
    mov [decode_q_input],rax
    jmp .ffn_norm_done
.q35_ffn_norm_d4_no:
%endif
%endif
%ifndef NO_D2_NORMFOLD
    ; D2 Cut 5b: the router QMD normalizes sx itself; no k_norm_quant256 QMD here.
    mov byte [d2_norm_folded],0
    call d2_router_rank_ok
    test eax,eax
    jz .q35_ffn_norm_run
    mov rax,[r13+PN]
    cmp dword [rax+tensor.type],0
    jne .q35_ffn_norm_run
    mov byte [d2_norm_folded],1
    mov qword [imma_input],0
    mov rax,[sx_norm]
    mov [decode_q_input],rax
    jmp .ffn_norm_done
.q35_ffn_norm_run:
%endif
%endif
    ; Post-attention RMSNorm: sx -> sx_norm
    mov rdi,[sx]
    mov rsi,[r13+PN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
%ifdef SASS_SM120
%ifdef P21_XF16
    ; P21: and its FP16 copy for the MoE GEMMs and the router (sx_norm_f16 != 0 only
    ; on MoE models)
    mov rax,[sx_norm_f16]
    mov [rms_f16_va],rax
    call emit_rmsnorm
    mov qword [rms_f16_va],0
%else
    call emit_rmsnorm
%endif
%else
    call emit_rmsnorm
%endif
.ffn_norm_done:

    cmp qword [experts],0
    jne .moe

    ; --- Dense FFN (e.g. Qwen3.5-0.8B-Q8_0) ---
    cmp qword [batch],16
    jae .dense_sep                  ; Use HMMA Tensor Core GEMM for prefill!
    mov rax,[r13+DG]
    mov rbx,[r13+DU]
    cmp dword [rax+tensor.type],8
    jne .dense_sep
    cmp dword [rbx+tensor.type],8
    jne .dense_sep
    test dword [dim],255
    jnz .dense_sep
    ; Fused Q8_0 Gate+Up+SwiGLU reading sx_norm ONCE!
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sup]
    mov [args+0x10],r9              ; y
    mov r9d,[ffwidth]
    mov [args+0x18],r9d             ; M
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov r10,[rbx+tensor.offset]
    add r10,r8
    mov [args+0x28],r10             ; w_up
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[ffwidth]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_swiglu_1w,rsi,128,64,1024
    jmp .dense_down

.dense_sep:
    mov rdi,[r13+DG]
    mov rsi,[sx_norm]
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+DU]
    mov rsi,[sx_norm]
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rax,[ffwidth]
    mov [temp],rax
    mov eax,[batch]
    mov [grid_y],eax
%ifdef SASS_SM120
    test dword [temp],3
    jnz .dense_swiglu_slow
    ARG64_AT 0x00,[sup]
    ARG64_AT 0x08,[sgate]
    ARG64_AT 0x10,[sup]
    ARG32_AT 0x18,[temp]
    mov rsi,[temp]
    add rsi,1023
    shr rsi,10
    mov dword [grid_z],1
    OP_EX k_swiglu_batch_f32,rsi,256,32,1024
    jmp .dense_down
.dense_swiglu_slow:
%endif
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]

.dense_down:
    ; Down + fused residual add directly into sx!
    mov rdi,[r13+DDW]
    mov rsi,[sup]
    mov rdx,[sx]
    mov ecx,1                       ; flags = add_res
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC)
    call emit_fast_gemv
    jmp .next_layer

.moe:
    ; --- Sparse MoE FFN (e.g. Qwen3.5-35B-A3B & test_model.py) ---
    ; 1. Fused Router (256 rows) + Shared-Expert Gate (1 row) in ONE QMD for decode;
    ;    for prefill (batch >= 16), dispatch HMMA F32 GEMM for ROUTER!
    cmp qword [batch],16
    jae .moe_sep_router
    mov rax,[r13+ROUTER]
    mov rbx,[r13+SROUTER]
    cmp dword [rax+tensor.type],0
    jne .moe_sep_router
    cmp dword [rbx+tensor.type],0
    jne .moe_sep_router
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w0 = ROUTER
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sroute]
    mov [args+0x10],r9              ; y0 = sroute
    mov r9d,[experts]
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov r10,[rbx+tensor.offset]
    add r10,r8
    mov [args+0x28],r10             ; w1 = SROUTER
    mov r10,[ssroute]
    mov [args+0x30],r10             ; y1 = ssroute
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[experts]
    inc rsi
    cmp qword [dim],2048
    jne .router_gemv
    cmp qword [batch],1
    jne .router_gemv
%ifdef SASS_SM120
%ifndef NO_D4_ROUTER_NORM_BF16
    ; D4 Cut 1: BF16 router, two rows per CTA (129 CTAs), with the top-8 rank folded in
    ; (-DD4_ROUTER_NO_RANK keeps k_router_rank256) and the post-attention norm folded in
    ; when the norm site above skipped k_norm_quant256 (-DD4_ROUTER_NO_NORM keeps it).
    call d4_router_ok
    test eax,eax
    jz .router_d4_skip
    imul rax,r12,1048576+4096
    add rax,[router_bf16_base]
    mov [args+0x00],rax             ; w0 = ROUTER (BF16)
    lea rcx,[rax+1048576]
    mov [args+0x28],rcx             ; w1 = SROUTER (BF16)
    mov esi,129
%ifndef D4_ROUTER_NO_RANK
%ifndef NO_D7_ROUTER_IN_MOE_GU
    ; D7 Cut 1: the router runs rank-free; MoE gate/up ranks in every routed CTA.
    mov byte [d7_gu_ranks],0
    call d7_gu_rank_ok
    test eax,eax
    jz .router_d4_rank_args
    mov byte [d7_gu_ranks],1
    mov dword [route_deferred],1
    jmp .router_d4_args_done
.router_d4_rank_args:
%endif
    ARG64_AT 0x38,[sids]
    ARG64_AT 0x40,[sprob]
    mov rax,[sk_ctr]
    add rax,0x3fc0
    mov [args+0x48],rax             ; self-resetting CTA counter (limit 128)
    mov dword [route_deferred],1
.router_d4_args_done:
%endif
    cmp byte [d4_norm_folded],0
    je .router_d4_plain
    mov byte [d4_norm_folded],0
    ARG64_AT 0x50,[sx]              ; 0x1b0 sx_va
    WEIGHT_VA 0x58,[r13+PN]         ; 0x1b8 norm_w_va
    ARG32_AT 0x60,[epsilon]         ; 0x1c0 eps
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [dim]
    divss xmm0,xmm1
    movss [args+0x64],xmm0          ; 0x1c4 inv_dim
    ARG64_AT 0x68,[imma_q]          ; 0x1c8
    ARG64_AT 0x70,[imma_sc]         ; 0x1d0
%ifdef D4_ROUTER_NO_RANK
    D8_ROUTER_NORM
    jmp .moe_topk
%else
%ifndef NO_D7_ROUTER_IN_MOE_GU
    cmp byte [d7_gu_ranks],0
    je .router_d4_norm_rank
    D8_ROUTER_NORM
    jmp .moe_gu
.router_d4_norm_rank:
%endif
%ifndef NO_D5_ROUTER_FAST
    ; D5 Cut 3: c0 lines 0x180 and 0x1c0 fetched at entry, not one after another.
    OP_EX k_router_norm_bf16_rank_pf,rsi,256,60,0x800
%else
    OP_EX k_router_norm_bf16_rank,rsi,256,58,0x800
%endif
    jmp .moe_gu
%endif
.router_d4_plain:
%ifdef D4_ROUTER_NO_RANK
    OP_EX k_router_bf16_gemv2048,rsi,256,50,1024
    jmp .moe_topk
%else
%ifndef NO_D7_ROUTER_IN_MOE_GU
    cmp byte [d7_gu_ranks],0
    je .router_d4_plain_rank
    OP_EX k_router_bf16_gemv2048,rsi,256,50,1024
    jmp .moe_gu
.router_d4_plain_rank:
%endif
    OP_EX k_router_bf16_rank,rsi,256,58,0x800
    jmp .moe_gu
%endif
.router_d4_skip:
%endif
%ifndef NO_D2_ROUTER
    ; D2 Cut 4: router GEMV + top-8 rank in one QMD (the rank256 route's gates).
    call d2_router_rank_ok
    test eax,eax
    jz .router_2048_plain
    ARG64_AT 0x38,[sids]
    ARG64_AT 0x40,[sprob]
    mov rax,[sk_ctr]
    add rax,0x3fc0
    mov [args+0x48],rax             ; self-resetting CTA counter
    mov dword [route_deferred],1
%ifndef NO_D2_NORMFOLD
    cmp byte [d2_norm_folded],0
    je .router_rank_plain
    mov byte [d2_norm_folded],0
    ARG64_AT 0x50,[sx]              ; 0x1b0 sx_va
    WEIGHT_VA 0x58,[r13+PN]         ; 0x1b8 norm_w_va
    ARG32_AT 0x60,[epsilon]         ; 0x1c0 eps
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [dim]
    divss xmm0,xmm1
    movss [args+0x64],xmm0          ; 0x1c4 inv_dim
    ARG64_AT 0x68,[imma_q]          ; 0x1c8
    ARG64_AT 0x70,[imma_sc]         ; 0x1d0
    OP_EX k_router_norm_gemv2048_rank,rsi,256,58,1024
    jmp .moe_gu
.router_rank_plain:
%endif
    OP_EX k_router_gemv2048_rank,rsi,256,48,1024
    jmp .moe_gu
.router_2048_plain:
%endif
%endif
%ifdef SASS_SM120
%ifndef NO_D3_ROUTER_FP16
    ; D3 Cut 1: the exact BF16 router copies (d3_prepare_router_bf16), two rows per CTA.
    mov rax,[router_bf16_base]
    test rax,rax
    jz .router_d3_f32
    imul rcx,r12,1048576+4096
    add rax,rcx
    lea rcx,[rax+1048576]
    cmp qword [experts],256
    jne .router_d3_f32
    mov [args+0x00],rax             ; w0 = ROUTER (BF16)
    mov [args+0x28],rcx             ; w1 = SROUTER (BF16)
    mov esi,129
    OP_EX k_router_bf16_gemv2048,rsi,256,50,1024
    jmp .moe_topk
.router_d3_f32:
%endif
%endif
    OP_EX k_router_gemv2048,rsi,256,40,1024
    jmp .moe_topk
.router_gemv:
    OP_EX k_gemv_f32_4w,rsi,128,48,1024
    jmp .moe_topk

.moe_sep_router:
%ifdef SASS_SM120
%ifndef NO_P23_ROUTER_NOSK
    ; P23: router (FP16 copy x sx_norm_f16) and shared-expert gate row in one
    ; launch, no split-K: same sroute / ssroute bits as the two launches below.
    cmp byte [x_f16_ok],0
    je .moe_router_two
    test dword [batch],31
    jnz .moe_router_two
    cmp qword [dim],2048
    jne .moe_router_two
    mov rax,[r13+ROUTER]
    mov rbx,[r13+SROUTER]
    cmp dword [rax+tensor.type],0
    jne .moe_router_two
    cmp dword [rbx+tensor.type],0
    jne .moe_router_two
    cmp qword [rax+tensor.imma],0
    je .moe_router_two
    cmp dword [rax+tensor.n],256
    jne .moe_router_two
    cmp dword [rax+tensor.k],2048
    jne .moe_router_two
    cmp dword [rbx+tensor.n],1
    jne .moe_router_two
    cmp dword [rbx+tensor.k],2048
    jne .moe_router_two
    mov rdx,[rax+tensor.imma]
    ARG64_AT 0x00,[sroute]
    mov [args+0x08],rdx             ; W: FP16 rows
    ARG64_AT 0x10,[sx_norm_f16]
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    mov [args+0x18],rdx             ; w1 = SROUTER
    ARG64_AT 0x20,[sx_norm]
    ARG64_AT 0x28,[ssroute]
%ifdef P21_ROUTER_SK4
    mov dword [args+0x30],512       ; k_slice of the split-K launch it replaces
%else
    mov dword [args+0x30],256
%endif
    mov eax,[batch]
    shr eax,5
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x10000
    mov dword [k_smem_cfg],26
    mov dword [k_prefetch],4096
    mov edi,k_gemm_f16wx_hmma_router
    mov esi,9
    call launch_ex
    jmp .moe_topk
.moe_router_two:
%endif
%endif
    mov rdi,[r13+ROUTER]
    mov rsi,[sx_norm]
    mov rdx,[sroute]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+SROUTER]
    mov rsi,[sx_norm]
    mov rdx,[ssroute]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.moe_topk:
    mov dword [route_deferred],0
%ifdef SASS_SM120
%ifndef NO_P22_BUCKET_FUSE
    mov dword [bk_fused],0
%endif
%endif
    cmp qword [experts],256
    ja .moe_topk_legacy
    cmp qword [topk],32
    ja .moe_topk_legacy
    ARG64_AT 0x00,[sroute]
    ARG64_AT 0x08,[sids]
    ARG64_AT 0x10,[sprob]
    ARG32_AT 0x18,[experts]
    ARG32_AT 0x1c,[topk]
    ARG32_AT 0x20,[expert_scale]
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp qword [batch],1
    jne .router_general
    cmp qword [experts],256
    jne .router_general
    cmp qword [topk],8
    jne .router_general
    cmp byte [use_imma],0
    je .router_general
    cmp dword [dim],1024
    jb .router_general
    test dword [dim],255
    jnz .router_general
    mov rax,[r13+EG]
    cmp dword [rax+tensor.type],12
    jne .router_general
    mov rax,[r13+EU]
    cmp dword [rax+tensor.type],12
    jne .router_general
    mov dword [route_deferred],1
    OP_EX k_router_rank256,32,256,40,1024
    jmp .moe_gu
.router_general:
%ifdef SASS_SM120
%ifndef NO_P22_BUCKET_FUSE
    ; P22: the router also builds the bucketing's block histogram when this layer
    ; takes the fast bucketing below (p22_bk_fused_ok mirrors its conditions).
    call p22_bk_fused_ok
    mov [bk_fused],eax
    test eax,eax
    jz .router_plain
    ARG64_AT 0x28,[bk_hist]
    OP_EX k_moe_router_topk_bkt,[batch],256,32,1024
    jmp .moe_gu
.router_plain:
%endif
%endif
    OP_EX k_moe_router_topk_256,[batch],256,32,1024
    jmp .moe_gu
.moe_topk_legacy:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    ARG 0,[sroute]
    ARG 1,[sids]
    ARG 2,[sprob]
    ARG 3,[experts]
    ARG 4,[topk]
    ARG 5,[expert_scale]
    OP k_moe_router_topk_sm86,1
.moe_gu:
%ifdef SASS_SM120
    mov byte [d2_shared_gu_done],0
%endif
    ; Check if Grouped MoE Tensor Core HMMA Prefill applies!
    ; Conditions: batch >= 16, experts <= 256, topk in [1..32],
    ;             EG & EU are Q4_K (12) or IQ4_XS (23), ED is Q5_K (13) or Q4_K (12),
    ;             ffwidth % 256 == 0, dim % 256 == 0.
    cmp qword [batch],16
    jb .moe_decode_gu
    cmp qword [experts],256
    ja .moe_decode_gu
    cmp qword [topk],1
    jb .moe_decode_gu
    cmp qword [topk],32
    ja .moe_decode_gu
    test dword [ffwidth],255
    jnz .moe_decode_gu
    test dword [dim],255
    jnz .moe_decode_gu
    mov rax,[r13+EG]
    mov rbx,[r13+EU]
    mov rcx,[r13+ED]
    mov edx,[rax+tensor.type]
    cmp edx,[rbx+tensor.type]
    jne .moe_decode_gu
    cmp edx,12
    je .moe_hmma_gu_ok
    cmp edx,13
    je .moe_hmma_gu_ok
    cmp edx,23
    jne .moe_decode_gu
.moe_hmma_gu_ok:
    cmp dword [rcx+tensor.type],13
    je .moe_hmma_down_ok
    cmp dword [rcx+tensor.type],12
    jne .moe_decode_gu
.moe_hmma_down_ok:

    ; === MILESTONE B2: Parallel Bucketing + Grouped MoE HMMA Prefill ===
    mov rbx,[batch]
    imul rbx,[topk]                 ; rbx = total_slots (preserved across OP_EX!)
%ifdef SASS_SM120
    cmp qword [experts],256
    ja .bk_legacy
    cmp rbx,16384
    ja .bk_legacy
    ; Zero-atomic deterministic 128-slot-block histogram -> scan -> 1-pass scatter
    lea rsi,[rbx+127]
    shr rsi,7                       ; nblk = ceil(total_slots / 128) (32 for 4096 slots!)
    push rsi                        ; save nblk
    mov dword [grid_y],1
    mov dword [grid_z],1
%ifndef NO_P22_BUCKET_FUSE
    cmp dword [bk_fused],0
    je .bk_p1
    ; P22: the router counted the blocks into bk_hist; p2z reads and zeroes it.
    ARG64_AT 0x00,[bk_hist]
    ARG64_AT 0x08,[s_exp_cnt]
    ARG64_AT 0x10,[s_exp_off]
    ARG32_AT 0x18,[experts]
    mov rax,[rsp]
    mov [args+0x1c],eax             ; nblk
    ARG64_AT 0x20,[sk_part]
    OP_EX k_moe_bucket_fast_p2z,1,256,32,2048
    jmp .bk_p3
.bk_p1:
%endif
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[sk_part]
    mov [args+0x10],ebx
    OP_EX k_moe_bucket_fast_p1,rsi,128,32,1024

    ARG64_AT 0x00,[sk_part]
    ARG64_AT 0x08,[s_exp_cnt]
    ARG64_AT 0x10,[s_exp_off]
    ARG32_AT 0x18,[experts]
    mov rax,[rsp]
    mov [args+0x1c],eax             ; nblk
    OP_EX k_moe_bucket_fast_p2,1,256,32,2048
.bk_p3:

    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[sprob]
    ARG64_AT 0x10,[sk_part]
    ARG64_AT 0x18,[s_exp_off]
    ARG64_AT 0x20,[s_sorted_tok]
    ARG64_AT 0x28,[s_sorted_slot]
    ARG64_AT 0x30,[s_sorted_prob]
    mov [args+0x38],ebx             ; total_slots
    ARG32_AT 0x3c,[topk]
    mov rcx,[topk]
    xor eax,eax
    cmp rcx,2
    jb .bkf_magic_ok
    mov rax,0x100000000
    lea rax,[rax+rcx-1]
    xor edx,edx
    div rcx
.bkf_magic_ok:
    mov [args+0x40],eax             ; topk_magic
    pop rsi                         ; nblk
    OP_EX k_moe_bucket_fast_p3,rsi,128,40,1024
    jmp .bk_done
.bk_legacy:
%endif
    ; 2a-1. Parallel 1-warp/expert histogram -> s_exp_cnt
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[s_exp_cnt]
    mov [args+0x10],ebx             ; total_slots
    ARG32_AT 0x14,[experts]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[experts]
    add rsi,3
    shr rsi,2                       ; ceil(experts / 4) CTAs (64 on 35B!)
    OP_EX k_moe_bucket_p1_cnt,rsi,128,32,1024

    ; 2a-2. 256-thread ping-pong Kogge-Stone exclusive prefix sum -> s_exp_off
    ARG64_AT 0x00,[s_exp_cnt]
    ARG64_AT 0x08,[s_exp_off]
    ARG32_AT 0x10,[experts]
    OP_EX k_moe_bucket_p2_scan,1,256,32,2048

    ; 2a-3. Parallel 1-warp/expert deterministic VOTE+POPC scatter
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[sprob]
    ARG64_AT 0x10,[s_exp_cnt]
    ARG64_AT 0x18,[s_exp_off]
    ARG64_AT 0x20,[s_sorted_tok]
    ARG64_AT 0x28,[s_sorted_slot]
    ARG64_AT 0x30,[s_sorted_prob]
    mov [args+0x38],ebx             ; total_slots
    ARG32_AT 0x3c,[experts]
    ARG32_AT 0x40,[topk]
    mov rcx,[topk]
    xor eax,eax
    cmp rcx,2
    jb .bk_magic_ok
    mov rax,0x100000000
    lea rax,[rax+rcx-1]
    xor edx,edx
    div rcx
.bk_magic_ok:
    mov [args+0x44],eax             ; topk_magic
    mov rsi,[experts]
    add rsi,3
    shr rsi,2
    OP_EX k_moe_bucket_p3_scatter,rsi,128,48,1024
.bk_done:

    ; Grouped Gate and Up share one CTA and a 16 KiB FP32 gate tile.
    mov r8,[weights]
    mov rbx,[r13+EG]
    ARG64_AT 0x00,[sup]
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9
    ARG64_AT 0x10,[sx_norm]
    WEIGHT_VA 0x18,[r13+EU]
    ARG64_AT 0x20,[s_exp_cnt]
    ARG64_AT 0x28,[s_exp_off]
    ARG64_AT 0x30,[s_sorted_tok]
    ARG32_AT 0x38,[ffwidth]
    ARG32_AT 0x3c,[dim]
    mov r9,[rbx+tensor.row]
    mov [args+0x40],r9d
    mov eax,[batch]
    imul eax,[topk]
    shr eax,6
    add eax,[experts]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],256
%ifdef SASS_SM120
    mov dword [k_regs],126          ; max R125 -> 126+2=128 -> 2 CTAs/SM (+100% occ!)
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x8000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[ffwidth]
    shr rsi,6
    mov edi,k_moe_grouped_q4k_hmma
    mov eax,k_moe_grouped_q5k_gu_hmma
    cmp dword [rbx+tensor.type],13
    cmove edi,eax
    mov eax,k_moe_grouped_iq4xs_hmma
    cmp dword [rbx+tensor.type],23
    cmove edi,eax
%ifdef SASS_SM120
%ifndef NO_MOE_Q4K_128
    ; Q4_K: 32-token passes, 32 rows of Gate and Up per CTA, 5 CTAs/SM.
    cmp dword [rbx+tensor.type],12
    jne .moe_gu_hmma_go
    mov dword [k_block_x],128
    mov dword [k_regs],92
    mov dword [k_shmem],0x3000
    mov rsi,[ffwidth]
    shr rsi,5
    mov edi,k_moe_grouped_q4k_hmma_sm120
%ifndef NO_P21_MOE_FP16X
    ; P21: FP16 sx_norm in, FP16 sup out, 6 CTAs/SM in the 100 KiB carveout.
    cmp byte [x_f16_ok],0
    je .moe_gu_hmma_go
    mov rax,[sx_norm_f16]
    mov [args+0x10],rax
    mov dword [k_regs],78
    mov dword [k_shmem],0x3800
    mov dword [k_smem_cfg],17
%ifndef NO_P22_MOE_SMEM5
    mov dword [k_shmem],0x2880      ; P22: one B tile + CTA record -> 5 CTAs/SM at 64 KiB
%endif
%ifdef P22_MOE_CFG21
    mov dword [k_smem_cfg],21
%endif
    mov edi,k_moe_grouped_q4k_hmma_sm120_f16
%endif
%endif
%endif
.moe_gu_hmma_go:
    call launch_ex

    ; 2d. Grouped Down Q5_K HMMA + Prob + Scatter -> s_moe_out
    mov r8,[weights]
    mov rcx,[r13+ED]
    ARG64_AT 0x00,[s_moe_out]
    mov r9,[rcx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9
    ARG64_AT 0x10,[sup]
    ARG64_AT 0x18,[s_sorted_slot]
    ARG64_AT 0x20,[s_exp_cnt]
    ARG64_AT 0x28,[s_exp_off]
    ARG64_AT 0x30,[s_sorted_prob]
    ARG32_AT 0x38,[dim]
    ARG32_AT 0x3c,[ffwidth]
    mov r9,[rcx+tensor.row]
    mov [args+0x40],r9d
    mov eax,[batch]
    imul eax,[topk]
    shr eax,6
    add eax,[experts]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
%ifdef SASS_SM120
    mov dword [k_regs],126          ; max R125 -> 126+2=128 -> 4 CTAs/SM (+33% occ!)
%else
    mov dword [k_regs],128
%endif
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[dim]
    shr rsi,6
    mov edi,k_moe_grouped_q5k_hmma
    mov eax,k_moe_grouped_q4k_down_hmma
%ifdef SASS_SM120
%ifndef NO_MOE_Q5K_128
    ; 32-token passes, 5 CTAs/SM.
    mov dword [k_regs],92
    mov dword [k_shmem],0x3000
    mov edi,k_moe_grouped_q5k_hmma_sm120
    mov eax,k_moe_grouped_q4k_down_hmma_sm120
%ifndef NO_P21_MOE_FP16X
    ; P21: the Gate/Up kernel above wrote sup in FP16 when it ran on sx_norm_f16
    ; (Q4_K Gate/Up only).
    cmp byte [x_f16_ok],0
    je .moe_dn_f32
    mov rdx,[r13+EG]
    cmp dword [rdx+tensor.type],12
    jne .moe_dn_f32
    mov dword [k_regs],78
    mov dword [k_shmem],0x3800
    mov dword [k_smem_cfg],26
%ifndef NO_P22_MOE_SMEM5
    mov dword [k_shmem],0x2880      ; P22: 5 CTAs/SM with 64 KiB of L1, as Gate/Up
%ifndef P22_MOE_DN_CFG26
    mov dword [k_smem_cfg],17
%endif
%endif
%ifdef P22_MOE_CFG21
    mov dword [k_smem_cfg],21
%endif
    mov edi,k_moe_grouped_q5k_hmma_sm120_f16
    mov eax,k_moe_grouped_q4k_down_hmma_sm120_f16
.moe_dn_f32:
%endif
%endif
%endif
    cmp dword [rcx+tensor.type],12
    cmove edi,eax
    call launch_ex

    ; 2e. Deterministic 128-bit Vectorized Scatter-Add: sx += (or = for Qwen4) sum_r s_moe_out[b*topk+r]
    ARG64_AT 0x00,[sx]
    ARG64_AT 0x08,[s_moe_out]
    ARG32_AT 0x10,[dim]
    ARG32_AT 0x14,[topk]
    movzx eax,byte [is_qwen4]
    mov [args+0x18],eax
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,511
    shr rsi,9
%ifdef SASS_SM120
%ifndef NO_P20_BUCKET_DELTA
    cmp qword [topk],8
    jne .scatter_any
    OP_EX k_moe_scatter_add_t8,rsi,128,64,0x400
    jmp .moe_shared
.scatter_any:
%endif
%endif
    OP_EX k_moe_scatter_add,rsi,128,32,0x400
    jmp .moe_shared

.moe_decode_gu:
    ; 2. Routed Experts Gate + Up + SwiGLU (parallel grid_y = topk!)
    mov rax,[r13+EG]
    mov rbx,[r13+EU]
    cmp dword [rax+tensor.type],23
    jne .moe_chk_q4k
    cmp dword [rbx+tensor.type],23
    jne .moe_chk_q4k
    ; Fast 4-warp/CTA IQ4_XS Gate+Up+SwiGLU (reads sx_norm ONCE!)
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9              ; w_up
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x10,[sx_norm]
    ARG64_AT 0x18,[sup]
    ARG64_AT 0x20,[sids]
    ARG32_AT 0x28,[ffwidth]
    ARG32_AT 0x2c,[dim]
    ARG32_AT 0x34,[topk]
    mov eax,[topk]
    mov [grid_y],eax
    mov eax,[batch]
    mov [grid_z],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_moe_gate_up_swiglu_iq4xs,rsi,128,64,1024
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    jmp .moe_down
.moe_chk_q4k:
    cmp dword [rax+tensor.type],12
    jne .moe_legacy_gu
    cmp dword [rbx+tensor.type],12
    jne .moe_legacy_gu
    cmp byte [use_imma],0
    je .gu_float
    cmp qword [batch],1
    jne .gu_float
    cmp dword [dim],1024
    jb .gu_float
    test dword [dim],255
    jnz .gu_float
    mov rdi,[sx_norm]
    mov ecx,[dim]
    call emit_decode_quant
    ARG64_AT 0x00,[sup]
    WEIGHT_VA 0x08,[r13+EG]
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[ffwidth]
    ARG32_AT 0x1c,[dim]
    mov rax,[r13+EG]
    ARG32_AT 0x20,[rax+tensor.row]
    WEIGHT_VA 0x28,[r13+EU]
    ARG64_AT 0x30,[imma_sc]
    ARG64_AT 0x38,[sids]
    mov eax,[topk]
    mov [grid_y],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    mov edi,k_moe_gate_up_dp4a
    cmp dword [route_deferred],0
    je .emit_quant_gu
    ARG64_AT 0x40,[sprob]
    ARG32_AT 0x48,[expert_scale]
    mov edi,k_moe_gate_up_dp4a_softmax
%ifdef SASS_SM120
%ifndef NO_D2_MOE_GU_SH
    ; D2 Cut 3: shared Q8_0 gate+up+SwiGLU runs as grid_y row 8 of the routed GU QMD.
    cmp qword [topk],8
    jne .emit_quant_gu
    cmp qword [dim],2048
    jne .emit_quant_gu
    mov rax,[ffwidth]
    cmp rax,[sharedwidth]
    jne .emit_quant_gu
    mov rax,[r13+SG]
    test rax,rax
    jz .emit_quant_gu
    cmp dword [rax+tensor.type],8
    jne .emit_quant_gu
    mov rcx,[rax+tensor.imma]
    test rcx,rcx
    jz .emit_quant_gu
    mov rbx,[r13+SU]
    test rbx,rbx
    jz .emit_quant_gu
    cmp dword [rbx+tensor.type],8
    jne .emit_quant_gu
    mov rdx,[rbx+tensor.imma]
    test rdx,rdx
    jz .emit_quant_gu
    mov eax,[rax+tensor.row]
    mov [args+0x68],eax             ; 0x1c8 sg_row_stride
    ARG64_AT 0x50,[sgate]           ; 0x1b0 sgate_va
    mov [args+0x58],rcx             ; 0x1b8 w_sg_va
    mov [args+0x60],rdx             ; 0x1c0 w_su_va
    mov dword [grid_y],9
    mov edi,k_moe_gu_shared_dp4a_softmax
    mov byte [d2_shared_gu_done],1
%ifndef NO_D5_MOE_GU_BALANCED
    ; D5 Cut 1: shared expert first (ctaid_y 0, 1; K split over a warp pair), routed y 2..9.
    test qword [ffwidth],3
    jnz .gu_no_bal
    mov dword [grid_y],10
%ifndef NO_D7_MOE_Q5K_DP4A
    ; D7 Cut 2: 32 rows per 1024-thread CTA; sup leaves as Q8_1 (int8 at [sup], (d, sum/4)
    ; per 32-row block at [sup] + D7_SUP_DS_OFF) for the DP4A Q5_K MoE down.
    mov byte [d7_q8_sup],0
    call d7_q8_down_ok
    test eax,eax
    jz .gu_q8_no
    mov byte [d7_q8_sup],1
    mov rax,[sup]
    mov [args+0x78],rax             ; 0x1d8 sup_q8_va
    add rax,D7_SUP_DS_OFF
    mov [args+0x80],rax             ; 0x1e0 sup_ds_va
    mov rsi,[ffwidth]
    shr rsi,5                       ; M / 32 CTAs (M % 32 == 0: d7_q8_down_ok)
%ifndef NO_D7_ROUTER_IN_MOE_GU
    cmp byte [d7_gu_ranks],0
    je .gu_q8_plain
    mov byte [d7_gu_ranks],0
    ARG64_AT 0x70,[sroute]          ; 0x1d0 sroute_va: the routed CTAs rank it
    OP_EX k_moe_gu_q8out_rank,rsi,1024,60,0x2000
    mov dword [grid_y],1
    jmp .moe_down
.gu_q8_plain:
%endif
    OP_EX k_moe_gu_q8out,rsi,1024,60,0x2000
    mov dword [grid_y],1
    jmp .moe_down
.gu_q8_no:
%endif
%ifndef NO_D7_ROUTER_IN_MOE_GU
    cmp byte [d7_gu_ranks],0
    je .gu_bal_plain
    mov byte [d7_gu_ranks],0
    ARG64_AT 0x70,[sroute]          ; 0x1d0 sroute_va: the routed CTAs rank it
    OP_EX k_moe_gu_shared_dp4a_bal_rank,rsi,128,60,0x800
    mov dword [grid_y],1
    jmp .moe_down
.gu_bal_plain:
%endif
    OP_EX k_moe_gu_shared_dp4a_bal,rsi,128,60,1024
    mov dword [grid_y],1
    jmp .moe_down
.gu_no_bal:
%endif
%ifndef NO_D4_MOE_GU_L1P2
    ; D4 Cut 5: routed rows in two register slots (Gate, Up, X), X a plain per-lane LDG.
    OP_EX k_moe_gu_shared_dp4a_l1p2,rsi,128,60,1024
    mov dword [grid_y],1
    jmp .moe_down
%endif
%ifndef NO_D3_MOE_GU_SMEM
    ; D3 Cut 5: routed rows take X from SMEM, Gate and Up two superblocks ahead (dim == 2048).
    OP_EX k_moe_gu_shared_dp4a_smem,rsi,128,70,0xc00
    mov dword [grid_y],1
    jmp .moe_down
%endif
%endif
%endif
.emit_quant_gu:
%ifdef SASS_SM120
    OP_EX edi,rsi,128,52,1024
%else
    OP_EX edi,rsi,128,56,1024
%endif
    mov dword [grid_y],1
    jmp .moe_down
.gu_float:
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9              ; w_up
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x10,[sx_norm]
    ARG64_AT 0x18,[sup]
    ARG64_AT 0x20,[sids]
    ARG32_AT 0x28,[ffwidth]
    ARG32_AT 0x2c,[dim]
    ARG32_AT 0x34,[topk]
    mov eax,[topk]
    mov [grid_y],eax
    mov eax,[batch]
    mov [grid_z],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_moe_gate_up_swiglu_q4k,rsi,128,64,1024
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    jmp .moe_down

.moe_legacy_gu:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rdx,[r13+EU]
    mov rcx,[r13+EG]
    mov eax,[rdx+tensor.type]
    cmp eax,[rcx+tensor.type]
    jne .mixed_gate_up
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args+80],rax
    GEMV [r13+EG],[sx_norm],[sup],[topk],1,1,expert_gate_up_types
    jmp .moe_down
.mixed_gate_up:
    GEMV [r13+EG],[sx_norm],[sgate],[topk],1,1
    GEMV [r13+EU],[sx_norm],[sup],[topk],1,1
    mov rax,[ffwidth]
    imul rax,[topk]
    mov [temp],rax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]

.moe_down:
    ; 3. Routed Experts Down + Weighted Accumulate directly into sx!
    mov rax,[r13+ED]
    cmp dword [rax+tensor.type],13
    je .moe_down_fast
    cmp dword [rax+tensor.type],12
    jne .moe_legacy_down
.moe_down_fast:
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_down (Q5_K or Q4_K)
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x08,[sup]
    ARG64_AT 0x10,[sx]              ; add_res=1 directly into sx!
    ARG64_AT 0x18,[sids]
    ARG64_AT 0x20,[sprob]
    ARG32_AT 0x28,[dim]
    ARG32_AT 0x2c,[ffwidth]
    ARG32_AT 0x34,[topk]
    mov dword [args+0x38],1         ; add_res = 1!
    cmp byte [is_qwen4],0
    je .moe_down_res_ok
    mov dword [args+0x38],0         ; Qwen4: write routed output cleanly to sx
.moe_down_res_ok:
%ifdef SASS_SM120
%ifndef NO_D2_MOE_DOWN_SH
    ; D2 Cut 2: shared-expert down rides the routed down QMD (sgate is ready: Cut 3).
    cmp byte [d2_shared_gu_done],0
    je .moe_down_plain
    cmp qword [batch],1
    jne .moe_down_plain
    cmp byte [is_qwen4],0
    jne .moe_down_plain
    mov rcx,[r13+ED]
    cmp dword [rcx+tensor.type],13
    jne .moe_down_plain
    cmp qword [ffwidth],512
    jne .moe_down_plain
    cmp qword [topk],32
    ja .moe_down_plain
    mov rcx,[r13+SD]
    test rcx,rcx
    jz .moe_down_plain
    cmp dword [rcx+tensor.type],8
    jne .moe_down_plain
    cmp dword [rcx+tensor.k],512
    jne .moe_down_plain
    mov eax,[rcx+tensor.n]
    cmp eax,[dim]
    jne .moe_down_plain
    mov rdx,[rcx+tensor.imma]
    test rdx,rdx
    jz .moe_down_plain
    mov eax,[rcx+tensor.row]
    cmp eax,544
    jne .moe_down_plain
    mov [args+0x58],eax             ; 0x1b8 sd_row_stride
    mov [args+0x48],rdx             ; 0x1a8 w_sd_va (planar)
    ARG64_AT 0x40,[sgate]           ; 0x1a0
    ARG64_AT 0x50,[ssroute]         ; 0x1b0
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,3
    shr rsi,2
%ifndef NO_D4_MOE_DOWN_2W
    ; D4 Cut 3: topk == 8, N == 2048: two warps per row (ranks 0..3 / 4..7), 1024 CTAs.
    cmp qword [topk],8
    jne .moe_down_sh_no2w
    cmp qword [dim],2048
    jne .moe_down_sh_no2w
%ifndef NO_D7_MOE_Q5K_DP4A
    ; D7 Cut 2: sup arrived as Q8_1 (k_moe_gu_q8out): Q5_K x Q8_1 DP4A down.
    cmp byte [d7_q8_sup],0
    je .moe_down_f32
    mov byte [d7_q8_sup],0
    mov rax,[sup]
    add rax,D7_SUP_DS_OFF
    mov [args+0x60],rax             ; 0x1c0 xd_va (sup_ds); 0x168 x_va = sup_q8
    mov esi,1024
%ifndef NO_D8_ROUTER_FAST
    ; D8 Cut 1: shared expert's row loads after the routed experts', Q5_K loads .EF.
    OP_EX k_moe_down_q5k_q8_shared_2w_ef,rsi,128,62,0x800
%else
    OP_EX k_moe_down_q5k_q8_shared_2w,rsi,128,62,0x800
%endif
    jmp .moe_down_sh_end
.moe_down_f32:
%endif
%ifndef NO_D5_MOE_DOWN_4W
    ; D5 Cut 2: four warps per row (two ranks each, warps 2/3 the shared halves), 2048 CTAs.
    mov esi,2048
    OP_EX k_moe_down_q5k_shared_4w,rsi,128,46,0x800
    jmp .moe_down_sh_end
%endif
    mov esi,1024
    OP_EX k_moe_down_q5k_shared_2w,rsi,128,62,0x800
    jmp .moe_down_sh_end
.moe_down_sh_no2w:
%endif
%ifndef NO_D3_MOE_DOWN_4W
    ; D3 Cut 4: topk == 8: ranks unrolled, three experts' rows in flight per warp.
    cmp qword [topk],8
    jne .moe_down_sh_d2
    OP_EX k_moe_down_q5k_shared_pf,rsi,128,124,1024
    jmp .moe_down_sh_done
.moe_down_sh_d2:
%endif
    OP_EX k_moe_down_q5k_shared_accum,rsi,128,90,1024
%ifndef NO_D3_MOE_DOWN_4W
.moe_down_sh_done:
%endif
%ifndef NO_D4_MOE_DOWN_2W
.moe_down_sh_end:
%endif
    mov byte [d2_shared_gu_done],0
    jmp .next_layer
.moe_down_plain:
%endif
%endif
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,3
    shr rsi,2
    mov rcx,[r13+ED]
    mov edi,k_moe_down_q5k_accum
    mov eax,k_moe_down_q4k_accum
    cmp dword [rcx+tensor.type],12
    cmove edi,eax
%ifdef SASS_SM120
    OP_EX edi,rsi,128,62,1024
%else
    OP_EX edi,rsi,128,64,1024
%endif
    jmp .moe_shared

.moe_legacy_down:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    ARG 10,[sprob]
    cmp byte [is_qwen4],0
    je .moe_leg_add
    GEMV [r13+ED],[sup],[sx],[topk],[topk],1,expert_down_types
    jmp .moe_shared
.moe_leg_add:
    GEMV [r13+ED],[sup],[srouted],[topk],[topk],1,expert_down_types
    mov rcx,[dim]
    imul rcx,[batch]
    mov rdi,[sx]
    mov rsi,[srouted]
    mov rdx,[sx]
    call emit_vec_add

.moe_shared:
%ifdef PROFILE_QMD
    mov dword [profile_group],0x80000000
%endif
%ifdef SASS_SM120
    cmp byte [d2_shared_gu_done],0
    je .sh_run_gu
    mov byte [d2_shared_gu_done],0
    jmp .sh_down
.sh_run_gu:
%endif
    ; 4. Shared Expert Gate + Up + SwiGLU -> sgate
    cmp qword [batch],16
    jae .sh_legacy_gu               ; Use HMMA Tensor Core GEMM for prefill!
    mov rax,[r13+SG]
    mov rbx,[r13+SU]
    cmp dword [rax+tensor.type],8
    jne .sh_legacy_gu
    cmp dword [rbx+tensor.type],8
    jne .sh_legacy_gu
    test dword [dim],255
    jnz .sh_legacy_gu
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9
    mov r9,[rax+tensor.row]
    mov [args+0x20],r9d
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x28],r9
    ARG64_AT 0x08,[sx_norm]
    ARG64_AT 0x10,[sgate]
    ARG32_AT 0x18,[sharedwidth]
    ARG32_AT 0x1c,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    cmp qword [batch],1
    jne .sh_float
    cmp dword [dim],2048
    jne .sh_float
    mov rax,[sx_norm]
    cmp rax,[decode_q_input]
    jne .sh_float
    mov rax,[r13+SG]
    mov rax,[rax+tensor.imma]
    test rax,rax
    jz .sh_float
    mov [args+0x00],rax
    ARG64_AT 0x28,[rbx+tensor.imma]
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    OP_EX k_shared_gu_q8_dp4a,[sharedwidth],128,48,1024
    jmp .sh_down
.sh_float:
    ; 4-warp/row for sharedwidth=512 (2048 warps = 25 warps/SM) when dim>=1024!
    cmp qword [dim],1024
    jb .sh_gu_1w
    OP_EX k_gemv_q8_swiglu_4w,[sharedwidth],128,64,1024
    jmp .sh_down
.sh_gu_1w:
    mov rsi,[sharedwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_gemv_q8_swiglu_1w,rsi,128,64,1024
    jmp .sh_down

.sh_legacy_gu:
%ifdef SASS_SM120
%ifndef NO_P20_SHARED_GU
    ; P20: Gate and Up as one M = 2 S GEMM into sup ([B, Gate | Up]), then SwiGLU
    ; packed straight to the down projection's Q8_0 input.
    call p20_sgu_ok
    test rax,rax
    jz .sh_gu_sep
    mov rsi,[r13+SG]
    mov ecx,[sharedwidth]
    add ecx,ecx
    mov rdx,[sup]
    mov byte [p20_force],2
    call p20_pair_gemm_force
    mov rax,[sgate]
    mov [imma_input],rax            ; the down GEMM's x: packed below, sgate stays unwritten
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    ARG64_AT 0x10,[sup]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x18],rax
    ARG32_AT 0x20,[sharedwidth]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[batch]
    add esi,127
    and esi,-128
    OP_EX k_swiglu_quant_q8_batch,rsi,256,32,1024
    mov eax,[batch]
    mov [grid_y],eax
    jmp .sh_down
.sh_gu_sep:
%endif
%endif
    mov rdi,[r13+SG]
    mov rsi,[sx_norm]
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+SU]
    mov rsi,[sx_norm]
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rax,[sharedwidth]
    mov [temp],rax
    mov eax,[batch]
    mov [grid_y],eax
%ifdef SASS_SM120
    test dword [temp],3
    jnz .sh_swiglu_slow
    ARG64_AT 0x00,[sgate]
    ARG64_AT 0x08,[sgate]
    ARG64_AT 0x10,[sup]
    ARG32_AT 0x18,[temp]
    mov rsi,[temp]
    add rsi,1023
    shr rsi,10
    mov dword [grid_z],1
    OP_EX k_swiglu_batch_f32,rsi,256,32,1024
    jmp .sh_down
.sh_swiglu_slow:
%endif
    VECTOR k_swiglu,[sup],[sgate],[sgate],[temp],[temp]

.sh_down:
    ; 5. Shared Expert Down * sigmoid(ssroute) + fused residual add directly into sx!
    mov rdi,[r13+SD]
    mov rsi,[sgate]
    mov rdx,[sx]
    mov ecx,3                       ; flags = add_res | mul_sigmoid(ssroute)!
    mov r8,[ssroute]
    xor r9d,r9d                     ; K=512 -> 1-warp/row 2-stage pipelined!
    call emit_fast_gemv
    cmp byte [is_qwen4],0
    je .next_layer
    mov rdi,[sR]
    mov rsi,[sx]
    mov rdx,[s_hc_inj]
    call emit_hc_write

.next_layer:
%ifdef PROFILE_QMD
    mov dword [profile_group],0
%endif
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit final RMSNorm + LM head + fast 2-stage Argmax (reads RDI = head_in VA).
emit_project_head:
    mov qword [batch],1
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp byte [is_qwen4],0
    je .ph_q35
    mov rsi,[out_hc_norm]
    mov rdx,[out_hc_down]
    mov rcx,[out_hc_up]
    xor r8d,r8d
    mov r9,[snorm]
    call emit_hc_read
    jmp .ph_lm
.ph_q35:
    mov rsi,[final_norm]
    mov rdx,[snorm]
    mov ecx,1
    call emit_rmsnorm
.ph_lm:
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    jmp emit_fast_gemv

%ifdef SASS_SM120
; Greedy head: final norm + LM head + argmax (RDI = head input, as emit_project_head).
; D4 Cut 6 (-DNO_D4_LMHEAD_ARGMAX): a Q6_K LM head runs as one persistent QMD that
; keeps the argmax in registers (k_matvec_q6_k_q8_1_argmax): no logits write, no
; k_argmax_fast_p1/p2. Sampling and --dump-logits use emit_project_head unchanged.
emit_head_argmax:
%ifndef NO_D4_LMHEAD_ARGMAX
    mov eax,[temperature]
    test eax,0x7fffffff             ; sampling requires full vocabulary logits in [logits]
    jnz .plain
    cmp byte [is_qwen4],0
    jne .plain
    cmp byte [use_imma],0
    je .plain
    mov rax,[lm_head]
    cmp dword [rax+tensor.type],14
    jne .plain
    test dword [rax+tensor.k],255
    jnz .plain
    mov qword [batch],1
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[final_norm]
    mov rdx,[snorm]
    mov ecx,1
    call emit_rmsnorm
    mov rdi,[snorm]
    mov rax,[lm_head]
    mov ecx,[rax+tensor.k]
    call emit_decode_quant
    mov dword [grid_y],1
    mov dword [grid_z],1
    ARG64_AT 0x00,[logits]
    WEIGHT_VA 0x08,[lm_head]
    ARG64_AT 0x10,[imma_q]
    mov rax,[lm_head]
    mov ecx,[rax+tensor.n]
    mov [args+0x18],ecx             ; M (vocab)
    mov ecx,[rax+tensor.k]
    mov [args+0x1c],ecx             ; K
    mov ecx,[rax+tensor.row]
    mov [args+0x20],ecx             ; row_stride
    mov dword [args+0x24],0
    ARG64_AT 0x28,[imma_sc]
    ARG64_AT 0x30,[logits]          ; scratch for the per-CTA winners
    mov rax,[ctrl]
    add rax,0x300c
    mov [args+0x38],rax             ; out token id (emit_argmax's slot)
    mov rax,[sk_ctr]
    add rax,0x3fc8
    mov [args+0x40],rax             ; self-resetting CTA counter
%ifndef NO_D5_LMHEAD_46R
    ; D5 Cut 5: 46 registers, G = 10 CTAs per SM x 170 SMs.
    mov dword [args+0x48],1700
    OP_EX k_matvec_q6_k_q8_1_argmax46,1700,128,46,1024
%else
    mov dword [args+0x48],1360      ; G: 8 CTAs per SM x 170 SMs (56 registers)
    OP_EX k_matvec_q6_k_q8_1_argmax,1360,128,56,1024
%endif
    ret
.plain:
%endif
    call emit_project_head
    jmp emit_argmax
%endif

emit_argmax:
%ifdef SASS_SM120
    mov rdi,[ctrl]
    add rdi,0x300c
%else
    mov rdi,[state_va]
    add rdi,12
%endif
emit_argmax_at:
    mov rsi,[logits]
emit_argmax_from:
    push rdi
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov [args+0x00],rsi
    ARG64_AT 0x08,[sgate]
    ARG32_AT 0x10,[vocab]
    OP_EX k_argmax_fast_p1,128,256,32,1024
    ARG64_AT 0x00,[sgate]
    pop rax
    mov [args+0x08],rax
    mov dword [args+0x10],128
    OP_EX k_argmax_fast_p2,1,128,32,1024
    ret

; Build a reusable single-submit graph for the current attention geometry.
build_decode_graph:
    cmp qword [position],1024
    setae byte [dec_long]
    mov rax,[dec_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov qword [batch],1
    mov rdi,[state_va]              ; token_id lives at [state_va + 0]!
    call emit_forward_layers
    mov rax,[pending]
    mov [dec_fwd_cnt],rax
    mov rdi,[sx]                    ; single-token hidden state at [sx]
    cmp byte [is_qwen4],0
    je .bdg_hi
    mov rdi,[sR]                    ; Qwen4: 4-stream residual at [sR]
.bdg_hi:
%ifdef SASS_SM120
    call emit_head_argmax
%else
    call emit_project_head
    call emit_argmax
%endif
    call bake_decode_pool
    cmp byte [mtp_ready],0
    je .bdg_done
    call build_mtp_graphs
.bdg_done:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    ret

; Fast single-token decode + argmax in ONE BAR0 doorbell ring!
; EDI = input token ID -> returns EAX = next greedy token ID.
decode_step_and_head:
    mov eax,edi
    cmp rax,[vocab]
    jae bad_vocab
    cmp byte [mtp_ready],0
    je .single
    cmp dword [temperature],0
    jne .single
    jmp mtp_decode_step_and_head
.single:
    mov eax,edi
    mov rcx,[position]
    inc rcx
    cmp rcx,[max_seq]
    ja .capacity
    mov rdx,[state_va]
    mov [rdx],eax                   ; state[0] = token_id
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov dword [rdx+8],1             ; state[8] = batch = 1
    mov qword [batch],1
    cmp byte [is_qwen4],0
    je .dec_no_ple
    sub rsp,16
    mov [rsp],eax
    mov rsi,rsp
    mov edx,1
    call qwen4_ple_stage
    add rsp,16
.dec_no_ple:
    call compute_rope_angles
    sfence
    mov edi,1                       ; run full forward + head + argmax!
    call run_decode_pool
    inc qword [position]
    mov rax,[sx]
    cmp byte [is_qwen4],0
    je .dec_hi
    mov rax,[sR]
.dec_hi:
    mov [head_in],rax
%ifdef SASS_SM120
    mov rdx,[ctrl]
    mov eax,[rdx+0x300c]            ; winning token ID from GPU (sysmem, zero BAR read!)
%else
    mov rdx,[state_va]
    mov eax,[rdx+12]                ; winning token ID from GPU!
%endif
    ret
.capacity:
    lea rdi,[seq_err]
    jmp fatal

; Process a chunk at the current absolute position. RSI = host token IDs,
; EDX = token count. Uses persistent dec_pool when EDX == 1!
forward:
    test edx,edx
    jz bad_shape
    cmp edx,CHUNK
    ja bad_shape
    xor ecx,ecx
.ids:
    mov eax,[rsi+rcx*4]
    cmp rax,[vocab]
    jae bad_vocab
    inc ecx
    cmp ecx,edx
    jb .ids
    mov [batch],rdx
    mov [mtp_fwd_ids],rsi
    mov [mtp_fwd_n],edx
    cmp byte [mtp_ready],0
    je .fwd_no_mtp_sync
    push rsi
    push rdx
    call mtp_sync_before_forward
    pop rdx
    pop rsi
    mov [batch],rdx
.fwd_no_mtp_sync:
    mov rax,[position]
    add rax,rdx
    cmp rax,[max_seq]
    ja .capacity

    cmp byte [is_qwen4],0
    je .fwd_no_ple
    push rsi
    push rdx
    call qwen4_ple_stage
    pop rdx
    pop rsi
.fwd_no_ple:
%ifdef PROFILE_SINGLE
    jmp .dynamic_batch              ; include one-token layer times in the trace
%else
    cmp edx,1
    jne .dynamic_batch
%endif
    ; Fast path: single-token forward via pre-baked persistent dec_pool!
    mov eax,[rsi]
    mov rdx,[state_va]
    mov [rdx],eax                   ; state[0] = token_id
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov dword [rdx+8],1
    call compute_rope_angles
    sfence
    xor edi,edi                     ; forward only (head_in = sx)
    call run_decode_pool
    inc qword [position]
    mov rax,[sx]
    cmp byte [is_qwen4],0
    je .fwd1_hi
    mov rax,[sR]
.fwd1_hi:
    mov [head_in],rax
    cmp byte [mtp_ready],0
    je .fwd1_ret
    jmp mtp_after_forward
.fwd1_ret:
    ret

.dynamic_batch:
    mov rdi,[token_ids_va]
    mov rcx,rdx
    rep movsd
    mov rdx,[state_va]
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov eax,[batch]
    mov [rdx+8],eax                 ; state[8] = batch
    call compute_rope_angles
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
%ifdef PROFILE_QMD
    mov edi,k_profile_marker
    mov esi,1
    call launch
%endif
    mov rdi,[token_ids_va]
    call emit_forward_layers
    mov rax,[batch]
    add [position],rax
    dec rax
    cmp byte [is_qwen4],0
    je .fwdb_q35
    imul rax,[hc_dim]
    shl rax,2
    add rax,[sR]
    jmp .fwdb_hi
.fwdb_q35:
    imul rax,[dim]
    shl rax,2
    add rax,[sx]
.fwdb_hi:
    mov [head_in],rax
    call flush_graph
    cmp byte [mtp_ready],0
    je .fwdb_ret
    jmp mtp_after_forward
.fwdb_ret:
    ret
.capacity:
    lea rdi,[seq_err]
    jmp fatal

project_head:
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[head_in]
    jmp emit_project_head

greedy_head:
%ifdef SASS_SM120
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[head_in]
    call emit_head_argmax
%else
    call project_head
    call emit_argmax
%endif
    call flush_graph
%ifdef SASS_SM120
    mov rdx,[ctrl]
    mov eax,[rdx+0x300c]
%else
    mov rdx,[state_va]
    mov eax,[rdx+12]
%endif
    ret

; Preserve the tensor pointers across the quantizer for multi-projection decode.
quant_multi_input:
    cmp byte [use_imma],0
    je .done
    test dword [dim],1023
    jnz .done
    push rax
    push rcx
    push rdx
    mov rdi,[sx_norm]
    mov ecx,[dim]
    call emit_decode_quant
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    pop rdx
    pop rcx
    pop rax
.done:
    ret

emit_decode_quant:
    ; RDI is the FP32 input and ECX is the number of elements.
    cmp rdi,[decode_q_input]
    je .done
    mov [decode_q_input],rdi
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov [args+0x10],rdi
    mov [args+0x18],ecx
    mov esi,ecx
    shr esi,8
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_quant_q8_1_vec,rsi,256,32,1024
.done:
    ret

; Each IMMA row holds K signed bytes followed by K/32 FP16 scales.
prepare_imma_weights:
    xor r12d,r12d
    xor r15d,r15d
    mov r13,tensor_index
.size:
    cmp dword [r13+tensor.type],8
    jne .next
    cmp dword [r13+tensor.experts],1
    jne .next
    cmp dword [r13+tensor.k],4096
    ja .next
    test dword [r13+tensor.k],255
    jnz .next
    mov rax,[r13+tensor.name]
    cmp qword [rax],4
    jb .next
    cmp dword [rax+8],'blk.'
    jne .next
    inc r15
    mov [r13+tensor.imma],r15       ; offset plus one distinguishes first tensor
    dec r15
    add r15,[r13+tensor.bytes]
%ifdef SASS_SM120
    ; D6 Cut 1b reads planar rows with 32-byte loads: keep every copy 32-byte aligned.
    add r15,31
    and r15,~31
%endif
.next:
    add r13,tensor_size
    inc r12
    cmp r12,[tensor_count]
    jb .size
    test r15,r15
    jz .done
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov r14,rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
    mov r13,tensor_index
.pack:
    mov rax,[r13+tensor.imma]
    test rax,rax
    jz .advance
    lea rax,[r14+rax-1]
    mov [r13+tensor.imma],rax
    mov [args+0x00],rax
    mov rax,[r13+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    ARG32_AT 0x10,[r13+tensor.k]
    ARG32_AT 0x14,[r13+tensor.row]
    mov eax,[r13+tensor.n]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[r13+tensor.k]
    shr esi,8
    OP_EX k_q8_planar,rsi,256,32,1024
.advance:
    add r13,tensor_size
    inc r12
    cmp r12,[tensor_count]
    jb .pack
%ifdef SASS_SM120
%ifndef NO_P20_AB_FUSE
    mov esi,ALPHA
    mov edx,BETA
    mov ecx,AB_IMMA
    call pair_imma_weights
%endif
%ifndef NO_P20_SHARED_GU
    mov esi,SG
    mov edx,SU
    mov ecx,SGU_IMMA
    call pair_imma_weights
%endif
%endif
    call flush_graph
.done:
    ret
%ifdef SASS_SM120
%ifndef NO_D3_ROUTER_FP16
; D3 Cut 1: an exact BF16 copy of every layer's ROUTER and SROUTER (F32, K = 2048), its VA
; in tensor.imma (no F32 path reads imma). Taken only when every weight's low 16 bits are
; zero, as in the BF16-origin Qwen3.5-35B-A3B checkpoints, so BF16 -> F32 is exact and the
; decode logits do not change. Any other model keeps tensor.imma = 0 and the F32 router.
d3_prepare_router_bf16:
    push r12
    push r13
    push r14
    push r15
    cmp qword [experts],256
    jne .done
    cmp qword [dim],2048
    jne .done
    cmp byte [is_qwen4],0
    jne .done
    mov r14,0x0000ffff0000ffff
    xor r12d,r12d
    lea r13,[layers]
.scan:
    mov rdx,[r13+ROUTER]
    mov ecx,256
    call d3_router_exact
    jc .done
    mov rdx,[r13+SROUTER]
    mov ecx,1
    call d3_router_exact
    jc .done
    add r13,320
    inc r12
    cmp r12,[nlayer]
    jb .scan
    mov rdi,[nlayer]
    imul rdi,rdi,1048576+4096
    xor esi,esi
    call alloc_checked
    mov [router_bf16_base],rax
    mov r15,rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    xor r12d,r12d
    lea r13,[layers]
.pack:
    mov r14,[r13+ROUTER]
    mov esi,256                     ; 256 x 2048 floats, 2048 per CTA
    call d3_router_emit
    add r15,1048576
    mov r14,[r13+SROUTER]
    mov esi,1
    call d3_router_emit
    add r15,4096
    add r13,320
    inc r12
    cmp r12,[nlayer]
    jb .pack
    call flush_graph
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; RDX = tensor, ECX = rows, R14 = low-half-word mask. CF = 0 for an F32 [rows x 2048]
; tensor whose every element has zero low 16 bits.
d3_router_exact:
    test rdx,rdx
    jz .bad
    cmp dword [rdx+tensor.type],0
    jne .bad
    cmp dword [rdx+tensor.k],2048
    jne .bad
    cmp [rdx+tensor.n],ecx
    jne .bad
    shl ecx,13                      ; rows * 2048 * 4
    cmp [rdx+tensor.bytes],rcx
    jne .bad
    shr ecx,3
    mov rsi,[data_base]
    add rsi,[rdx+tensor.offset]
.lp:
    test [rsi],r14
    jnz .bad
    add rsi,8
    dec ecx
    jnz .lp
    clc
    ret
.bad:
    stc
    ret

; R14 = tensor, ESI = grid, R15 = BF16 destination; sets tensor.imma.
d3_router_emit:
    mov [args+0x00],r15
    mov rax,[r14+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_f32_to_bf16,rsi,256,20,1024
    ret
%endif
%endif
%include "host_qwen4.asm"
