bits 64
default rel
%define CHUNK 512
%include "p20_flags.inc"
%include "nvrm_consts.inc"
extern gpu_init,gpu_alloc,gpu_fill_qmd_base,gpu_submit_compute,gpu_wait_u64,gpu_dma_copy
%ifdef SASS_SM120
extern gpu_qmd_to_v5
%endif
extern sys_openat_ro,sys_close,sys_fstat,sys_mmap_file,sys_write_all
extern write_f64_2dp,parse_f32,exp_f64
extern sys_write_str,sys_print_u64,str_eq,str_len,parse_u64,sys_clock_ns
extern sass_begin,sass_end
%ifdef PROFILE_QMD
extern k_profile_marker
%endif
%macro DECLARE_TYPES 1
extern %1 %+ _f32,%1 %+ _f16,%1 %+ _q8,%1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k,%1 %+ _iq4xs,%1 %+ _bf16
%endmacro
DECLARE_TYPES k_gemv
DECLARE_TYPES k_embed
DECLARE_TYPES k_moe_expert_gate_up_swiglu
DECLARE_TYPES k_moe_expert_down_accum
extern k_argmax_tiles,k_argmax_token,k_l2_128,k_norm,k_add,k_swiglu,k_attn_gate,k_shared_gate,k_conv4,k_delta128
extern k_moe_router_topk_sm86,k_rope,k_attn128,k_attn256
extern k_embed_q8_fast,k_gemv_q8_1w,k_gemv_q8_4w,k_gemv_q8_swiglu_1w,k_gemv_q8_swiglu_4w
extern k_gemv_q4k_1w,k_moe_gate_up_swiglu_q4k,k_moe_down_q5k_accum,k_moe_down_q4k_accum,k_gemv_q6k_1w,k_gemv_f32_4w
extern k_rmsnorm_256,k_conv4_l2_fused,k_delta128_fast,k_rmsnorm_swiglu_heads
extern k_quant_q8_1_vec,k_matvec_q6_k_q8_1,k_moe_gate_up_dp4a,k_moe_gate_up_dp4a_softmax
extern k_flash256_half
extern k_gemv_q8_planar
extern k_shared_gu_q8_dp4a
extern k_router_rank256,k_router_gemv2048
extern k_gemv_q8_dp4a,k_norm_quant256
extern k_qk_norm_rope_kv_half,k_attn_gate_128_half,k_attn_gate_256_half,k_attn_gate_256_prefill_half
extern k_qk_norm_rope_kv,k_attn_gate_128,k_attn_gate_256
extern k_argmax_fast_p1,k_argmax_fast_p2,k_vec_add_128,k_moe_router_topk_256
extern k_gemm_imma_16x16_sk4_q8_0
extern k_q8_planar
extern k_quant_q8_batch,k_gemm_imma_q8_0,k_gemm_imma_64x128_q8_0
extern k_gemm_q8_0_hmma_sm86,k_gemm_f32_hmma_sm86,k_gemm_q5k_hmma_sm86,k_gemm_q6k_hmma_sm86,k_gemm_bf16_hmma_sm86
extern k_attn_gate_256_stripes,k_attn_merge_stripes
extern k_moe_bucket_512,k_moe_grouped_q4k_hmma,k_moe_grouped_q5k_gu_hmma,k_moe_grouped_iq4xs_hmma,k_moe_grouped_q5k_hmma,k_moe_grouped_q4k_down_hmma,k_moe_scatter_add
extern k_moe_bucket_p1_cnt,k_moe_bucket_p2_scan,k_moe_bucket_p3_scatter
extern k_delta_gates_precompute,k_delta128_prefill,k_attn_gate_256_prefill
extern k_hc_broadcast,k_hc_norm4,k_hc_down_silu,k_hc_gate_mean,k_hc_write
extern k_ple_gate_bcast,k_ple_conv_add,k_moe_gate_up_swiglu_iq4xs,k_mtp_eh_combine,k_rmsnorm_sigmoid_heads
extern k_gemv_q5k_1w,k_mtp_pack_eh,k_vram_copy_128
extern k_gemv_q8_b4,k_gemv_q5k_b4,k_gemv_q6k_b4,k_gemv_q8_b2,k_gemv_q5k_b2,k_gemv_q6k_b2
%ifdef SASS_SM120
extern k_gemm_q4k_hmma_sm86,k_delta128_prefill_c4,k_delta128_prefill_c2,k_swiglu_batch_f32
extern k_gemm_q4k_hmma_sk,k_gemm_q5k_hmma_sk,k_gemm_q6k_hmma_sk,k_gemm_f32_hmma_sk
extern k_moe_bucket_fast_p1,k_moe_bucket_fast_p2,k_moe_bucket_fast_p3
%ifndef NO_IMMA_SK
extern k_gemm_imma_64x128_sk_q8_0
%endif
%ifndef NO_DELTA_WY
extern k_delta_gates_log_precompute,k_delta_chunk_prep,k_delta_chunk_state
%endif
%ifndef NO_MOE_Q4K_128
extern k_moe_grouped_q4k_hmma_sm120
%endif
%ifndef NO_MOE_Q5K_128
extern k_moe_grouped_q5k_hmma_sm120,k_moe_grouped_q4k_down_hmma_sm120
%endif
%ifndef NO_P20_RMS_QUANT
extern k_rmsnorm_quant_q8_batch
%endif
%ifndef NO_P20_SHARED_GU
extern k_swiglu_quant_q8_batch
%endif
%ifndef NO_P20_ROUTER_F16
extern k_f32_to_f16,k_gemm_f16w_hmma_sk
%endif
%ifndef NO_P20_BUCKET_DELTA
extern k_moe_scatter_add_t8
%endif
%ifndef NO_P21_MOE_FP16X
extern k_moe_grouped_q4k_hmma_sm120_f16,k_moe_grouped_q5k_hmma_sm120_f16
extern k_moe_grouped_q4k_down_hmma_sm120_f16
%endif
%ifndef NO_P21_ROUTER_F16X
extern k_gemm_f16wx_hmma_sk
%endif
%ifndef NO_P21_IMMA_MULTI
extern k_gemm_imma_64x128_multi_q8_0
%endif
%ifndef NO_P22_SHARED_NOSK
extern k_gemm_imma_64x128_sig_q8_0
%endif
%ifndef NO_P22_FLASH_PF
extern k_flash256_half_pf
%endif
%ifndef NO_P22_BUCKET_FUSE
extern k_moe_router_topk_bkt,k_moe_bucket_fast_p2z
%endif
%ifndef NO_P23_RMS_SWIGLU_Q8
extern k_rmsnorm_swiglu_heads_q8_batch
%endif
%ifndef NO_P23_ROUTER_NOSK
extern k_gemm_f16wx_hmma_router
%endif
%ifndef NO_P23_FLASH_4W
extern k_flash256_half_4w
%endif
extern k_router_gemv2048_rank,k_moe_down_q5k_shared_accum,k_moe_gu_shared_dp4a_softmax,k_delta128_dec,k_gemv_q8_dp4a_k4096,k_router_norm_gemv2048_rank
extern k_rmsnorm_swiglu_heads_q8_1,k_attn_gate_256_half_q8_1,k_attn_merge_stripes_q8_1,k_conv4_l2_dec
extern k_gemv_q8_dp4a_k2048,k_gemv_q8_dp4a_k4096_2w,k_gemv_q8_dp4a_k4096_4w,k_moe_down_q5k_shared_pf,k_moe_gu_shared_dp4a_smem
extern k_f32_to_bf16,k_router_bf16_gemv2048
extern k_moe_down_q5k_shared_2w,k_router_norm_bf16_rank,k_router_bf16_rank,k_router_norm_bf16
extern k_gemv_q8_dp4a_k2048_l1,k_gemv_q8_dp4a_k4096_l1,k_moe_gu_shared_dp4a_l1p2
extern k_delta128_conv4_dec,k_rmsnorm_swiglu_heads_q8_1_cs,k_matvec_q6_k_q8_1_argmax
extern k_moe_gu_shared_dp4a_bal,k_moe_down_q5k_shared_4w,k_router_norm_bf16_rank_pf,k_delta128_conv4_smem,k_matvec_q6_k_q8_1_argmax46,k_gemv_q8_dp4a_k4096_l1w2
%ifndef NO_D7_K4096_OCC
extern k_gemv_q8_dp4a_k4096_2w_l2
%endif
%ifndef NO_D7_NORM_L2EL
extern k_norm_quant256_l2el
%endif
%ifndef NO_D7_ROUTER_IN_MOE_GU
extern k_moe_gu_shared_dp4a_bal_rank
%endif
%ifndef NO_D7_MOE_Q5K_DP4A
extern k_moe_gu_q8out,k_moe_down_q5k_q8_shared_2w
%ifndef NO_D7_ROUTER_IN_MOE_GU
extern k_moe_gu_q8out_rank
%endif
%endif
%ifndef NO_D8_DELTA_HEADNORM
extern k_delta128_conv4_smem_norm
%endif
%ifndef NO_D8_QKNORM_IN_ATTN
extern k_attn_gate_256_half_q8_1_qk
%endif
%ifndef NO_D8_ROUTER_FAST
extern k_router_norm_bf16_c130
%ifndef NO_D7_MOE_Q5K_DP4A
extern k_moe_down_q5k_q8_shared_2w_ef
%endif
%endif
%endif
section .rodata
usage: db 'qwen35 -m MODEL --gpu N [-p TEXT | --chat | --token ID | --input-ids FILE] [-n COUNT]',10
    db '  [--raw] [--no-think] [--tokens] [--max-seq N] [--kv-fp16 | --kv-fp32]',10
    db '  [--prefill-chunk N] [--prefill-imma | --prefill-hmma]',10
    db '  [--vram MIB --placement [--kv-int8] [--expert-seed N] [--overhead MIB]]',10
    db '  [--temp T] [--top-k K] [--top-p P] [--seed N] [--repeat-penalty R]',10
    db '  [--inspect | --upload | --tokenize | --detokenize | --dump-logits | --bench]',10,0
hmma_opt: db '--prefill-hmma',0
imma_opt: db '--prefill-imma',0
temp_opt: db '--temp',0
topk_opt: db '--top-k',0
topp_opt: db '--top-p',0
seed_opt: db '--seed',0
repeat_opt: db '--repeat-penalty',0
half_opt: db '--kv-fp16',0
single_opt: db '--kv-fp32',0
m_opt: db '-m',0
model_opt: db '--model',0
ple_gguf_opt: db '--ple-gguf',0
no_mtp_opt: db '--no-mtp',0
serve_abi_opt: db '--serve-abi',0
gpu_opt: db '--gpu',0
inspect_opt: db '--inspect',0
upload_opt: db '--upload',0
uploaded: db 'VRAM upload complete',10,0
tensor_msg: db 'tensor count = ',0
token_opt: db '--token',0
chunk_opt: db '--prefill-chunk',0
max_opt: db '--max-seq',0
vram_opt: db '--vram',0
overhead_opt: db '--overhead',0
expert_seed_opt: db '--expert-seed',0
placement_opt: db '--placement',0
kvint8_opt: db '--kv-int8',0
vram_needs_placement: db '--vram / --kv-int8 are budget-only until the placement is applied at allocation time (PLAN.md M3): use --placement',10,0
count_opt: db '-n',0
chat_opt: db '--chat',0
raw_opt: db '--raw',0
prompt_opt: db '-p',0
nothink_opt: db '--no-think',0
detok_opt: db '--detokenize',0
tokenize_opt: db '--tokenize',0
input_ids_opt: db '--input-ids',0
dump_opt: db '--dump-logits',0
bench_opt: db '--bench',0
ids_opt: db '--tokens',0
newline: db 10,0
section .bss
model_path: resq 1
ple_path: resq 1
inspect: resb 1
device: resd 1
kv_half: resb 1
use_imma: resb 1
first_id: resd 1
token_mode: resb 1
serve_abi_mode: resb 1
gen_count: resq 1
; VRAM budget and expert placement (--vram / --placement, see PLAN.md)
vram_mib: resq 1
overhead_mib: resq 1
expert_seed: resq 1
placement_mode: resb 1
section .text
global _start
_start:
    mov byte [use_imma],1
    mov byte [kv_half],1
    mov dword [device],-1
    mov qword [max_seq],4096
    mov qword [gen_count],32
    mov qword [overhead_mib],192    ; activations + fixed pools (measured, Qwen4-35B)
    mov qword [prompt_text],prompt_default
    pop r15
    dec r15
    lea r14,[rsp+8]
.options:
    test r15,r15
    jz .run
    mov r13,[r14]
    add r14,8
    dec r15
%macro OPTION 2
    mov rdi,r13
    lea rsi,[%1]
    call str_eq
    test eax,eax
    jnz %2
%endmacro
    OPTION hmma_opt,.hmma
    OPTION imma_opt,.imma
    OPTION temp_opt,.temp
    OPTION topk_opt,.topk
    OPTION topp_opt,.topp
    OPTION seed_opt,.seed
    OPTION repeat_opt,.penalty
    OPTION half_opt,.half
    OPTION single_opt,.single
    OPTION m_opt,.model
    OPTION model_opt,.model
    OPTION ple_gguf_opt,.ple_gguf
    OPTION no_mtp_opt,.no_mtp
    OPTION serve_abi_opt,.serve_abi
    OPTION gpu_opt,.gpu
    OPTION inspect_opt,.inspect
    OPTION upload_opt,.upload
    OPTION token_opt,.token
    OPTION max_opt,.max
    OPTION vram_opt,.vram
    OPTION overhead_opt,.overhead
    OPTION expert_seed_opt,.expert_seed
    OPTION placement_opt,.placement
    OPTION kvint8_opt,.kvint8
    OPTION chunk_opt,.chunk
    OPTION count_opt,.count
    OPTION prompt_opt,.prompt
    OPTION chat_opt,.chat
    OPTION raw_opt,.raw
    OPTION nothink_opt,.nothink
    OPTION tokenize_opt,.tokenize
    OPTION detok_opt,.detokenize
    OPTION ids_opt,.ids
    OPTION bench_opt,.bench
    OPTION dump_opt,.dump
    OPTION input_ids_opt,.input_ids
    jmp usage_error
.hmma:
    mov byte [use_imma],0
    jmp .options
.imma:
    mov byte [use_imma],1
    jmp .options
.temp:
    call sampling_decimal
    movss [temperature],xmm0
    jmp .options
.topk:
    call next_option
    call number
    mov [sample_k],eax
    jmp .options
.topp:
    call sampling_decimal
    ucomiss xmm0,[one]
    ja usage_error
    movss [sample_p],xmm0
    jmp .options
.penalty:
    call sampling_decimal
    movd eax,xmm0
    test eax,eax
    jz usage_error
    movss [repeat_penalty],xmm0
    jmp .options
.seed:
    call next_option
    mov r8d,0xffffffff
    call number_limited
    inc rax
    mov [rng_state],rax
    jmp .options
.half:
    mov byte [kv_half],1
    jmp .options
.single:
    mov byte [kv_half],0
    jmp .options
.input_ids:
    call next_option
    mov [ids_file],rdi
    jmp .options
.dump:
    mov byte [dump_mode],1
    jmp .options
.bench:
    mov byte [bench_mode],1
    jmp .options
.prompt:
    call next_option
    mov [prompt_text],rdi
    jmp .options
.chat:
    mov byte [chat_mode],1
    jmp .options
.raw:
    mov byte [raw_mode],1
    jmp .options
.nothink:
    mov byte [no_think],1
    jmp .options
.detokenize:
    mov byte [encode_mode],2
    jmp .options
.tokenize:
    mov byte [encode_mode],1
    jmp .options
.ids:
    mov byte [show_ids],1
    jmp .options
.token:
    call next_option
    call number
    mov [first_id],eax
    mov byte [token_mode],1
    jmp .options
.chunk:
    call next_option
    call number
    test eax,eax
    jz usage_error
    cmp eax,CHUNK
    ja usage_error
    mov [prefill_limit],rax
    jmp .options
.max:
    call next_option
    call number
    mov [max_seq],rax
    jmp .options
.vram:
    call next_option
    call number
    test rax,rax
    jz usage_error
    mov [vram_mib],rax
    jmp .options
.overhead:
    call next_option
    call number
    mov [overhead_mib],rax
    jmp .options
.expert_seed:
    call next_option
    mov r8d,0xffffffff
    call number_limited
    mov [expert_seed],rax
    jmp .options
.placement:
    mov byte [placement_mode],1
    jmp .options
.kvint8:
    mov byte [kv_half],2
    jmp .options
.count:
    call next_option
    call number
    mov [gen_count],rax
    jmp .options
.model:
    call next_option
    mov [model_path],rdi
    jmp .options
.ple_gguf:
    call next_option
    mov [ple_path],rdi
    jmp .options
.no_mtp:
    mov byte [mtp_disabled],1
    jmp .options
.serve_abi:
    mov byte [serve_abi_mode],1
    jmp .options
.gpu:
    call next_option
    call number
    mov [device],eax
    jmp .options
.inspect:
    mov byte [inspect],1
    jmp .options
.upload:
    mov byte [inspect],2
    jmp .options
.run:
    mov rdi,[model_path]
    test rdi,rdi
    jz usage_error
    call gg_open
    mov rdi,[ple_path]
    test rdi,rdi
    jz .no_ple
    call gg_open_ple
.no_ple:
    cmp byte [placement_mode],0
    je .inspect_gate
    call graph_init
    call expert_place
    jmp success
.inspect_gate:
    cmp byte [inspect],1
    jne .configure
    call graph_init
    lea rdi,[tensor_msg]
    call sys_write_str
    mov rdi,[tensor_count]
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
    jmp success
.configure:
    cmp byte [encode_mode],0
    je .inference
    call tokenizer_init
    cmp byte [encode_mode],2
    je detokenize_only
    jmp tokenize_only
.inference:
    ; The budget is not applied to the allocations yet (PLAN.md M3): refuse quietly
    ; rather than upload the whole trunk and overrun the card.
    cmp qword [vram_mib],0
    jne vram_budget_only
    cmp byte [kv_half],2
    je vram_budget_only
    call graph_init
    call tokenizer_init
    mov edi,[device]
    cmp edi,-1
    jne .dev_ok
    cmp byte [serve_abi_mode],0
    je usage_error
    xor edi,edi
    mov [device],edi
.dev_ok:
    cmp edi,64
    jae usage_error
    call device_init
    cmp byte [inspect],2
    jne .allocate
    lea rdi,[uploaded]
    call sys_write_str
    jmp success
.allocate:
    call init_sampling
    call graph_alloc
    cmp byte [dump_mode],1
    je dump_logits
    cmp byte [bench_mode],1
    je benchmark
    cmp byte [serve_abi_mode],1
    je serve_abi_loop
    cmp byte [chat_mode],1
    je chat_loop
    cmp byte [token_mode],1
    je .numbers
    call run_turn
    jmp success
.numbers:
    cmp dword [temperature],0
    jne sample_numbers
    mov r15,[gen_count]
.generate:
    test r15,r15
    jz success
    mov edi,[first_id]
    call decode_step_and_head
    mov [first_id],eax
    mov edi,eax
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
    dec r15
    jmp .generate
success:
    xor edi,edi
    mov eax,231
    syscall
next_option:
    test r15,r15
    jz usage_error
    mov rdi,[r14]
    add r14,8
    dec r15
    ret
number:
    mov r8d,0x7fffffff
number_limited:
    xor eax,eax
    cmp byte [rdi],0
    je usage_error
.digit:
    movzx ecx,byte [rdi]
    test ecx,ecx
    jz .done
    sub ecx,'0'
    cmp ecx,9
    ja usage_error
    imul rax,rax,10
    add rax,rcx
    cmp rax,r8
    ja usage_error
    inc rdi
    jmp .digit
.done:
    ret
vram_budget_only:
    lea rdi,[vram_needs_placement]
    jmp fatal
usage_error:
    lea rdi,[usage]
fatal:
    call sys_write_str
    mov edi,1
    mov eax,231
    syscall
%include "gguf_qwen35.asm"
%include "host_device.asm"
%include "host_graph.asm"
%include "host_tokenizer.asm"
%include "host_chat.asm"
%include "host_sampling.asm"
%include "serve_abi.inc"
