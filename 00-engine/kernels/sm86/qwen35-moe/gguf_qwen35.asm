; GGUF v3, little endian. Strings point into a read-only file mapping.
; Index records retain every tensor extent and the physical packed row stride.
%define MAX_TENSORS 4096
%define MAX_META 1024
struc tensor
    .name: resq 1                   ; pointer to length-prefixed name
    .k: resd 1
    .n: resd 1
    .experts: resd 1
    .type: resd 1
    .row: resq 1
    .offset: resq 1
    .bytes: resq 1
    .imma: resq 1                   ; optional row-planar Q8 copy
endstruc
section .bss
tensor_index: resb MAX_TENSORS * tensor_size
extra_tensors: resb 512 * tensor_size
extra_tensor_count: resq 1
metadata: resq MAX_META * 2         ; key, pointer to type tag
tensor_count: resq 1
meta_count: resq 1
file_base: resq 1
file_end: resq 1
data_base: resq 1
data_bytes: resq 1
is_qwen4: resb 1
alignb 8
ple_file_base: resq 1
ple_file_end: resq 1
ple_table_base: resq 1
ple_table_rows: resq 1
ple_row_bytes: resq 1
ple_type: resq 1                  ; GGML dtype of the PLE table (8 = Q8_0, 20 = IQ4_NL)
section .rodata
meta_width: db 1,1,2,2,4,4,4,1,0,0,8,8,8
align 4
; Each pair describes elements and bytes per GGML block (types 0..30).
packing: dw 1,4, 1,2, 32,18, 32,20, 0,0, 0,0, 32,22, 32,24, 32,34, 32,36
         dw 256,84, 256,110, 256,144, 256,176, 256,210
         dw 0,0, 0,0, 0,0, 0,0, 0,0, 32,18, 0,0, 0,0, 256,136
         dw 0,0, 0,0, 0,0, 0,0, 0,0, 0,0, 1,2
key_alignment: db 'general.alignment',0
key_arch: db 'general.architecture',0
arch_dense: db 'qwen35',0
arch_moe: db 'qwen35moe',0
arch_qwen4: db 'qwen4exp',0
ple_tensor_name: db 'per_layer_token_embd.weight',0
bad_gguf: db 'Invalid or unsupported GGUF header, tensor layout or architecture',10,0
section .text
; RSI is the cursor. Check the whole read before advancing.
%macro NEED 1
    mov rdx, [file_end]
    sub rdx, rsi
    cmp rdx, %1
    jb fail_gguf
%endmacro
gg_string:
    NEED 8
    lodsq
    NEED rax
    add rsi, rax
    ret
gg_open:
    call sys_openat_ro
    test rax,rax
    js fail_gguf
    mov r12,rax
    sub rsp,144
    mov edi,r12d
    mov rsi,rsp
    call sys_fstat
    test rax,rax
    js fail_gguf
    mov r13,[rsp+48]
    add rsp,144
    cmp r13,24
    jb fail_gguf
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js fail_gguf
    mov [file_base],rax
    add r13,rax
    mov [file_end],r13
    mov rdi,r12
    call sys_close
    mov rsi,[file_base]
    lodsd
    cmp eax,0x46554747
    jne fail_gguf
    lodsd
    cmp eax,3
    jne fail_gguf
    lodsq
    cmp rax,MAX_TENSORS
    ja fail_gguf
    test eax,eax
    jz fail_gguf
    mov [tensor_count],rax
    lodsq
    cmp rax,MAX_META
    ja fail_gguf
    mov [meta_count],rax
    mov r14,rax
    lea r15,[metadata]
.meta:
    test r14,r14
    jz .tensors
    mov [r15],rsi
    call gg_string
    mov [r15+8],rsi
    NEED 4
    lodsd
    mov ecx,1
    cmp eax,9
    jne .values
    NEED 12
    lodsd
    mov rcx,[rsi]
    add rsi,8
.values:
    cmp eax,12
    ja fail_gguf
    cmp eax,8
    je .strings
    lea rdi,[meta_width]
    movzx eax,byte [rdi+rax]
    test eax,eax
    jz fail_gguf
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    NEED rax
    add rsi,rax
    jmp .next
.strings:
    test rcx,rcx
    jz .next
    call gg_string
    dec rcx
    jmp .strings
.next:
    add r15,16
    dec r14
    jmp .meta
.tensors:
    lea r15,[tensor_index]
    mov r14,[tensor_count]
.tensor:
    mov [r15+tensor.name],rsi
    call gg_string
    NEED 4
    lodsd
    lea ecx,[rax-1]
    cmp ecx,2
    ja fail_gguf
    mov ecx,eax
    mov dword [r15+tensor.n],1
    mov dword [r15+tensor.experts],1
    xor edi,edi
.dim:
    NEED 8
    lodsq
    test rax,rax
    jz fail_gguf
    cmp rax,0x7fffffff
    ja fail_gguf
    mov [r15+tensor.k+rdi*4],eax
    inc edi
    loop .dim
    NEED 12
    lodsd
    cmp eax,30
    ja fail_gguf
    mov [r15+tensor.type],eax
    lea rdi,[packing]
    lea rdi,[rdi+rax*4]
    movzx ecx,word [rdi]
    test ecx,ecx
    jz fail_gguf
    mov eax,[r15+tensor.k]
    xor edx,edx
    div ecx
    test edx,edx
    jnz fail_gguf
    movzx ecx,word [rdi+2]
    imul rax,rcx
    mov [r15+tensor.row],rax
    mov ecx,[r15+tensor.n]
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    mov ecx,[r15+tensor.experts]
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    mov [r15+tensor.bytes],rax
    lodsq
    mov [r15+tensor.offset],rax
    add r15,tensor_size
    dec r14
    jnz .tensor
    mov r13,rsi
    lea rdi,[key_alignment]
    call gg_meta
    mov ecx,32
    test rax,rax
    jz .align
    cmp dword [rax],4
    jne fail_gguf
    mov ecx,[rax+4]
    test ecx,ecx
    jz fail_gguf
    lea edx,[rcx-1]
    test edx,ecx
    jnz fail_gguf
.align:
    sub r13,[file_base]
    lea r13,[r13+rcx-1]
    neg rcx
    and r13,rcx
    add r13,[file_base]
    mov [data_base],r13
    mov rax,[file_end]
    sub rax,r13
    jc fail_gguf
    mov [data_bytes],rax
    lea r15,[tensor_index]
    mov r14,[tensor_count]
.span:
    mov rcx,rax
    sub rcx,[r15+tensor.offset]
    jc fail_gguf
    cmp rcx,[r15+tensor.bytes]
    jb fail_gguf
    add r15,tensor_size
    dec r14
    jnz .span
    lea rdi,[key_arch]
    call gg_meta
    test rax,rax
    jz fail_gguf
    cmp dword [rax],8
    jne fail_gguf
    lea rsi,[rax+4]
    mov byte [is_qwen4],0
    mov qword [extra_tensor_count],0
    lea rdi,[arch_dense]
    call gg_equal
    je .ok
    lea rdi,[arch_moe]
    call gg_equal
    je .ok
    lea rdi,[arch_qwen4]
    call gg_equal
    jne fail_gguf
    mov byte [is_qwen4],1
.ok:
    ret
; Create a row-contiguous sub-tensor descriptor in extra_tensors[].
; RDI = src tensor*, ESI = first row, EDX = row count -> RAX = new tensor*
gg_make_slice:
    mov rax,[extra_tensor_count]
    cmp rax,512
    jae fail_gguf
    inc qword [extra_tensor_count]
    imul rax,tensor_size
    lea rcx,[extra_tensors+rax]
    mov rax,[rdi+tensor.name]
    mov [rcx+tensor.name],rax
    mov eax,[rdi+tensor.k]
    mov [rcx+tensor.k],eax
    mov [rcx+tensor.n],edx
    mov dword [rcx+tensor.experts],1
    mov eax,[rdi+tensor.type]
    mov [rcx+tensor.type],eax
    mov r8,[rdi+tensor.row]
    mov [rcx+tensor.row],r8
    mov eax,esi
    imul rax,r8
    add rax,[rdi+tensor.offset]
    mov [rcx+tensor.offset],rax
    mov eax,edx
    imul rax,r8
    mov [rcx+tensor.bytes],rax
    mov qword [rcx+tensor.imma],0
    mov rax,rcx
    ret
; Parse an in-memory PLE GGUF shard (RDI = base, RSI = byte_size).
; Finds per_layer_token_embd.weight (Q8_0 type 8 or IQ4_NL type 20) and sets
; ple_table_base/ple_table_rows/ple_row_bytes/ple_type.
; Unlike gg_open this runs on whatever file --ple-gguf names, so every read of a
; length-prefixed field is bounded: without that a non-PLE GGUF (string arrays in the
; metadata desynchronise the cursor) walked rsi out of the mapping and killed the
; process with SIGSEGV instead of reporting the file as unusable. Only RDX is scratch
; here, so the check uses nothing else.
%macro PBOUND 0
    mov rdx,[ple_file_end]
    sub rdx,24                      ; headroom for the fixed-size reads behind the check
    cmp rsi,rdx
    ja fail_gguf
    mov rdx,[ple_file_base]
    cmp rsi,rdx
    jb fail_gguf
%endmacro
gg_parse_ple_mem:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [ple_file_base],rdi
    lea rax,[rdi+rsi]
    mov [ple_file_end],rax
    mov rsi,rdi
    cmp qword [ple_file_end],rdi
    jbe fail_gguf
    mov rdx,[ple_file_end]
    sub rdx,rsi
    cmp rdx,24
    jb fail_gguf
    lodsd
    cmp eax,0x46554747
    jne fail_gguf
    lodsd
    cmp eax,3
    jne fail_gguf
    lodsq                           ; n_tensors
    mov r12,rax
    lodsq                           ; n_meta
    mov r14,rax
    mov r15d,32                     ; default alignment
.pmeta:
    test r14,r14
    jz .ptensors
    PBOUND
    ; key string
    mov rbx,rsi
    lodsq
    add rsi,rax
    PBOUND
    lodsd                           ; value type
    mov ecx,1
    cmp eax,9
    jne .pval
    PBOUND
    lodsd
    mov rcx,[rsi]
    add rsi,8
    PBOUND
.pval:
    cmp eax,8
    je .pstr
    ; check general.alignment (type 4)
    cmp eax,4
    jne .pskip
    cmp rcx,1
    jne .pskip
    push rsi
    mov rsi,rbx
    lea rdi,[key_alignment]
    call gg_equal
    pop rsi
    jne .pskip
    PBOUND
    mov r15d,[rsi]
.pskip:
    lea rdi,[meta_width]
    movzx eax,byte [rdi+rax]
    mul rcx
    add rsi,rax
    PBOUND
    jmp .pnext
.pstr:
    test rcx,rcx
    jz .pnext
    PBOUND
    lodsq
    add rsi,rax
    dec rcx
    jmp .pstr
.pnext:
    dec r14
    jmp .pmeta
.ptensors:
    xor r8d,r8d                     ; found_off
    xor r9d,r9d                     ; found_rows
    xor r10d,r10d                   ; found_row_bytes
    xor r11d,r11d                   ; found_flag
.ptloop:
    test r12,r12
    jz .pdone
    PBOUND
    mov rbx,rsi                     ; length-prefixed name
    lodsq
    add rsi,rax
    PBOUND
    lodsd                           ; ndim
    mov ecx,eax
    push rbp
    xor ebp,ebp                     ; ne0
    mov eax,1                       ; ne1
    xor edi,edi
.pdim:
    PBOUND
    mov rdx,[rsi]
    add rsi,8
    cmp edi,0
    jne .pd1
    mov rbp,rdx
    jmp .pdn
.pd1:
    cmp edi,1
    jne .pdn
    mov rax,rdx
.pdn:
    inc edi
    dec ecx
    jnz .pdim
    mov rdx,rbp
    pop rbp
    ; now rdx = ne0 (128), rax = ne1 (160003584)
    push rdx
    push rax
    PBOUND
    lodsd                           ; type
    mov ecx,eax
    lodsq                           ; offset
    mov r13,rax
    pop rax                         ; ne1
    pop rdx                         ; ne0
    push rsi
    push rcx
    mov rsi,rbx
    lea rdi,[ple_tensor_name]
    call gg_equal
    pop rcx
    pop rsi
    jne .ptnext
    ; The PLE table is IQ4_NL (type 20, 18 B per 32 elements) or Q8_0 (type 8, 34 B).
    cmp ecx,20
    je .pt_iq4nl
    cmp ecx,8
    jne .ptnext
    mov edi,34                      ; Q8_0: [f16 d][32 x i8]
    jmp .pt_row
.pt_iq4nl:
    mov edi,18                      ; IQ4_NL: [f16 d][16 x 2 nibbles]
.pt_row:
    ; row_bytes = (ne0 / 32) * bytes_per_block
    shr rdx,5
    imul rdx,rdi
    mov r8,r13
    mov r9,rax
    mov r10,rdx
    mov [ple_type],rcx
    mov r11d,1
.ptnext:
    PBOUND
    dec r12
    jmp .ptloop
.pdone:
    test r11d,r11d
    jz fail_gguf
    ; align data_base relative to ple_file_base
    mov rcx,r15
    sub rsi,[ple_file_base]
    lea rsi,[rsi+rcx-1]
    neg rcx
    and rsi,rcx
    add rsi,[ple_file_base]
    add rsi,r8
    mov [ple_table_base],rsi
    mov [ple_table_rows],r9
    mov [ple_row_bytes],r10
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%ifndef BAREMETAL_BRIDGE
; Open and mmap a PLE GGUF shard from filesystem path in RDI.
gg_open_ple:
    push r12
    push r13
    call sys_openat_ro
    test rax,rax
    js fail_gguf
    mov r12,rax
    sub rsp,144
    mov edi,r12d
    mov rsi,rsp
    call sys_fstat
    test rax,rax
    js fail_gguf
    mov r13,[rsp+48]
    add rsp,144
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js fail_gguf
    push rax
    mov rdi,r12
    call sys_close
    pop rdi
    mov rsi,r13
    call gg_parse_ple_mem
    pop r13
    pop r12
    ret
%endif
; Compare C string RDI and length-prefixed mapped string RSI. Preserve inputs.
gg_equal:
    xor ecx,ecx
.loop:
    cmp rcx,[rsi]
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .short
    cmp al,[rsi+rcx+8]
    jne .ret
    inc rcx
    jmp .loop
.end:
    cmp byte [rdi+rcx],0
.ret:
    ret
.short:
    cmp rcx,[rsi]
    ret
gg_meta:
    lea r8,[metadata]
    mov r9,[meta_count]
    mov r10d,16
    jmp gg_lookup
gg_tensor:
    lea r8,[tensor_index]
    mov r9,[tensor_count]
    mov r10d,tensor_size
gg_lookup:
    test r9,r9
    jz .absent
    mov rsi,[r8]
    call gg_equal
    je .found
    add r8,r10
    dec r9
    jmp gg_lookup
.absent:
    xor eax,eax
    ret
.found:
    mov rax,r8
    cmp r10d,16
    cmove rax,[r8+8]
    ret
fail_gguf:
    lea rdi,[bad_gguf]
    jmp fatal
