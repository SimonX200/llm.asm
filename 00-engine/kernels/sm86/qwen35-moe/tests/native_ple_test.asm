; Host shared-library harness for testing the real ple_dequant.inc row dequantizers
; (the routines qwen4_ple_stage() calls for every n-gram head).
;
;   nasm -Werror -f elf64 -I./ -o build/native_ple_test.o tests/native_ple_test.asm
;   ld -shared -Bsymbolic -z noexecstack -o build/libple_test.so build/native_ple_test.o
;   python3 -B tests/test_ple_dequant.py build/libple_test.so
bits 64
default rel

%include "ple_dequant.inc"

section .text
global ple_test_iq4nl_128
global ple_test_q8_0_128
global ple_test_f16_to_f32

; void ple_test_iq4nl_128(float *out /*rdi*/, const uint8_t *row /*rsi*/, 72 B)
ple_test_iq4nl_128:
    jmp iq4nl_dequant_128

; void ple_test_q8_0_128(float *out /*rdi*/, const uint8_t *row /*rsi*/, 136 B)
ple_test_q8_0_128:
    jmp q8_0_dequant_128

; float ple_test_f16_to_f32(uint16_t bits /*di*/)
ple_test_f16_to_f32:
    movzx eax,di
    call f16_to_f32_scalar
    ret
