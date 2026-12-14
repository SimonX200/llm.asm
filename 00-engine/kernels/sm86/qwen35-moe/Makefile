BASE := ../dense
SHARED := ../../../../shared
BUILD := build
# make SASS_DEFINES=-DSASS_SM120 builds for the RTX 5090 (see ../../../PORTING_SM120.md).
ASM := nasm $(ASMFLAGS) $(SASS_DEFINES) -Werror -f elf64 -I./ -I$(BUILD)/ -I../../../runtime/http-server/ -I$(BASE)/ -I$(SHARED)/
DISASM ?= nvdisasm
OBJS := $(addprefix $(BUILD)/,main.o kernels.o nvrm.o math.o syscalls.o tokenizer.o pretok.o)
.PHONY: all verify clean FORCE
all: $(BUILD)/qwen35
clean:
	rm -rf $(BUILD)
$(BUILD):
	mkdir -p $@
# Rebuild the objects that depend on SASS_DEFINES (e.g. -DSASS_SM120) when it changes.
$(BUILD)/sass.flags: FORCE | $(BUILD)
	@echo '$(SASS_DEFINES)' | cmp -s - $@ || echo '$(SASS_DEFINES)' > $@
$(BUILD)/main.o: main.asm $(BUILD)/sass.flags $(wildcard *.inc) gguf_qwen35.asm $(wildcard host_*.asm) | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/q8_imma.inc: base_kernels/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" }' $< > $@
$(BUILD)/decode_quant.inc: base_kernels/kernels_q4k_dp4a_sm86.asm Makefile | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" } /^%endmacro/ { macro = 0 }' $< > $@
# P20: the dense pack's SM120 k_swiglu_quant_q8_batch, included by kernels_sm120_prefill.asm only.
$(BUILD)/swiglu_q8.inc: $(BASE)/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "4:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" }' $< > $@
$(BUILD)/kernels.o: kernels.asm $(BUILD)/sass.flags $(BUILD)/swiglu_q8.inc $(BUILD)/decode_quant.inc kernels_dp4a.asm $(BUILD)/q8_imma.inc kernels_decode.asm kernels_prefill.asm kernels_attention.asm kernels_qwen4.asm kernels_sm120_prefill.asm kernels_sm120_decode.asm sass_qwen35_ext.inc p20_flags.inc $(BASE)/sass_sm86.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/nvrm.o: $(BASE)/nvrm.asm $(BUILD)/sass.flags $(BASE)/nvrm_consts.inc $(BASE)/qmd_v5_table.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && nasm $(ASMFLAGS) -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)
$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/qwen35: $(OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
verify: $(BUILD)/qwen35
	objcopy -O binary -j .rodata $(BUILD)/kernels.o $(BUILD)/sm86.bin
	$(DISASM) -b SM86 $(BUILD)/sm86.bin >$(BUILD)/sm86.dis
	python3 tests/verify_sass.py $(BUILD)/sm86.bin $(BUILD)/sm86.dis
	! readelf -l $(BUILD)/qwen35 | grep INTERP
	wc -c $(BUILD)/sm86.bin $(BUILD)/qwen35

.PHONY: test-emu
test-emu:
	$(MAKE) -C ../dense build/kernels_sm86.o
	python3 -B -m unittest -v tests/test_sass_emu.py

.PHONY: test-decode-checks
test-decode-checks:
	python3 -m py_compile tests/check_d*_decode.py

.PHONY: test-prefill-ref
test-prefill-ref:
	python3 -m py_compile tests/check_p2*_prefill.py tests/sim_moe_hmma_sm120.py tests/test_delta_wy.py
	python3 tests/test_delta_wy.py
	python3 tests/sim_moe_hmma_sm120.py

.PHONY: test-pdl
$(BUILD)/libpdl_test.so: tests/native_pdl_test.asm host_pdl.inc pdl_whitelist.inc | $(BUILD)
	nasm -Werror -f elf64 -I./ $< -o $(BUILD)/native_pdl_test.o
	ld -shared -Bsymbolic -z noexecstack -o $@ $(BUILD)/native_pdl_test.o

test-pdl: $(BUILD)/libpdl_test.so tests/test_pdl_bake.py
	python3 -B tests/test_pdl_bake.py $(BUILD)/libpdl_test.so

# Host unit tests for the PLE (n-gram) row dequantizers in ple_dequant.inc.
# The real rows of a Qwen4-35B-A3B download are used when LLMASM_MODEL_DIR points at them.
.PHONY: test-ple
$(BUILD)/libple_test.so: tests/native_ple_test.asm ple_dequant.inc | $(BUILD)
	nasm -Werror -f elf64 -I./ $< -o $(BUILD)/native_ple_test.o
	ld -shared -Bsymbolic -z noexecstack -o $@ $(BUILD)/native_ple_test.o

test-ple: $(BUILD)/libple_test.so tests/test_ple_dequant.py
	python3 -B tests/test_ple_dequant.py $(BUILD)/libple_test.so

# Host unit tests for the CPU expert kernel (moe_cpu.asm, AVX2 + F16C).
# Not linked into build/qwen35 yet: the graph hookup (M5) brings it in.
.PHONY: test-moe-cpu
$(BUILD)/libmoe_cpu_test.so: moe_cpu.asm | $(BUILD)
	nasm -Werror -f elf64 -I./ $< -o $(BUILD)/moe_cpu.o
	ld -shared -Bsymbolic -z noexecstack -o $@ $(BUILD)/moe_cpu.o

test-moe-cpu: $(BUILD)/libmoe_cpu_test.so tests/test_moe_cpu.py
	python3 -B tests/test_moe_cpu.py $(BUILD)/libmoe_cpu_test.so

