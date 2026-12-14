"""Host unit tests for moe_cpu.asm - the CPU GEMV over non-resident MoE experts.

Runs the real AVX2 kernel `iq4xs_dot_q8k()` out of build/libmoe_cpu_test.so
(`make test-moe-cpu`) against a Python reference:

  * synthetic super-blocks: five f16 scales x six sub-scale patterns x random codes,
    plus an extreme case (all codes 15, all activations +127) and the zero case;
  * real expert rows of the Qwen4-35B-A3B IQ4_XS trunk (`LLMASM_MODEL_DIR`, default
    /ai/strata/data/models/qwen4-35b-a3b): rows of `blk.1.ffn_gate_exps.weight`
    (1088 B per row) dotted with a random q8_K activation;
  * throughput: ns per row, Mrows/s and the GB/s of expert weights the kernel reads.

The reference dequantizes with the documented layout (confirmed by the bit-exact
IQ4_NL row test in test_ple_dequant.py, which shares the nibble split) and uses the
DEQUANTIZED activation x^ = xq * xs - what the kernel really multiplies - so any
remaining difference is float accumulation order only (gate: rel. error < 2e-3).
"""
import ctypes
import math
import os
import random
import struct
import sys
import time
import unittest

LIB_PATH = os.path.abspath(sys.argv.pop(1) if len(sys.argv) > 1 else "build/libmoe_cpu_test.so")
MODEL_DIR = os.environ.get("LLMASM_MODEL_DIR", "/ai/strata/data/models/qwen4-35b-a3b")
TRUNK = os.path.join(MODEL_DIR, "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
KVALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
QK_K = 256
BLOCK_BYTES = 136

lib = ctypes.CDLL(LIB_PATH)
lib.iq4xs_dot_q8k.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
lib.iq4xs_dot_q8k.restype = ctypes.c_float
lib.iq4xs_dot_rows_q8k.argtypes = ([ctypes.c_void_p] * 5) + [ctypes.c_uint64, ctypes.c_uint64]
lib.iq4xs_dot_rows_q8k.restype = None


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def half_to_float(bits):
    return f32(struct.unpack("<e", struct.pack("<H", bits))[0])


def quantize_q8_k(x):
    """f32 list -> (int8 codes, one f32 scale per 256-element block)."""
    codes, scales = [], []
    for b in range(0, len(x), QK_K):
        blk = x[b:b + QK_K]
        amax = max(abs(v) for v in blk)
        scale = f32(amax / 127.0) if amax else 0.0
        scales.append(scale)
        for v in blk:
            q = int(round(v / scale)) if scale else 0
            codes.append(max(-127, min(127, q)))
    return codes, scales


def dequant_q8_k(codes, scales):
    """The float vector the kernel really multiplies: every code times its block scale."""
    return [f32(c * scales[i // QK_K]) for i, c in enumerate(codes)]


def q8_k_block_sums(codes):
    """GGML's bsums: the int32 sum of the activation codes over every 16 elements."""
    return [sum(codes[i:i + 16]) for i in range(0, len(codes), 16)]


def q4k_scales(eight):
    """12 Q4_K scale bytes -> (sc[0..7], mn[0..7]) in sub-block order, ggml's packing
    (and the same unpacking q4k_dot_core does): bytes 0..3 carry sc[0..3] low six bits
    plus sc[4..7] high two bits, bytes 4..7 the same for mins, bytes 8..11 the low four
    bits of sc[4..7] and mn[4..7]."""
    sc = [eight[j] & 0x3F for j in range(4)]
    sc += [(eight[8 + j] & 0x0F) | (((eight[j] >> 6) & 3) << 4) for j in range(4)]
    mn = [eight[4 + j] & 0x3F for j in range(4)]
    mn += [(eight[8 + j] >> 4) | (((eight[4 + j] >> 6) & 3) << 4) for j in range(4)]
    return sc, mn


def q4k_scales_via_utmp_dance(eight):
    """ggml's own unpacking (dot_generic.cpp::dot_q4_K_q8_K_generic) as a cross-check."""
    utmp = list(struct.unpack("<4I", bytes(eight[:12]) + b"\x00\x00\x00\x00"))
    kmask1, kmask2, kmask3 = 0x3F3F3F3F, 0x0F0F0F0F, 0x03030303
    m32 = 0xFFFFFFFF
    utmp[3] = (((utmp[2] >> 4) & kmask2) | ((((utmp[1] >> 6) & kmask3) << 4))) & m32
    uaux = utmp[1] & kmask1
    utmp[1] = ((utmp[2] & kmask2) | ((((utmp[0] >> 6) & kmask3) << 4))) & m32
    utmp[2] = uaux
    utmp[0] &= kmask1
    scales = struct.pack("<2I", *utmp[0:2])        # sc[0..7]
    mins = struct.pack("<2I", *utmp[2:4])          # mn[0..7]
    return list(scales), list(mins)


def build_q4k_block(d_bits, dmin_bits, sc8, mn8, codes256):
    """[d f16][dmin f16][scales 12][qs 128] - inverse of q4k_scales."""
    a, b, c = [0] * 4, [0] * 4, [0] * 4
    for j in range(4):
        a[j] = (sc8[j] & 0x3F) | (((sc8[4 + j] >> 4) & 3) << 6)
        b[j] = (mn8[j] & 0x3F) | (((mn8[4 + j] >> 4) & 3) << 6)
        c[j] = (sc8[4 + j] & 0x0F) | ((mn8[4 + j] & 0x0F) << 4)
    qs = bytearray(128)
    for i, code in enumerate(codes256):
        j, m = divmod(i, 64)
        if m < 32:
            qs[32 * j + m] |= code & 15
        else:
            qs[32 * j + (m - 32)] |= (code & 15) << 4
    return struct.pack("<HH", d_bits, dmin_bits) + bytes(a + b + c) + bytes(qs)


def q4k_dequant_block(row, off=0):
    """Row bytes at off -> the 256 weights: w = q * sc * d - mn * dmin (per sub-block)."""
    d = half_to_float(struct.unpack_from("<H", row, off)[0])
    dmin = half_to_float(struct.unpack_from("<H", row, off + 2)[0])
    sc, mn = q4k_scales(row[off + 4:off + 16])
    w = []
    for j in range(4):
        base = off + 16 + 32 * j
        for sidx in (2 * j, 2 * j + 1):
            scale, sub = sc[sidx], mn[sidx]
            for l in range(32):
                byte = row[base + l]
                q = byte & 15 if sidx % 2 == 0 else byte >> 4
                w.append(f32(f32(q * scale) * d - sub * dmin))
    return w


def call_q4k(row, codes, scales, sums, k):
    rbuf = ctypes.create_string_buffer(bytes(row), max(len(row), 1))
    xbuf = ctypes.create_string_buffer(bytes(bytearray(c & 0xFF for c in codes)), max(len(codes), 1))
    sbuf = (ctypes.c_float * max(len(scales), 1))(*(scales or [0.0]))
    bbuf = (ctypes.c_int32 * max(len(sums), 1))(*(sums or [0]))
    return lib.q4k_dot_q8k(ctypes.cast(rbuf, ctypes.c_void_p), ctypes.cast(xbuf, ctypes.c_void_p),
                           ctypes.cast(sbuf, ctypes.c_void_p), ctypes.cast(bbuf, ctypes.c_void_p), k)


def build_block(d_bits, ls8, codes256):
    """One IQ4_XS super-block: [f16 d][scales_h u16][scales_l u32][qs 128 B]."""
    sl = sh = 0
    for ib, ls in enumerate(ls8):
        sl |= (ls & 15) << (4 * ib)
        sh |= ((ls >> 4) & 3) << (2 * ib)
    qs = bytearray(128)
    for i, code in enumerate(codes256):
        ib, r = divmod(i, 32)
        pos = 16 * ib + (r & 15)
        nib = code & 15
        qs[pos] |= nib if r < 16 else nib << 4
    return struct.pack("<HHI", d_bits, sh, sl) + bytes(qs)


def iq4xs_dequant_block(row, off=0):
    """Row bytes at off -> the 256 weights it denotes (low nibble first per sub-block)."""
    d = half_to_float(struct.unpack_from("<H", row, off)[0])
    sh, sl = struct.unpack_from("<HI", row, off + 2)
    w = []
    for ib in range(8):
        ls = ((sl >> (4 * ib)) & 15) | (((sh >> (2 * ib)) & 3) << 4)
        scale = f32(d * (ls - 32))
        for half in (0, 1):
            for j in range(16):
                byte = row[off + 8 + 16 * ib + j]
                w.append(f32(KVALUES[byte & 15 if half == 0 else byte >> 4] * scale))
    return w


def dot_ref(w, xhat):
    return f32(math.fsum(a * b for a, b in zip(w, xhat)))


def buffers(row, codes, scales):
    rbuf = ctypes.create_string_buffer(bytes(row), max(len(row), 1))
    xbuf = ctypes.create_string_buffer(bytes(bytearray(c & 0xFF for c in codes)), max(len(codes), 1))
    sbuf = (ctypes.c_float * max(len(scales), 1))(*(scales or [0.0]))
    return (ctypes.cast(rbuf, ctypes.c_void_p), ctypes.cast(xbuf, ctypes.c_void_p),
            ctypes.cast(sbuf, ctypes.c_void_p), rbuf, xbuf, sbuf)


def call_kernel(row, codes, scales, k):
    rp, xp, sp, *_keep = buffers(row, codes, scales)
    return lib.iq4xs_dot_q8k(rp, xp, sp, k)


def rel_err(got, want):
    return abs(got - want) / max(abs(want), 1e-6)


def read_gguf(path):
    """({name: (dtype, dims)}, data_base) of a GGUF file."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "%s is not a GGUF file" % path
        version, = struct.unpack("<I", f.read(4))
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        assert version == 3, version
        widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        align = 32
        for _ in range(n_kv):
            key_len, = struct.unpack("<Q", f.read(8))
            key = f.read(key_len).decode("utf-8", "replace")
            vtype, = struct.unpack("<I", f.read(4))
            if vtype == 8:
                slen, = struct.unpack("<Q", f.read(8))
                f.seek(slen, 1)
            elif vtype == 9:
                etype, = struct.unpack("<I", f.read(4))
                count, = struct.unpack("<Q", f.read(8))
                if etype == 8:
                    for _ in range(count):
                        slen, = struct.unpack("<Q", f.read(8))
                        f.seek(slen, 1)
                else:
                    f.seek(count * widths[etype], 1)
            else:
                raw = f.read(widths[vtype])
                if vtype == 4 and key == "general.alignment":
                    align = struct.unpack("<I", raw)[0]
        out = {}
        for _ in range(n_tensors):
            name_len, = struct.unpack("<Q", f.read(8))
            name = f.read(name_len).decode()
            ndim, = struct.unpack("<I", f.read(4))
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndim)]
            dtype, off = struct.unpack("<IQ", f.read(12))
            out[name] = (dtype, dims, off)
        return out, (f.tell() + align - 1) // align * align


class TestSyntheticBlocks(unittest.TestCase):
    K = 512                                       # two super-blocks

    def activation(self, rng):
        x = [f32(rng.uniform(-1.0, 1.0)) for _ in range(self.K)]
        codes, scales = quantize_q8_k(x)
        return codes, scales, dequant_q8_k(codes, scales)

    def test_scale_and_codebook_sweep(self):
        rng = random.Random(20261214)
        codes, scales, xhat = self.activation(rng)
        scales_f16 = [0x3c00, 0x3800, 0xbc00, 0x4447, 0x0300]   # 1, 0.5, -1, 399, 2^-9
        sub_scales = [[32] * 8, [31] * 8, [16] * 8, [1] * 8,
                      [0, 1, 2, 3, 4, 5, 6, 7], [0, 32, 1, 31, 2, 30, 3, 29]]
        for d_bits in scales_f16:
            for ls8 in sub_scales:
                row, w = b"", []
                for _ in range(self.K // QK_K):
                    blk = build_block(d_bits, ls8, [rng.randrange(16) for _ in range(256)])
                    row += blk
                    w += iq4xs_dequant_block(row, len(row) - BLOCK_BYTES)
                got = call_kernel(row, codes, scales, self.K)
                want = dot_ref(w, xhat)
                self.assertLess(rel_err(got, want), 2e-3, "d=0x%04x ls=%s" % (d_bits, ls8))

    def test_extreme_and_zero(self):
        # ls == 32 would zero every weight ((ls - 32) == 0), so the extreme uses ls == 33
        row, w = b"", []
        for _ in range(self.K // QK_K):
            row += build_block(0x3c00, [33] * 8, [15] * 256)     # d=1, ls-32=+1, code 15 -> +113
            w += iq4xs_dequant_block(row, len(row) - BLOCK_BYTES)
        codes = [127] * self.K
        scales = [1.0] * (self.K // QK_K)
        got = call_kernel(row, codes, scales, self.K)
        self.assertGreater(got, 0.0)
        self.assertLess(rel_err(got, dot_ref(w, [f32(127.0)] * self.K)), 1e-6)
        self.assertEqual(call_kernel(row, [0] * self.K, [0.0] * (self.K // QK_K), self.K), 0.0)
        rp, xp, sp, *_keep = buffers(b"\0" * 8, [0], [0.0])
        self.assertEqual(lib.iq4xs_dot_q8k(rp, xp, sp, 0), 0.0)

    def test_negative_scale_flips_sign(self):
        codes = [64] * self.K                      # +0.5 in every block
        scales = [1.0] * (self.K // QK_K)
        row = build_block(0x3c00, [33] * 8, [1] * 256) * (self.K // QK_K)   # ls-32 = +1
        pos = call_kernel(row, codes, scales, self.K)
        w = []
        for b in range(self.K // QK_K):
            w += iq4xs_dequant_block(row, b * BLOCK_BYTES)
        xhat = dequant_q8_k(codes, scales)
        row_neg = build_block(0xbc00, [33] * 8, [1] * 256) * (self.K // QK_K)
        neg = call_kernel(row_neg, codes, scales, self.K)
        self.assertGreater(abs(pos), 0.0)
        self.assertAlmostEqual(pos, -neg, places=3)
        self.assertLess(rel_err(pos, dot_ref(w, xhat)), 2e-3)


@unittest.skipUnless(os.path.exists(TRUNK), "IQ4_XS trunk not found: %s" % TRUNK)
class TestRealExpertRows(unittest.TestCase):
    ROWS = 64
    TENSOR = "blk.1.ffn_gate_exps.weight"

    @classmethod
    def setUpClass(cls):
        tensors, cls.data_base = read_gguf(TRUNK)
        dtype, dims, cls.tensor_off = tensors[cls.TENSOR]
        assert dtype == 23, (cls.TENSOR, dtype)         # IQ4_XS
        cls.K, cls.N, cls.experts = dims
        cls.stride = (cls.K // 256) * BLOCK_BYTES
        cls.f = open(TRUNK, "rb")

    @classmethod
    def tearDownClass(cls):
        cls.f.close()

    def test_real_rows_match_reference(self):
        rng = random.Random(4711)
        x = [f32(rng.gauss(0.0, 0.02)) for _ in range(self.K)]
        codes, scales = quantize_q8_k(x)
        xhat = dequant_q8_k(codes, scales)
        worst, magnitudes = 0.0, []
        for _ in range(self.ROWS):
            expert = rng.randrange(self.experts)
            row_index = rng.randrange(self.N)
            self.f.seek(self.data_base + self.tensor_off
                        + (expert * self.N + row_index) * self.stride)
            row = self.f.read(self.stride)
            w = []
            for b in range(self.K // QK_K):
                w += iq4xs_dequant_block(row, b * BLOCK_BYTES)
            got = call_kernel(row, codes, scales, self.K)
            want = dot_ref(w, xhat)
            worst = max(worst, rel_err(got, want))
            magnitudes.append(max(abs(v) for v in w))
        print("\n  real expert rows (%s): worst rel. err over %d rows = %.2e, "
              "max |w| = %.3f" % (self.TENSOR, self.ROWS, worst, max(magnitudes)))
        self.assertLess(worst, 2e-3)
        self.assertLess(max(magnitudes), 1.0)   # a plausible IQ4_XS expert weight

    def _expert_slab(self):
        """One expert's gate projection: N rows x row stride, straight from the trunk."""
        self.f.seek(self.data_base + self.tensor_off)
        return self.f.read(self.N * self.stride)

    def test_batch_matches_scalar_kernel(self):
        slab = self._expert_slab()
        rows_buf = ctypes.create_string_buffer(slab, len(slab))
        codes, scales = [7] * self.K, [1.0] * (self.K // QK_K)
        out = (ctypes.c_float * self.N)()
        rp, xp, sp, *_keep = buffers(slab, codes, scales)
        lib.iq4xs_dot_rows_q8k(ctypes.cast(out, ctypes.c_void_p), rp, self.stride, xp, sp,
                               self.N, self.K)
        for i in (0, 1, 17, self.N // 2, self.N - 1):
            one = call_kernel(slab[i * self.stride:(i + 1) * self.stride], codes, scales, self.K)
            self.assertAlmostEqual(out[i], one, delta=1e-5, msg="row %d" % i)

    def test_throughput(self):
        """Honest single-core rate: one ctypes call computes a whole projection (512 rows)."""
        slab = self._expert_slab()
        codes, scales = [7] * self.K, [1.0] * (self.K // QK_K)
        out = (ctypes.c_float * self.N)()
        rp, xp, sp, *_keep = buffers(slab, codes, scales)
        op = ctypes.cast(out, ctypes.c_void_p)
        iterations = 400                            # 400 x 512 rows
        start = time.perf_counter_ns()
        for _ in range(iterations):
            lib.iq4xs_dot_rows_q8k(op, rp, self.stride, xp, sp, self.N, self.K)
        ns = (time.perf_counter_ns() - start) / iterations / self.N
        gb = self.stride / ns
        print("  iq4xs_dot_rows_q8k K=%d: %7.1f ns/row -> %.2f Mrows/s, %.2f GB/s per core, "
              "%6.1f us per expert projection (%d rows)"
              % (self.K, ns, 1000 / ns, gb, self.N * ns / 1000, self.N))
        self.assertGreater(ns, 0)


@unittest.skipUnless(os.path.exists(TRUNK), "IQ4_XS trunk not found: %s" % TRUNK)
class TestQ4KExpertRows(unittest.TestCase):
    """`ffn_down_exps` is Q4_K in the UD-IQ4_XS export - the other half of an expert."""

    TENSOR = "blk.1.ffn_down_exps.weight"
    ROWS = 48

    @classmethod
    def setUpClass(cls):
        tensors, cls.data_base = read_gguf(TRUNK)
        dtype, dims, cls.tensor_off = tensors[cls.TENSOR]
        assert dtype == 12, (cls.TENSOR, dtype)         # Q4_K
        cls.K, cls.N, cls.experts = dims
        cls.stride = (cls.K // 256) * 144
        cls.f = open(TRUNK, "rb")
        lib.q4k_dot_q8k.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint64]
        lib.q4k_dot_q8k.restype = ctypes.c_float
        lib.q4k_dot_rows_q8k.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint64] * 2
        lib.q4k_dot_rows_q8k.restype = None

    @classmethod
    def tearDownClass(cls):
        cls.f.close()

    def test_scale_bits_match_ggml_unpack(self):
        """My direct sc/mn formulas must equal ggml's utmp shuffle (the semantics we copy)."""
        rng = random.Random(99)
        for _ in range(200):
            s = bytes(rng.randrange(256) for _ in range(12))
            mine = q4k_scales(s)
            gg = q4k_scales_via_utmp_dance(s)
            self.assertEqual(mine, gg, s.hex())

    def test_synthetic_block(self):
        rng = random.Random(7)
        for d_bits, dmin_bits in ((0x3c00, 0x3800), (0x3800, 0x3c00), (0x2d66, 0x0f00)):
            for sc, mn in (([63] * 8, [0] * 8), ([0] * 8, [63] * 8),
                           ([1, 2, 3, 4, 5, 6, 7, 8], [63, 0, 31, 32, 15, 16, 1, 62])):
                codes = [rng.randrange(16) for _ in range(256)]
                row = build_q4k_block(d_bits, dmin_bits, sc, mn, codes)
                w = q4k_dequant_block(row)
                x = [f32(rng.uniform(-1, 1)) for _ in range(256)]
                xq, xs = quantize_q8_k(x)
                xb = q8_k_block_sums(xq)
                xhat = dequant_q8_k(xq, xs)
                got = call_q4k(row, xq, xs, xb, 256)
                self.assertLess(rel_err(got, dot_ref(w, xhat)), 2e-3, "d=0x%04x" % d_bits)
        # a zero activation must give exactly zero, whatever the weights say
        self.assertEqual(call_q4k(build_q4k_block(0x3c00, 0x3c00, [7] * 8, [3] * 8, [5] * 256),
                                  [0] * 256, [1.0], q8_k_block_sums([0] * 256), 256), 0.0)

    def test_real_rows_match_reference(self):
        rng = random.Random(1901)
        x = [f32(rng.gauss(0.0, 0.02)) for _ in range(self.K)]
        xq, xs = quantize_q8_k(x)
        xb = q8_k_block_sums(xq)
        xhat = dequant_q8_k(xq, xs)
        worst, mags = 0.0, []
        for _ in range(self.ROWS):
            expert = rng.randrange(self.experts)
            row_index = rng.randrange(self.N)
            self.f.seek(self.data_base + self.tensor_off
                        + (expert * self.N + row_index) * self.stride)
            row = self.f.read(self.stride)
            w = []
            for b in range(self.K // QK_K):
                w += q4k_dequant_block(row, b * 144)
            got = call_q4k(row, xq, xs, xb, self.K)
            worst = max(worst, rel_err(got, dot_ref(w, xhat)))
            mags.append(max(abs(v) for v in w))
        print("\n  real Q4_K rows (%s): worst rel. err over %d rows = %.2e, max |w| = %.3f"
              % (self.TENSOR, self.ROWS, worst, max(mags)))
        self.assertLess(worst, 2e-3)
        self.assertLess(max(mags), 1.0)

    def test_batch_matches_scalar_and_throughput(self):
        self.f.seek(self.data_base + self.tensor_off)
        slab = ctypes.create_string_buffer(self.f.read(self.N * self.stride), self.N * self.stride)
        xq, xs = [7] * self.K, [1.0] * (self.K // QK_K)
        xb = q8_k_block_sums(xq)
        out = (ctypes.c_float * self.N)()
        rp = ctypes.cast(slab, ctypes.c_void_p)
        xp = ctypes.cast(ctypes.create_string_buffer(bytes(bytearray(c & 0xFF for c in xq)), self.K),
                         ctypes.c_void_p)
        sp = ctypes.cast((ctypes.c_float * len(xs))(*xs), ctypes.c_void_p)
        bp = ctypes.cast((ctypes.c_int32 * len(xb))(*xb), ctypes.c_void_p)
        op = ctypes.cast(out, ctypes.c_void_p)
        lib.q4k_dot_rows_q8k(op, rp, self.stride, xp, sp, bp, self.N, self.K)
        base = ctypes.addressof(slab)
        for i in (0, 1, 333, self.N - 1):
            one = call_q4k(ctypes.string_at(base + i * self.stride, self.stride), xq, xs, xb, self.K)
            self.assertAlmostEqual(out[i], one, delta=1e-4, msg="row %d" % i)
        iterations = 200
        start = time.perf_counter_ns()
        for _ in range(iterations):
            lib.q4k_dot_rows_q8k(op, rp, self.stride, xp, sp, bp, self.N, self.K)
        ns = (time.perf_counter_ns() - start) / iterations / self.N
        print("  q4k_dot_rows_q8k K=%d: %7.1f ns/row -> %.2f Mrows/s, %.2f GB/s per core, "
              "%7.1f us per down projection (%d rows)"
              % (self.K, ns, 1000 / ns, self.stride / ns, self.N * ns / 1000, self.N))
        self.assertGreater(ns, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
