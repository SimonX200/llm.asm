"""Host unit tests for ple_dequant.inc - the n-gram (PLE) row dequantizers.

Runs the REAL NASM routines that qwen4_ple_stage() calls per head, out of a shared
library built by `make test-ple`, against a struct-only reference:

  * synthetic Q8_0 rows: the full int8 code range, f16 scale edges (0, -0, subnormal,
    max normal), four blocks per row;
  * IQ4_NL regression: the codebook path that shipped before Q8_0 support;
  * f16 -> f32 conversion including inf/NaN bit patterns;
  * real rows read out of the GGUF shards on disk when present
    (LLMASM_MODEL_DIR, default /ai/strata/data/models/qwen4-35b-a3b):
      Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf   per_layer_token_embd.weight Q8_0
      Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf  per_layer_token_embd.weight IQ4_NL

Both quantizers produce values that are exactly representable in binary32 (an 11-bit
f16 scale times an at most 8-bit integer code), so every comparison is bit-exact.

Usage: python3 -B tests/test_ple_dequant.py build/libple_test.so
"""
import ctypes
import math
import os
import random
import struct
import sys
import time
import unittest

LIB_PATH = os.path.abspath(sys.argv.pop(1) if len(sys.argv) > 1 else "build/libple_test.so")
MODEL_DIR = os.environ.get("LLMASM_MODEL_DIR", "/ai/strata/data/models/qwen4-35b-a3b")
Q8_SHARD = os.path.join(MODEL_DIR, "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
IQ4NL_SHARD = os.path.join(MODEL_DIR, "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
ROW_ELEMS = 128
DTYPES = {8: ("Q8_0", 34), 20: ("IQ4_NL", 18)}
KVALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

lib = ctypes.CDLL(LIB_PATH)
for name in ("ple_test_iq4nl_128", "ple_test_q8_0_128"):
    fn = getattr(lib, name)
    fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p]
    fn.restype = None
lib.ple_test_f16_to_f32.argtypes = [ctypes.c_uint16]
lib.ple_test_f16_to_f32.restype = ctypes.c_float


def f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def half(bits):
    """IEEE-754 binary16 bit pattern as the exact double it denotes."""
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def out_buf():
    return (ctypes.c_float * ROW_ELEMS)()


def run(which, row):
    """Call the NASM dequantizer on `row` bytes and return the 128 floats as bit patterns."""
    out = out_buf()
    buf = ctypes.create_string_buffer(bytes(row), len(row))
    getattr(lib, "ple_test_%s_128" % which)(out, ctypes.cast(buf, ctypes.c_void_p))
    return [f32_bits(x) for x in out]


def ref_q8_0(row):
    """Q8_0 row: four blocks of [f16 d][32 int8] -> 128 binary32 values."""
    vals = []
    for blk in range(4):
        d = half(struct.unpack_from("<H", row, blk * 34)[0])
        vals += [d * q for q in struct.unpack_from("<32b", row, blk * 34 + 2)]
    return [f32_bits(v) for v in vals]


def ref_iq4nl(row):
    """IQ4_NL row: four blocks of [f16 d][16 bytes, low nibble = elem j, high = j + 16]."""
    vals = []
    for blk in range(4):
        base = blk * 18
        d = half(struct.unpack_from("<H", row, base)[0])
        for j in range(16):
            q = row[base + 2 + j]
            vals.append(d * KVALUES[q & 15])
        for j in range(16):
            q = row[base + 2 + j]
            vals.append(d * KVALUES[q >> 4])
    return [f32_bits(v) for v in vals]


def q8_row(d_bits, codes):
    row = b""
    for blk in range(4):
        row += struct.pack("<H", d_bits) + struct.pack("<32b", *codes[blk * 32:blk * 32 + 32])
    return row


def iq4nl_row(d_bits, nibbles):
    row = b""
    for blk in range(4):
        qs = bytes(nibbles[blk * 32 + j] | (nibbles[blk * 32 + 16 + j] << 4) for j in range(16))
        row += struct.pack("<H", d_bits) + qs
    return row


def read_ple_table(path):
    """(data_base, dtype, rows, row_bytes) of the single PLE tensor in a shard."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("%s is not a GGUF file" % path)
        version, = struct.unpack("<I", f.read(4))
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        assert version == 3, version
        widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        align = 32
        for _ in range(n_kv):
            key_len, = struct.unpack("<Q", f.read(8))
            key = f.read(key_len).decode("utf-8", "replace")
            vtype, = struct.unpack("<I", f.read(4))
            if vtype == 8:                       # string
                slen, = struct.unpack("<Q", f.read(8))
                f.seek(slen, 1)
            elif vtype == 9:                     # array
                etype, = struct.unpack("<I", f.read(4))
                count, = struct.unpack("<Q", f.read(8))
                width = widths[etype] if etype != 8 else None
                if width is None:
                    for _ in range(count):
                        slen, = struct.unpack("<Q", f.read(8))
                        f.seek(slen, 1)
                else:
                    f.seek(count * width, 1)
            else:                                # scalar
                if vtype not in widths:
                    raise ValueError("metadata type %d unsupported" % vtype)
                raw = f.read(widths[vtype])
                if vtype == 4 and key == "general.alignment":
                    align = struct.unpack("<I", raw)[0]
        name_len, = struct.unpack("<Q", f.read(8))
        name = f.read(name_len).decode()
        ndim, = struct.unpack("<I", f.read(4))
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndim)]
        dtype, _offset = struct.unpack("<IQ", f.read(12))
        assert name == "per_layer_token_embd.weight", name
        assert n_tensors == 1, n_tensors
        header_end = f.tell()
    kind, per_block = DTYPES[dtype]
    assert dims[0] % 32 == 0, dims
    return (header_end + align - 1) // align * align, kind, dims[1], (dims[0] // 32) * per_block


class TestF16Converter(unittest.TestCase):
    CASES = [0x0000, 0x8000, 0x3c00, 0xbc00, 0x0001, 0x03ff, 0x7b7f, 0x7c00, 0xfc00, 0x3800,
             0x33c3, 0x7bff]

    def test_finite_bit_patterns(self):
        for bits in self.CASES:
            value = half(bits)
            if math.isinf(value) or math.isnan(value):
                continue
            self.assertEqual(f32_bits(lib.ple_test_f16_to_f32(bits)), f32_bits(value),
                             "f16 0x%04x" % bits)

    def test_inf_and_nan(self):
        self.assertTrue(math.isinf(lib.ple_test_f16_to_f32(0x7c00)))
        self.assertTrue(math.isinf(lib.ple_test_f16_to_f32(0xfc00)))
        self.assertTrue(math.isnan(lib.ple_test_f16_to_f32(0x7e00)))


class TestQ8_0Rows(unittest.TestCase):
    def test_full_code_range(self):
        for codes in (list(range(-128, 0)), list(range(0, 128))):
            row = q8_row(0x3c00, codes)                      # d = 1.0, one row per half
            self.assertEqual(run("q8_0", row), ref_q8_0(row))

    def test_scale_edges(self):
        rng = random.Random(20261214)
        codes = [rng.randrange(-128, 128) for _ in range(ROW_ELEMS)]
        for bits in (0x0000, 0x8000, 0x3c00, 0xbc00, 0x0001, 0x03ff, 0x7b7f, 0x3800, 0x33c3):
            row = q8_row(bits, codes)
            self.assertEqual(run("q8_0", row), ref_q8_0(row), "d bits 0x%04x" % bits)

    def test_negative_scale_matches_sign(self):
        codes = [-128, -1, 0, 1, 127] * 25 + [-128, 127, 0, 1]
        row = q8_row(0xbc00, codes[:ROW_ELEMS])              # d = -1.0
        got = run("q8_0", row)
        self.assertEqual(got, ref_q8_0(row))
        self.assertNotEqual(got, [0.0] * ROW_ELEMS)


class TestIQ4_NLRows(unittest.TestCase):
    def test_all_nibbles(self):
        nibbles = [i % 16 for i in range(ROW_ELEMS)]
        row = iq4nl_row(0x3c00, nibbles)
        self.assertEqual(run("iq4nl", row), ref_iq4nl(row))

    def test_random_rows(self):
        rng = random.Random(7)
        for _ in range(64):
            nibbles = [rng.randrange(16) for _ in range(ROW_ELEMS)]
            row = iq4nl_row(rng.choice([0x3c00, 0xbc00, 0x3800, 0x0001, 0x4248]), nibbles)
            self.assertEqual(run("iq4nl", row), ref_iq4nl(row))


@unittest.skipUnless(os.path.exists(Q8_SHARD), "Q8_0 PLE shard not found: %s" % Q8_SHARD)
class TestRealQ8_0Shard(unittest.TestCase):
    ROWS = 4096

    @classmethod
    def setUpClass(cls):
        cls.base, cls.kind, cls.rows, cls.row_bytes = read_ple_table(Q8_SHARD)
        assert cls.kind == "Q8_0" and cls.row_bytes == 136, (cls.kind, cls.row_bytes)
        cls.f = open(Q8_SHARD, "rb")

    @classmethod
    def tearDownClass(cls):
        cls.f.close()

    def test_random_rows_bit_exact(self):
        rng = random.Random(20261214)
        bad = 0
        for _ in range(self.ROWS):
            idx = rng.randrange(self.rows)
            self.f.seek(self.base + idx * self.row_bytes)
            row = self.f.read(self.row_bytes)
            if run("q8_0", row) != ref_q8_0(row):
                bad += 1
        self.assertEqual(bad, 0, "%d of %d real rows mismatched" % (bad, self.ROWS))

    def test_dequant_throughput(self):
        self.f.seek(self.base)
        row = self.f.read(self.row_bytes)
        buf = ctypes.create_string_buffer(row, len(row))
        out = out_buf()
        ptr = ctypes.cast(buf, ctypes.c_void_p)
        iterations = 100_000
        start = time.perf_counter_ns()
        for _ in range(iterations):
            lib.ple_test_q8_0_128(out, ptr)
        ns = (time.perf_counter_ns() - start) / iterations
        print("\n  Q8_0   row: %6.1f ns/row -> %.1f Mrows/s (%.1f GB/s read)"
              % (ns, 1000 / ns, self.row_bytes / ns))


@unittest.skipUnless(os.path.exists(IQ4NL_SHARD), "IQ4_NL PLE shard not found: %s" % IQ4NL_SHARD)
class TestRealIQ4_NLShard(unittest.TestCase):
    ROWS = 2048

    @classmethod
    def setUpClass(cls):
        cls.base, cls.kind, cls.rows, cls.row_bytes = read_ple_table(IQ4NL_SHARD)
        assert cls.kind == "IQ4_NL" and cls.row_bytes == 72, (cls.kind, cls.row_bytes)
        cls.f = open(IQ4NL_SHARD, "rb")

    @classmethod
    def tearDownClass(cls):
        cls.f.close()

    def test_random_rows_bit_exact(self):
        rng = random.Random(1234)
        bad = 0
        for _ in range(self.ROWS):
            idx = rng.randrange(self.rows)
            self.f.seek(self.base + idx * self.row_bytes)
            row = self.f.read(self.row_bytes)
            if run("iq4nl", row) != ref_iq4nl(row):
                bad += 1
        self.assertEqual(bad, 0, "%d of %d real rows mismatched" % (bad, self.ROWS))

    def test_dequant_throughput(self):
        self.f.seek(self.base)
        row = self.f.read(self.row_bytes)
        buf = ctypes.create_string_buffer(row, len(row))
        out = out_buf()
        ptr = ctypes.cast(buf, ctypes.c_void_p)
        iterations = 100_000
        start = time.perf_counter_ns()
        for _ in range(iterations):
            lib.ple_test_iq4nl_128(out, ptr)
        ns = (time.perf_counter_ns() - start) / iterations
        print("  IQ4_NL row: %6.1f ns/row -> %.1f Mrows/s (%.1f GB/s read)"
              % (ns, 1000 / ns, self.row_bytes / ns))


if __name__ == "__main__":
    unittest.main(verbosity=2)
