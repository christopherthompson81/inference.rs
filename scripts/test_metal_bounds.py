import unittest

from metal_bounds import known, reports, unexplained

STAMP = "2026-12-28 23:07:51.749 inference_tensor-40c02ca1e9653c2e[18282:32540844] "
LOG = f"""{STAMP}Metal API Validation Enabled
{STAMP}Metal GPU Validation Enabled
Invalid device load at offset 20, executing kernel function: "copy"\x20
buffer: <unnamed>, length:20, resident:Read Write
pipeline: "(null)", UID: "0690EA4D" encoder: "0", dispatch: 0
	* frame #0: copy() - /program_source:8:52


Invalid threadgroup load at offset 32772, executing kernel function: "carg_block_sort_float32_uint32_bn512_tn8"\x20

pipeline: "(null)", UID: "0690EA4D" encoder: "0", dispatch: 1
	* frame #0: merge_step() - /program_source:213:16
{STAMP}Copy From Buffer Validation
size(0) must not be 0.
{STAMP}length(24) must be a multiple of 16 bytes.
{STAMP}length(24) must be a multiple of 16 bytes.
"""

PANIC = "thread 'a::test' (38951077) panicked at crates/a/src/lib.rs:599:5:"


def gap_log(new="", closed=""):
    def debug(gaps):
        return "[\n" + "".join(f'    "{gap}",\n' for gap in gaps.split(";")) + "]" if gaps else "[]"

    return f"{PANIC}\nthe gaps differ from metal.gaps\nnew: {debug(new)}\nclosed: {debug(closed)}\n"


class MetalBoundsTest(unittest.TestCase):
    def test_a_log_gives_its_reports(self):
        self.assertEqual(
            reports(LOG),
            {
                "device load past the end in copy at offset 20 of 20 bytes copy() - /program_source:8:52": 1,
                "threadgroup load past the end in carg_block_sort_float32_uint32_bn512_tn8 at offset 32772 "
                "merge_step() - /program_source:213:16": 1,
                "Copy From Buffer Validation: size(0) must not be 0.": 1,
                "length(24) must be a multiple of 16 bytes.": 2,
            },
        )

    def test_only_the_listed_reports_are_known(self):
        self.assertEqual([bool(known(report)) for report in reports(LOG)], [False, True, False, False])

    def test_products_metal_miscompiles_are_let_through(self):
        for log in (
            gap_log("q8_0_70_rows f32 off;isq_q4_0_8_rows bf16 off;gptq4_8_rows f16 off;gguf_bert_embed f32 off"),
            f"{PANIC}\nwrong products:\nQ8_0, 64 rows, x [2, 3, 96]: 0 off by 9.6 of 55.3\nF16, 1x32, x [1, 32]: off by 0.2\n",
            f"{PANIC}\nq8_1 64x512, F32 x [8, 512]: off by 0.19\ncase products: FAILED in 15.11ms: panicked\n"
            f"{PANIC}\nfailing cases: products\n",
        ):
            self.assertEqual(unexplained(log), [])

    def test_any_other_failure_counts(self):
        for log, wrong in (
            (gap_log("q8_0_70_rows f32 off;q5_0_70_rows f32 off"), ["q5_0_70_rows f32 off"]),
            (gap_log("llama f16 off"), ["llama f16 off"]),
            (gap_log("q8_0_70_rows f32 error"), ["new: q8_0_70_rows f32 error"]),
            (gap_log(closed="q8_0_70_rows f32 off"), ["closed: q8_0_70_rows f32 off"]),
            (f"{PANIC}\nwrong products:\nQ8_0, 1 rows: 0 off by 1\nBF16, 1x32: off by 0.2\n", ["BF16, 1x32"]),
            (f"{PANIC}\nq8_0: values written past the output\n", ["q8_0: values written past the output"]),
            ("case products: FAILED in 1ms: Msg(..)\n", ["case products: FAILED in 1ms: Msg(..)"]),
            ("test failed\n", ["a failure the log does not name"]),
        ):
            self.assertEqual(unexplained(log), wrong)


if __name__ == "__main__":
    unittest.main()
