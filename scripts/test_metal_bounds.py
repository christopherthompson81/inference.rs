import unittest

from metal_bounds import known, reports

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


if __name__ == "__main__":
    unittest.main()
