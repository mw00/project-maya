# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""Exercise the text and binary boundaries without a device."""
import unittest

import contract_audit
import scan_ulea


def sass(*ops):
    lines = ["arch = sm_120", "Function : sample"]
    for i, op in enumerate(ops):
        lines.append(op if op.startswith("Function") else f"/*{16*i:04x}*/ {op} ;")
    return scan_ulea.scan(lines)[1]


class Audit(unittest.TestCase):
    narrow = "ULEA UR4, UR3, UR2, 0x7"
    wide = "UIADD3.64 UR6, UR0, UR4, URZ"

    def test_live_offset(self):
        self.assertTrue(sass(self.narrow, "NOP", self.wide))
        self.assertTrue(sass(self.narrow, "IADD.64 R2, R2, UR4"))
        self.assertFalse(sass(self.narrow, "LDCU.64 UR4, c[0][0]", self.wide))
        self.assertTrue(sass(self.narrow, "UMOV UR8, UR4", self.wide.replace("UR4","UR8")))

    def test_carry_chain(self):
        low = "UIADD3 UR4, UP0, UPT, UR4, UR6, URZ"
        high = "UIADD3.X UR5, UPT, UPT, URZ, UR7, URZ, UP0, !UPT"
        self.assertTrue(sass(self.narrow, low, high))
        self.assertFalse(sass(self.narrow, low, high.replace("UP0","UP2")))
        self.assertFalse(sass(self.narrow, low, "Function : other", high))

    def test_no_data_flow(self):
        for op in ("UMOV UR4, URZ", "Function : next", "ULEA.HI.X UR5, UR3, URZ, 0x7, UP0"):
            self.assertFalse(sass(self.narrow, op, self.wide))
        self.assertFalse(sass(self.narrow, self.wide.replace("UR4","UR40")))
        self.assertFalse(sass("ULEA UR4, UP0, UR3, UR2, 0x7", self.wide))

    def test_no_input(self):
        with self.assertRaises(ValueError):
            scan_ulea.scan([])
        with self.assertRaises(ValueError):
            scan_ulea.scan(["arch = sm_100", "Function : empty"])

    def test_decode_paths(self):
        for name in ("q4g_fitq_dp4a_entry", "q4g_fitq_amd_dec512_entry", "q4k_gdn_out_t1_entry",
                     "q4k_gemvm_entry", "q4k_moe_down_slots_entry", "q4k_attn_fast_entry"):
            self.assertTrue(contract_audit.HOT.search(name), name)
        self.assertFalse(contract_audit.HOT.search("q4k_gemm_mma_entry"))

    def test_resources(self):
        row = dict(name="q4k_gemv_entry", registers=32, shared=48*1024, spill_bytes=0)
        self.assertEqual(contract_audit.violations(row), [])
        row.update(spill_bytes=4)
        self.assertEqual(contract_audit.violations(row), ["decode spills"])
        row.update(spill_bytes=None, spilled_registers=1)
        self.assertEqual(contract_audit.violations(row), ["decode spills"])
        row.update(shared=48*1024+1, registers=0, narrow_offsets=[1])
        self.assertEqual(len(contract_audit.violations(row)), 4)

    def test_copy(self):
        self.assertTrue(contract_audit.BLOCKING.search("Q4G(Memcpy)(out, in, n, kind)"))
        self.assertFalse(contract_audit.BLOCKING.search("Q4G(MemcpyAsync)(out, in, n, kind, q)"))


if __name__ == "__main__":
    unittest.main()
