# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Regression tests for PDF null tokens in the built-in reader."""

import unittest
import zlib
from unittest.mock import patch

from maya_app.serve import pdf


def _invoice_pdf() -> bytes:
    content = b"BT /F1 12 Tf 72 720 Td (Invoice 42) Tj ET"
    # Encode in reverse filter order, using PNG Up (2) on one-byte rows.
    rows = bytearray()
    previous = 0
    for byte in content.hex().encode("ascii") + b">":
        rows.extend((2, (byte - previous) % 256))
        previous = byte
    stream = zlib.compress(rows)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Filter [/FlateDecode /ASCIIHexDecode] "
        b"/DecodeParms [<< /Predictor 12 /Columns 1 >> null] /Length %d >>\n"
        b"stream\n%s\nendstream" % (len(stream), stream),
    ]
    data = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (number, obj)
    xref = len(data)
    size = len(objects) + 1
    data += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for offset in offsets:
        data += b"%010d 00000 n \n" % offset
    data += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n" % (size, xref)
    return bytes(data) + b"%%EOF\n"


class PdfNullTests(unittest.TestCase):
    def test_decode_parms_preserve_filter_positions(self):
        lexer = pdf.Lexer(b"<< /Filter [/FlateDecode /ASCIIHexDecode] "
                          b"/DecodeParms [<< /Predictor 12 /Columns 3 >> null] /Length 12 >>")
        self.assertEqual(lexer.value(), {
            "Filter": ["FlateDecode", "ASCIIHexDecode"],
            "DecodeParms": [{"Predictor": 12, "Columns": 3}, None],
            "Length": 12,
        })

    def test_array_with_multiple_nulls(self):
        self.assertEqual(pdf.Lexer(b"[null 1 null]").value(), [None, 1, None])

    def test_null_dictionary_values(self):
        lexer = pdf.Lexer(b"<< /First null /Count 1 /Last null >>")
        self.assertEqual(lexer.value(), {"First": None, "Count": 1, "Last": None})

    def test_page_text_with_null_decode_parms(self):
        self.assertEqual(pdf.text_pages(_invoice_pdf()), ["Invoice 42"])

    def test_extract_without_poppler(self):
        # The built-in reader uses the supplied bytes, so no temporary file is needed.
        with (patch.object(pdf.shutil, "which", return_value=None),
              patch.object(pdf, "tempfile"), patch.object(pdf, "Path")):
            result = pdf.extract(_invoice_pdf(), want_images=False, text_limit=1024)
        self.assertEqual(result.get("text"), "Invoice 42", result)
