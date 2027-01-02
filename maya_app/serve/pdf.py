# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""maya_app/serve/pdf.py - the chat page's PDF attachments (#837): a PDF comes back as its text when it carries a text
layer, and as its first pages in pictures when it does not (a scanned one, a print of slides).

The work is poppler's when it is on PATH - pdftotext with -layout, and pdftoppm for the pages - looked up with
shutil.which at every call.  Maya installs nothing system-wide, so without poppler (most Windows and macOS PCs)
the built-in PDF reader reads the PDF in pure Python instead: the text layer, and a scanned page's own picture (the JPEG
or image a scanner stored).  Only what neither can read gets an error, naming poppler as the way to read more.

    extract(data, want_images=..., text_limit=...) -> a JSON-ready dict, one of:
      {"kind": "text", "text", "pages", "truncated", "note"}                the text layer, capped at text_limit
      {"kind": "images", "pages", "images": [{"name", "data"}], "note"}     the first pages as PNG / JPEG data URLs,
                                                                            for the vision path like any attachment
      {"error": {"message"}}                                                encrypted, nothing readable, too slow

text_limit is the page's health.max_text_file (the server's text_file_limit), so an extracted text is never larger
than a file the reader could have attached by hand; the rest is cut and said so.
"""
from __future__ import annotations

import base64
import shutil
import subprocess
import tempfile
from pathlib import Path

import re
import struct
import time
import zlib

TEXT_FLOOR = 200          # less than this many characters after stripping and the "text" is page furniture: the
                          # PDF is treated as scanned and its pages go to pictures instead
MAX_PAGES = 6             # a scanned PDF's pages per attachment: every one costs the sender's vision_max_tokens
DPI = 100                 # (pdftoppm's own default: enough for the encoders, and a page is ~1 MB of PNG at it)
TIMEOUT_S = 30            # one PDF is never worth holding the request worker longer than this
NEED_POPPLER = ("poppler on this PC reads more PDFs (Ubuntu/Debian: sudo apt install poppler-utils; Arch: sudo pacman "
                "-S poppler; macOS: brew install poppler; Windows: scoop install poppler), then restart Maya")


def _run(tool: str, args: list[str]) -> subprocess.CompletedProcess | None:
    """One poppler call, or None when it could not run; runs out of time raises TimeoutError (extract turns it into
    the error the page toasts)."""
    try:
        return subprocess.run([tool, *args], capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"{Path(tool).name} took over {TIMEOUT_S} s with this PDF") from None
    except OSError:
        return None


def page_count(pdf: Path) -> int | None:
    """The PDF's page count by pdfinfo, when poppler carries it and it says; None otherwise (never fatal: the
    count only decorates the toast)."""
    info = shutil.which("pdfinfo")
    if info is None:
        return None
    try:
        r = _run(info, [str(pdf)])
    except TimeoutError:
        return None
    if r is None or r.returncode != 0:
        return None
    for line in r.stdout.splitlines():
        if line.startswith("Pages:"):
            try:
                return int(line.split()[1])
            except (ValueError, IndexError):
                return None
    return None


def _text_of(pdftotext: str, pdf: Path, cap: int) -> str | None:
    """The PDF's text layer, -layout to keep columns and indentation; None when pdftotext cannot read the file.
    At most a little over `cap` characters are read - the caller cuts, and a bigger text than the cap is one
    keystroke of a PDF nobody asked to hold whole."""
    out = pdf.with_suffix(".txt")
    try:
        r = _run(pdftotext, ["-q", "-layout", str(pdf), str(out)])
        if r is None or r.returncode != 0:
            return None
        with out.open("rb") as stream:
            return stream.read(cap + 4096).decode("utf-8", "replace")
    except OSError:
        return None      # (a broken poppler install, or a tempdir that vanished: not a readable PDF)
    finally:
        out.unlink(missing_ok=True)


def _pictures(pdftoppm: str, pdf: Path) -> list[bytes] | None:
    """The first MAX_PAGES pages as PNG bytes, in page order; None when pdftoppm cannot render the file."""
    base = pdf.with_name("page")
    # -l caps the work: pdftoppm numbers its output by the page's width (page-1.png, page-01.png at ten or more),
    # so the files are ordered by the number in their name, not by the name itself
    try:
        r = _run(pdftoppm, ["-png", "-r", str(DPI), "-f", "1", "-l", str(MAX_PAGES), str(pdf), str(base)])
        if r is None or r.returncode != 0:
            return None
        pages = sorted(pdf.parent.glob("page-*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
        return [p.read_bytes() for p in pages[:MAX_PAGES]]
    except (OSError, ValueError):
        return None




def _as_text(body: str, pages: int | None, text_limit: int) -> dict:
    """The text layer as the attachment, cut at the page's own text-file limit with the cut said."""
    cut = len(body) > text_limit
    out = {"kind": "text", "text": body[:text_limit], "pages": pages, "truncated": cut}
    if cut:
        out["note"] = f"cut at {text_limit} characters - the text-file limit for this model's context"
    return out


def _as_pictures(pages: list[tuple[str, bytes]], total: int | None) -> dict:
    """The pages' pictures as data URLs, in the shape an image attachment takes (the chat sends them onward as any
    other picture, through the vision path it already has)."""
    out = {"kind": "images", "pages": len(pages),
           "images": [{"name": f"page {i + 1}", "data": f"data:{mime};base64," + base64.b64encode(p).decode()}
                      for i, (mime, p) in enumerate(pages)]}
    if total and total > len(pages):
        out["note"] = f"the first {len(pages)} of {total} pages"
    return out


def _extract_into(pdf: Path, data: bytes, *, want_images: bool, text_limit: int, pdftotext: str | None,
                  pdftoppm: str | None, text_only: str | None = None) -> dict:
    """The route out of the tempdir that holds the PDF: text, pages or the error that says why neither came out.
    poppler first when it is there; the built-in PDF reader where it is not, or where it read nothing.  text_only: the
    model's name when it has no vision tower at all (GLM-5.3) - the error then says so, not "images are off"."""
    body, total, problem = (_text_of(pdftotext, pdf, text_limit) or "").strip() if pdftotext else "", None, None
    if len(body) < TEXT_FLOOR:
        try:
            pages = text_pages(data)
            total = len(pages)
            own = "\n\n".join(p for p in pages if p).strip()
            if len(own) > len(body):
                body = own
        except PdfError as e:
            problem = str(e)
    if len(body) >= TEXT_FLOOR:
        return _as_text(body, page_count(pdf) or total, text_limit)
    # too little text to be the attachment: the pages are, when they can go; else whatever little text there
    # is still beats an error (a PDF with a stray page number says more than nothing)
    if want_images:
        pics = [("image/png", p) for p in (_pictures(pdftoppm, pdf) or [])] if pdftoppm else []
        if not pics and problem is None:
            try:
                pics = page_pictures(data, MAX_PAGES)
            except PdfError as e:
                problem = str(e)
        if pics:
            return _as_pictures(pics, page_count(pdf) or total)
    if body:
        return _as_text(body, page_count(pdf) or total, text_limit)
    if problem:
        return {"error": {"message": problem}}
    if not want_images and text_only:
        return {"error": {"message": f"this PDF has no text layer (a scanned one), and {text_only} reads text only: "
                                     "it has no vision tower to read its pages as pictures - attach the document's "
                                     "text instead"}}
    if not want_images:
        return {"error": {"message": "this PDF has no text layer, and its pages cannot be sent as pictures: this "
                                     "model runs without images (Models › Engine settings turns them on when it can)"}}
    return {"error": {"message": "nothing readable came out of this PDF" +
                                 (f" - {NEED_POPPLER}" if pdftotext is None or pdftoppm is None else "")}}


def extract(data: bytes, *, want_images: bool, text_limit: int, text_only: str | None = None) -> dict:
    """A PDF's bytes -> the chat page's attachment: text when it carries a text layer worth sending, the first
    pages as pictures when it is scanned and the model reads pictures (want_images), an error saying why when
    neither applies (text_only: the name of a model with no vision tower, GLM-5.3, for its words).  Temporary files
    live in one tempdir, gone at the exit."""
    if not data.lstrip()[:5] == b"%PDF-":
        return {"error": {"message": "this is not a PDF"}}
    pdftotext, pdftoppm = shutil.which("pdftotext"), shutil.which("pdftoppm")
    with tempfile.TemporaryDirectory(prefix="maya-pdf-") as d:
        pdf = Path(d) / "in.pdf"
        try:
            pdf.write_bytes(data)
        except OSError:
            return {"error": {"message": "the PDF could not be written to a temporary file"}}
        try:
            return _extract_into(pdf, data, want_images=want_images, text_limit=text_limit,
                                 pdftoppm=pdftoppm, pdftotext=pdftotext,
                                 **({"text_only": text_only} if text_only else {}))
        except TimeoutError as e:
            return {"error": {"message": f"{e}: the PDF was dropped, try a smaller one"}}


# Built-in PDF reader for machines without Poppler.
MAX_STREAM = 64 << 20          # the most one stream may decompress to (a zip bomb inside a PDF stops here)
DEADLINE_S = 20.0              # one PDF is never worth holding the request worker longer than this
MAX_FORM_DEPTH = 8             # form XObjects that draw forms that draw forms...
MAX_PAGE_OPS = 200_000       # operators one page may draw (a form fan-out is 8^8: the budget stops it)
MAX_PAGE_TEXT = 8 << 20        # characters of text one page may produce
MAX_CONTENT = 16 << 20         # bytes of content streams one page's /Contents may add up to
MAX_CMAP = 1 << 18             # codes a ToUnicode CMap may map
MAX_CMAP_RANGE = 1 << 20       # codes all its bfranges may expand to


class PdfError(ValueError):
    """The PDF cannot be read here: encrypted, malformed past repair, or too slow."""


class Ref(tuple):
    """An indirect reference `n g R`."""
    __slots__ = ()


class Name(str):
    """A PDF name (/Type) - a str subclass, so dict keys and comparisons read naturally."""
    __slots__ = ()


class Op(str):
    """A content-stream operator (Tj, BT, ...)."""
    __slots__ = ()


class Stream:
    __slots__ = ("dict", "raw")

    def __init__(self, d: dict, raw: bytes):
        self.dict, self.raw = d, raw


# ------------------------------------------------------------------ lexer / parser
WS = b" \t\r\n\f\x00"
DELIM = b"()<>[]{}/%"
_SKIP = re.compile(rb"(?:[ \t\r\n\f\x00]+|%[^\r\n]*)*")
_REGULAR = re.compile(rb"[^ \t\r\n\f\x00()<>\[\]{}/%]+")
def _is_num(w: bytes) -> bool:
    """A PDF number, read in one pass: the old regex backtracked for ~100 s on one long run of digits."""
    i, n = 0, len(w)
    if i < n and w[i] in b"+-":
        i += 1
    digits = 0
    while i < n and 0x30 <= w[i] <= 0x39:
        i += 1
        digits += 1
    if i < n and w[i] == 0x2E:
        i += 1
        while i < n and 0x30 <= w[i] <= 0x39:
            i += 1
            digits += 1
    return digits > 0 and i == n


_ESC = {ord("n"): b"\n", ord("r"): b"\r", ord("t"): b"\t", ord("b"): b"\b", ord("f"): b"\f",
        ord("("): b"(", ord(")"): b")", ord("\\"): b"\\"}


class Lexer:
    def __init__(self, data: bytes, pos: int = 0):
        self.data, self.pos = data, pos

    def skip(self) -> None:
        self.pos = _SKIP.match(self.data, self.pos).end()

    def _literal(self) -> bytes:
        data, i, depth, out = self.data, self.pos + 1, 1, bytearray()
        n = len(data)
        while i < n:
            c = data[i]
            if c == 0x5C:                                   # backslash
                i += 1
                if i >= n:
                    break
                c = data[i]
                if c in _ESC:
                    out += _ESC[c]
                    i += 1
                elif 0x30 <= c <= 0x37:
                    j = i
                    while j < n and j < i + 3 and 0x30 <= data[j] <= 0x37:
                        j += 1
                    out.append(int(data[i:j], 8) & 0xFF)
                    i = j
                elif c in (0x0D, 0x0A):                     # a line continuation
                    i += 2 if c == 0x0D and i + 1 < n and data[i + 1] == 0x0A else 1
                else:
                    out.append(c)
                    i += 1
                continue
            if c == 0x28:
                depth += 1
            elif c == 0x29:
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            out.append(c)
            i += 1
        self.pos = i
        return bytes(out)

    def _hex(self) -> bytes:
        end = self.data.find(b">", self.pos)
        if end < 0:
            end = len(self.data)
        h = re.sub(rb"[^0-9A-Fa-f]", b"", self.data[self.pos + 1:end])
        self.pos = end + 1
        if len(h) % 2:
            h += b"0"
        return bytes.fromhex(h.decode())

    def token(self):
        """The next token: a value (int, float, bytes, Name, bool, None), a delimiter marker ("[", "]", "<<", ">>")
        as an Op, or an Op keyword.  Raises EOFError at the end."""
        self.skip()
        data, i = self.data, self.pos
        if i >= len(data):
            raise EOFError
        c = data[i:i + 1]
        if c == b"(":
            return self._literal()
        if c == b"<":
            if data[i + 1:i + 2] == b"<":
                self.pos = i + 2
                return Op("<<")
            return self._hex()
        if c == b">":
            self.pos = i + (2 if data[i + 1:i + 2] == b">" else 1)
            return Op(">>")
        if c in (b"[", b"]", b"{", b"}"):
            self.pos = i + 1
            return Op(c.decode())
        if c == b"/":
            m = _REGULAR.match(data, i + 1)
            raw = m.group(0) if m else b""
            self.pos = i + 1 + len(raw)
            if b"#" in raw:
                raw = re.sub(rb"#([0-9A-Fa-f]{2})", lambda g: bytes([int(g.group(1), 16)]), raw)
            return Name(raw.decode("latin-1"))
        m = _REGULAR.match(data, i)
        if not m:                                           # a stray delimiter: step over it
            self.pos = i + 1
            return Op(c.decode("latin-1"))
        word = m.group(0)
        self.pos = m.end()
        if _is_num(word):
            try:
                return int(word) if b"." not in word else float(word)
            except ValueError:
                return 0
        if word == b"true":
            return True
        if word == b"false":
            return False
        if word == b"null":
            return None
        return Op(word.decode("latin-1"))

    def value(self, tok=None):
        """One object: arrays and dictionaries whole, `n g R` folded into a Ref."""
        if tok is None:
            tok = self.token()
        if isinstance(tok, Op):
            if tok == "[":
                out = []
                while True:
                    t = self.token()
                    if isinstance(t, Op) and t == "]":
                        return self._refs(out)
                    out.append(self.value(t))
            if tok == "<<":
                items = []
                while True:
                    t = self.token()
                    if isinstance(t, Op) and t == ">>":
                        break
                    items.append(self.value(t))
                items = self._refs(items)
                return {items[k]: items[k + 1] if k + 1 < len(items) else None
                        for k in range(0, len(items), 2) if isinstance(items[k], Name)}
        return tok

    @staticmethod
    def _refs(items: list) -> list:
        out, k = [], 0
        while k < len(items):
            if (k + 2 < len(items) and type(items[k]) is int and type(items[k + 1]) is int
                    and isinstance(items[k + 2], Op) and items[k + 2] == "R"):
                out.append(Ref((items[k], items[k + 1])))
                k += 3
            else:
                out.append(items[k])
                k += 1
        return out


# ------------------------------------------------------------------ filters
def _png_unpredict(data: bytes, columns: int, colors: int, bpc: int) -> bytes:
    bpp = max(1, colors * bpc // 8)
    row = (columns * colors * bpc + 7) // 8
    if columns < 1 or columns > (1 << 24) or colors < 1 or bpc < 1 or row > MAX_STREAM:
        # (the row is the stream's own claim, taken at face value before: a <1KB PDF naming
        #  Columns 3000000000 allocated a 3 GB bytearray per row - twice - and the request's
        #  OOM killed the serve.  A page wider than 16M columns is no page.  Colors or
        #  BitsPerComponent below 1 made row negative and bytearray(row) raised a bare
        #  ValueError out of the PdfError contract)
        raise PdfError("a PNG predictor row out of bounds")
    out, prev, i = bytearray(), bytearray(row), 0
    while i + 1 < len(data):
        ft, cur = data[i], bytearray(data[i + 1:i + 1 + row].ljust(row, b"\0"))
        i += 1 + row
        if ft == 1:
            for x in range(bpp, row):
                cur[x] = (cur[x] + cur[x - bpp]) & 0xFF
        elif ft == 2:
            for x in range(row):
                cur[x] = (cur[x] + prev[x]) & 0xFF
        elif ft == 3:
            for x in range(row):
                cur[x] = (cur[x] + ((cur[x - bpp] if x >= bpp else 0) + prev[x]) // 2) & 0xFF
        elif ft == 4:
            for x in range(row):
                a, b, c = (cur[x - bpp] if x >= bpp else 0), prev[x], (prev[x - bpp] if x >= bpp else 0)
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                cur[x] = (cur[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 0xFF
        out += cur
        prev = cur
    return bytes(out)


def _lzw(data: bytes, early: int = 1) -> bytes:
    out, table, bits, pos, buf, nbits, prev = bytearray(), [bytes([i]) for i in range(256)] + [b"", b""], 9, 0, 0, 0, None
    n = len(data)
    while True:
        while nbits < bits and pos < n:
            buf = ((buf << 8) | data[pos]) & ((1 << (nbits + 8)) - 1)   # (nbits+8 bits kept: no growing bignum)
            nbits, pos = nbits + 8, pos + 1
        if nbits < bits:
            break
        code = (buf >> (nbits - bits)) & ((1 << bits) - 1)
        nbits -= bits
        buf &= (1 << nbits) - 1
        if code == 256:
            table, bits, prev = table[:258], 9, None
            continue
        if code == 257:
            break
        if prev is None:
            entry = table[code] if code < len(table) else b""
        else:
            entry = table[code] if code < len(table) else prev + prev[:1]
            if len(table) < 4096:                      # (codes are 12 bits: entries past 4095 are never read)
                table.append(prev + entry[:1])
        out += entry
        if len(out) > MAX_STREAM:
            raise PdfError("a stream decompresses to more than 64 MB")
        prev = entry
        if len(table) + early >= (1 << bits) and bits < 12:
            bits += 1
    return bytes(out)


def _inflate(data: bytes) -> bytes:
    d = zlib.decompressobj()
    try:
        out = d.decompress(data, MAX_STREAM + 1)
    except zlib.error:
        # a damaged or raw-deflate stream: take what decompresses
        try:
            d = zlib.decompressobj(-15)
            out = d.decompress(data[2:], MAX_STREAM + 1)
        except zlib.error:
            return b""
    if len(out) > MAX_STREAM:
        raise PdfError("a stream decompresses to more than 64 MB")
    return out


def _a85(data: bytes) -> bytes:
    import base64
    data = re.sub(rb"\s", b"", data)
    if data.startswith(b"<~"):
        data = data[2:]
    end = data.find(b"~>")
    if end >= 0:
        data = data[:end]
    try:
        return base64.a85decode(data)
    except ValueError as e:   # (a malformed A85 stream raised a bare ValueError out of the module's
        raise PdfError(f"a malformed A85 stream ({e})")   #  PdfError contract)


def _as_list(v) -> list:
    return v if isinstance(v, list) else [] if v is None else [v]


# ------------------------------------------------------------------ the document
_OBJ = re.compile(rb"(?<![0-9])(\d{1,10})\s+(\d{1,5})\s+obj\b")


class Document:
    def __init__(self, data: bytes, deadline: float | None = None):
        if b"%PDF" not in data[:1024]:
            raise PdfError("this is not a PDF")
        self.data = data
        self.deadline = deadline or time.monotonic() + DEADLINE_S
        self.objects: dict[int, object] = {}
        self._decoded: dict[int, bytes] = {}
        self._scan()

    def check_time(self) -> None:
        if time.monotonic() > self.deadline:
            raise PdfError(f"reading this PDF took over {DEADLINE_S:.0f} s")

    def _scan(self) -> None:
        data, trailers = self.data, []
        pos, seen = 0, 0
        while True:                                     # (cursor: an object body is read once, never rescanned)
            m = _OBJ.search(data, pos)
            if m is None:
                break
            seen += 1
            if seen % 64 == 0:
                self.check_time()
            num = int(m.group(1))
            lx = Lexer(data, m.end())
            try:
                v = lx.value()
            except (EOFError, RecursionError, IndexError, ValueError):
                pos = m.end()
                continue
            end = max(m.end(), lx.pos)
            if isinstance(v, dict):
                lx.skip()
                if data.startswith(b"stream", lx.pos):
                    start = lx.pos + 6
                    if data[start:start + 2] == b"\r\n":
                        start += 2
                    elif data[start:start + 1] in (b"\n", b"\r"):
                        start += 1
                    length, stop = v.get("Length"), -1
                    if type(length) is int and 0 <= length <= len(data) - start:
                        if data[start + length:start + length + 30].lstrip(WS).startswith(b"endstream"):
                            stop = start + length
                    if stop < 0:
                        stop = data.find(b"endstream", start)
                        if stop < 0:
                            pos = end
                            continue
                        while stop > start and data[stop - 1] in b"\r\n":
                            stop -= 1
                    end = max(stop, min(len(data), stop + 9))  # (an "n g obj" inside stream bytes is not an object)
                    v = Stream(v, data[start:stop])
                    if v.dict.get("Type") == "XRef":
                        trailers.append(v.dict)
            self.objects[num] = v
            pos = end
        tpat, pos, nt = re.compile(rb"trailer\s*<<"), 0, 0
        while True:
            m = tpat.search(data, pos)
            if m is None:
                break
            nt += 1
            if nt % 32 == 0:
                self.check_time()
            lx = Lexer(data, m.end() - 2)
            try:
                t = lx.value()
            except RecursionError:                       # (trailer<< * 20000: stop instead of unwinding slowly)
                break
            except (EOFError, IndexError, ValueError):
                pos = max(m.end(), lx.pos)
                continue
            pos = max(m.end(), lx.pos)
            if isinstance(t, dict):
                trailers.append(t)
        if any("Encrypt" in t for t in trailers):
            raise PdfError("the PDF is encrypted (password-protected): save an unprotected copy and attach that")
        self.trailers = trailers
        # objects inside object streams (PDF 1.5+): a direct definition of the same number wins
        for num, obj in list(self.objects.items()):
            if isinstance(obj, Stream) and obj.dict.get("Type") == "ObjStm":
                self.check_time()
                try:
                    body = self.decode(obj)
                    n, first = int(obj.dict.get("N", 0)), int(obj.dict.get("First", 0))
                    lx, heads = Lexer(body), []
                    for _ in range(n):
                        heads.append((lx.token(), lx.token()))
                    for onum, off in heads:
                        if type(onum) is int and type(off) is int and onum not in self.objects:
                            self.objects[onum] = Lexer(body, first + off).value()
                except (EOFError, RecursionError, IndexError, ValueError, TypeError):
                    continue

    def get(self, v, depth: int = 0):
        while isinstance(v, Ref) and depth < 32:
            v, depth = self.objects.get(v[0]), depth + 1
        return v

    def _int_param(self, v, default: int) -> int:
        """A DecodeParms number; a non-number is a plain PdfError (it escaped as TypeError/ValueError)."""
        v = self.get(v)
        if v is None:
            return default
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise PdfError("a stream parameter that is not a number")
        return int(v) or default

    def decode(self, s: Stream, keep_image: bool = False) -> bytes:
        """A stream's bytes through its filters.  keep_image: stop before DCT/JPX/CCITT/JBIG2 (the picture codecs)."""
        data = s.raw
        filters = [self.get(f) for f in _as_list(self.get(s.dict.get("Filter")))]
        parms = [self.get(p) for p in _as_list(self.get(s.dict.get("DecodeParms") or s.dict.get("DP")))]
        for k, f in enumerate(filters):
            self.check_time()
            p = parms[k] if k < len(parms) and isinstance(parms[k], dict) else {}
            if f in ("FlateDecode", "Fl"):
                data = _inflate(data)
            elif f in ("LZWDecode", "LZW"):
                data = _lzw(data, self._int_param(p.get("EarlyChange", 1), 0))
            elif f in ("ASCII85Decode", "A85"):
                data = _a85(data)
            elif f in ("ASCIIHexDecode", "AHx"):
                end = data.find(b">")
                h = re.sub(rb"[^0-9A-Fa-f]", b"", data[:end] if end >= 0 else data)
                if len(h) % 2:
                    h += b"0"
                data = bytes.fromhex(h.decode("ascii"))
            elif f in ("RunLengthDecode", "RL"):
                out, i = bytearray(), 0
                while i < len(data) and data[i] != 128:
                    n = data[i]
                    if n < 128:
                        out += data[i + 1:i + 2 + n]
                        i += n + 2
                    else:
                        out += data[i + 1:i + 2] * (257 - n)
                        i += 2
                    if len(out) > MAX_STREAM:   # (a cap as _inflate/_lzw's: without it a run-length
                        raise PdfError("a stream that inflates past the cap")  #  stream of 2-byte runs
                        #  grew 64 MB into gigabytes - one request's OOM killed the serve)
                data = bytes(out)
            elif keep_image and f in ("DCTDecode", "DCT", "JPXDecode", "CCITTFaxDecode", "CCF", "JBIG2Decode"):
                return data
            else:
                raise PdfError(f"a stream filter Maya does not read: {f}")
            pred = self._int_param(p.get("Predictor", 1), 1) if f in ("FlateDecode", "Fl", "LZWDecode", "LZW") else 1
            if pred >= 10:
                data = _png_unpredict(data, self._int_param(p.get("Columns", 1), 1),
                                      self._int_param(p.get("Colors", 1), 1),
                                      self._int_param(p.get("BitsPerComponent", 8), 8))
        return data

    def pages(self) -> list[tuple[dict, dict]]:
        """(page dict, inherited resources) in page order: the page tree from the catalog, else every /Page."""
        root = None
        for t in reversed(self.trailers):
            root = self.get(t.get("Root"))
            if isinstance(root, dict):
                break
        if not isinstance(root, dict):
            root = next((o for o in self.objects.values() if isinstance(o, dict) and o.get("Type") == "Catalog"), None)
        out, seen = [], set()

        def walk(node, res, depth):
            if depth > 64 or len(out) > 100000:
                return
            node = self.get(node)
            if not isinstance(node, dict) or id(node) in seen:
                return
            seen.add(id(node))
            res = self.get(node.get("Resources")) or res
            if node.get("Type") == "Pages" or "Kids" in node:
                for kid in _as_list(self.get(node.get("Kids"))):
                    walk(kid, res, depth + 1)
            else:
                out.append((node, res if isinstance(res, dict) else {}))

        if isinstance(root, dict):
            walk(root.get("Pages"), {}, 0)
        if not out:
            out = [(o, self.get(o.get("Resources")) or {}) for _, o in sorted(self.objects.items())
                   if isinstance(o, dict) and o.get("Type") == "Page"]
        return out

    def contents(self, page: dict) -> bytes:
        parts, total, cache = [], 0, {}
        for c in _as_list(self.get(page.get("Contents"))):
            c = self.get(c)
            if isinstance(c, Stream):
                self.check_time()
                key = id(c)
                if key not in cache:
                    try:
                        cache[key] = self.decode(c)
                    except PdfError:
                        cache[key] = None
                part = cache[key]
                if part is None or total + len(part) > MAX_CONTENT:
                    continue
                parts.append(part)
                total += len(part)
        return b"\n".join(parts)


# ------------------------------------------------------------------ fonts
# the glyph names a /Differences array uses most, beyond the single letters and digits (the Adobe Glyph List's
# common part); uniXXXX and uXXXX[XX] names are read by their number
_GLYPHS = {
    "space": " ", "exclam": "!", "quotedbl": '"', "numbersign": "#", "dollar": "$", "percent": "%",
    "ampersand": "&", "quotesingle": "'", "quoteright": "\u2019", "quoteleft": "\u2018", "parenleft": "(",
    "parenright": ")", "asterisk": "*", "plus": "+", "comma": ",", "hyphen": "-", "minus": "\u2212", "period": ".",
    "slash": "/", "colon": ":", "semicolon": ";", "less": "<", "equal": "=", "greater": ">", "question": "?",
    "at": "@", "bracketleft": "[", "backslash": "\\", "bracketright": "]", "asciicircum": "^", "underscore": "_",
    "grave": "`", "braceleft": "{", "bar": "|", "braceright": "}", "asciitilde": "~", "bullet": "\u2022",
    "endash": "\u2013", "emdash": "\u2014", "quotedblleft": "\u201c", "quotedblright": "\u201d",
    "quotesinglbase": "\u201a", "quotedblbase": "\u201e", "ellipsis": "\u2026", "fi": "fi", "fl": "fl", "ff": "ff",
    "ffi": "ffi", "ffl": "ffl", "dagger": "\u2020", "daggerdbl": "\u2021", "section": "\u00a7",
    "paragraph": "\u00b6", "copyright": "\u00a9", "registered": "\u00ae", "trademark": "\u2122", "degree": "\u00b0",
    "multiply": "\u00d7", "divide": "\u00f7", "plusminus": "\u00b1", "nbspace": " ", "periodcentered": "\u00b7",
    "germandbls": "\u00df", "Euro": "\u20ac", "sterling": "\u00a3", "yen": "\u00a5", "cent": "\u00a2",
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "dotlessi": "\u0131", "circumflex": "\u02c6", "tilde": "\u02dc",
}
_ACCENTS = {"acute": "\u0301", "grave": "\u0300", "circumflex": "\u0302", "dieresis": "\u0308", "tilde": "\u0303",
            "ring": "\u030a", "cedilla": "\u0327", "caron": "\u030c"}


def _chr(code: int) -> str:
    try:
        return chr(code)
    except (ValueError, OverflowError):
        return "\ufffd"


def glyph_text(name: str) -> str:
    import unicodedata
    if name in _GLYPHS:
        return _GLYPHS[name]
    if len(name) == 1:
        return name
    m = re.fullmatch(r"uni([0-9A-Fa-f]{4})+", name)
    if m:
        return "".join(_chr(int(name[k:k + 4], 16)) for k in range(3, len(name), 4))
    m = re.fullmatch(r"u([0-9A-Fa-f]{4,6})", name)
    if m:
        return _chr(int(m.group(1), 16))
    base = name.split(".")[0].split("_")[0]
    if base != name:
        return glyph_text(base) if base else ""
    for acc, mark in _ACCENTS.items():                      # eacute, Odieresis, ccedilla...
        if name.endswith(acc) and len(name) == len(acc) + 1:
            return unicodedata.normalize("NFC", name[0] + mark)
    if name in ("ae", "AE", "oe", "OE", "oslash", "Oslash", "eth", "thorn"):
        return {"ae": "æ", "AE": "Æ", "oe": "œ", "OE": "Œ", "oslash": "ø",
                "Oslash": "Ø", "eth": "ð", "thorn": "þ"}[name]
    return ""


_BASE = {"WinAnsiEncoding": "cp1252", "MacRomanEncoding": "mac_roman", "StandardEncoding": "latin-1",
         "PDFDocEncoding": "latin-1"}


def _cmap(data: bytes, check=None) -> tuple[dict[bytes, str], set[int]]:
    """A ToUnicode CMap: code bytes -> text, and the code lengths its codespace ranges use."""
    out: dict[bytes, str] = {}
    widths: set[int] = set()
    seen = 0

    def text(b: bytes) -> str:
        try:
            return b.decode("utf-16-be", "replace")
        except Exception:
            return ""

    def tick() -> None:
        nonlocal seen
        seen += 1
        if seen % 1024 == 0 and check is not None:
            check()

    def blocks(begin: bytes, end: bytes):        # (cursor scan: the old non-greedy regex was quadratic when unterminated)
        at = 0
        while True:
            s = data.find(begin, at)
            if s < 0:
                return
            e = data.find(end, s + len(begin))
            if e < 0:
                return
            yield data[s + len(begin):e]
            at = e + len(end)

    for block in blocks(b"begincodespacerange", b"endcodespacerange"):
        tick()
        for lo in re.findall(rb"<([0-9A-Fa-f]+)>\s*<[0-9A-Fa-f]+>", block):
            if len(lo) >= 2 and len(lo) % 2 == 0:
                widths.add(len(lo) // 2)
    for block in blocks(b"beginbfchar", b"endbfchar"):
        tick()
        for src, dst in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]*)>", block):
            if not src or len(src) % 2 or len(out) >= MAX_CMAP:
                raise PdfError("a malformed or oversized ToUnicode CMap")
            try:
                key = bytes.fromhex(src.decode())
                val = bytes.fromhex(dst.decode() if len(dst) % 2 == 0 else dst.decode() + "0")
            except ValueError:
                raise PdfError("a malformed ToUnicode CMap") from None
            out[key] = text(val)
            tick()
    total = 0
    for block in blocks(b"beginbfrange", b"endbfrange"):
        tick()
        lx = Lexer(block)
        while True:
            try:
                lo, hi, dst = lx.token(), lx.token(), lx.value()
            except (EOFError, RecursionError, IndexError, ValueError):
                break
            if not isinstance(lo, bytes) or not isinstance(hi, bytes) or len(lo) != len(hi) or not lo:
                continue
            a, b = int.from_bytes(lo, "big"), int.from_bytes(hi, "big")
            if b - a > 65535 or b < a:
                continue
            total += b - a + 1
            if total > MAX_CMAP_RANGE or len(out) + (b - a + 1) > MAX_CMAP:
                raise PdfError("a ToUnicode CMap maps too many codes")
            for k in range(a, b + 1):
                code = k.to_bytes(len(lo), "big")
                if isinstance(dst, list):
                    if k - a < len(dst) and isinstance(dst[k - a], bytes):
                        out[code] = text(dst[k - a])
                elif isinstance(dst, bytes) and dst:
                    v = int.from_bytes(dst, "big") + (k - a)
                    try:
                        out[code] = text(v.to_bytes(len(dst), "big"))
                    except OverflowError:
                        raise PdfError("a bfrange whose values do not fit its width") from None
                tick()
    if not widths:
        widths = {len(k) for k in out if len(k)} or {1}
    return out, widths


class Font:
    def __init__(self, doc: Document, font):
        font = doc.get(font) if font is not None else {}
        font = font if isinstance(font, dict) else {}
        self.composite = font.get("Subtype") == "Type0"
        self.cmap: dict[bytes, str] = {}
        self.widths = {2} if self.composite else {1}
        tu = doc.get(font.get("ToUnicode"))
        if isinstance(tu, Stream):
            try:
                self.cmap, self.widths = _cmap(doc.decode(tu), doc.check_time)
            except PdfError:
                pass
        self.codec, self.diff = "cp1252", {}
        enc = doc.get(font.get("Encoding"))
        # a composite font on one of the predefined Unicode CMaps (UniGB-UCS2-H, UniJIS-UTF16-H...): its codes are
        # the text itself, UTF-16 big-endian
        self.utf16 = self.composite and isinstance(enc, Name) and re.search(r"-(UCS2|UTF16)-[HV]$", enc) is not None
        if isinstance(enc, Name):
            self.codec = _BASE.get(enc, "cp1252")
        elif isinstance(enc, dict):
            base = doc.get(enc.get("BaseEncoding"))
            self.codec = _BASE.get(base, "cp1252") if isinstance(base, str) else "cp1252"
            code = 0
            for d in _as_list(doc.get(enc.get("Differences"))):
                if type(d) is int:
                    code = d
                elif isinstance(d, Name):
                    self.diff[code] = glyph_text(d)
                    code += 1

    def text(self, raw: bytes) -> str:
        if self.cmap:
            out, i = [], 0
            lens = sorted((n for n in self.widths if n > 0), reverse=True) or [1]
            while i < len(raw):
                for n in lens:
                    hit = self.cmap.get(raw[i:i + n])
                    if hit is not None:
                        out.append(hit)
                        i += n
                        break
                else:
                    if not self.composite:      # a simple font's map need not cover every code
                        c = raw[i]
                        out.append(self.diff[c] if c in self.diff else bytes([c]).decode(self.codec, "replace"))
                        i += 1
                    else:
                        i += lens[-1]           # (always forward: a zero-width map used to hang here)
            return "".join(out)
        if self.utf16:
            return raw[:len(raw) // 2 * 2].decode("utf-16-be", "replace")
        if self.composite:
            return ""          # glyph ids with no map to text: nothing honest to say
        return "".join(self.diff[c] if c in self.diff else bytes([c]).decode(self.codec, "replace") for c in raw)


# ------------------------------------------------------------------ content streams
def _ops(data: bytes):
    """(operator, operands) pairs of a content stream; inline images (BI ... ID ... EI) skipped whole."""
    lx, operands = Lexer(data), []
    while True:
        try:
            tok = lx.token()
        except EOFError:
            return
        except (RecursionError, IndexError, ValueError):
            return
        if isinstance(tok, Op) and tok not in ("[", "<<"):
            if tok == "BI":
                m = re.compile(rb"\sID[\s]").search(data, lx.pos)
                if not m:
                    return
                end = re.compile(rb"\sEI(?=[\s]|$)").search(data, m.end())
                lx.pos = end.end() if end else len(data)
                operands = []
                continue
            if tok in ("]", ">>", "{", "}"):
                continue
            yield tok, operands
            operands = []
        else:
            try:
                operands.append(lx.value(tok))
            except (EOFError, RecursionError, IndexError, ValueError):
                return


class _Page:
    def __init__(self, doc: Document):
        self.doc, self.out, self.fonts = doc, [], {}
        self.images: list[Stream] = []
        self.chars, self.budget = 0, MAX_PAGE_OPS

    def font(self, res: dict, name) -> Font:
        if not isinstance(name, str):
            return Font(self.doc, None)
        res = res if isinstance(res, dict) else {}
        fonts = self.doc.get(res.get("Font")) or {}
        ref = fonts.get(name) if isinstance(fonts, dict) else None
        key = ref if isinstance(ref, Ref) else (id(fonts), name)
        if key not in self.fonts:
            self.fonts[key] = Font(self.doc, ref)
        return self.fonts[key]

    def emit(self, s: str) -> None:
        if s and self.chars < MAX_PAGE_TEXT:
            s = s[:MAX_PAGE_TEXT - self.chars]
            self.chars += len(s)
            self.out.append(s)

    def newline(self) -> None:
        if self.out and not self.out[-1].endswith("\n"):
            self.out.append("\n")

    def space(self) -> None:
        if self.out and not self.out[-1].endswith((" ", "\n")):
            self.out.append(" ")

    def run(self, data: bytes, res: dict, depth: int = 0, text: bool = True) -> None:
        res = res if isinstance(res, dict) else {}
        font, y = Font(self.doc, None), None
        xobjs = self.doc.get(res.get("XObject")) or {}
        for op, a in _ops(data):
            self.budget -= 1
            if self.budget <= 0:
                raise PdfError("a page draws too many operations")
            if self.budget % 1024 == 0:
                self.doc.check_time()
            if not text and op != "Do":
                continue
            if op == "Tf" and a:
                font = self.font(res, a[0])
            elif op in ("Tj", "'", '"') and a:
                if op != "Tj":
                    self.newline()
                if isinstance(a[-1], bytes):
                    self.emit(font.text(a[-1]))
            elif op == "TJ" and a and isinstance(a[0], list):
                for item in a[0]:
                    if isinstance(item, bytes):
                        self.emit(font.text(item))
                    elif isinstance(item, (int, float)) and item < -180:
                        self.space()
            elif op in ("Td", "TD") and len(a) >= 2:
                if isinstance(a[1], (int, float)) and abs(a[1]) > 0.01:
                    self.newline()
                elif isinstance(a[0], (int, float)) and a[0] > 0:
                    self.space()
            elif op == "Tm" and len(a) >= 6:
                if y is not None and isinstance(a[5], (int, float)) and abs(a[5] - y) > 0.5:
                    self.newline()
                else:
                    self.space()
                y = a[5] if isinstance(a[5], (int, float)) else y
            elif op == "T*":
                self.newline()
            elif op == "ET":
                self.space()
            elif op == "Do" and a and isinstance(xobjs, dict) and isinstance(a[0], str):
                x = self.doc.get(xobjs.get(a[0]))
                if not isinstance(x, Stream):
                    continue
                sub = x.dict.get("Subtype")
                if sub == "Image":
                    self.images.append(x)
                elif sub == "Form" and depth < MAX_FORM_DEPTH:
                    try:
                        body = self.doc.decode(x)
                    except PdfError:
                        continue
                    self.run(body, self.doc.get(x.dict.get("Resources")) or res, depth + 1, text)


def text_pages(data: bytes) -> list[str]:
    """Every page's text, in page order (an empty string for a page with none)."""
    doc = Document(data)
    out = []
    for page, res in doc.pages():
        doc.check_time()
        p = _Page(doc)
        p.run(doc.contents(page), res)
        body = "".join(p.out).replace("\x00", "").replace("\xa0", " ")
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in body.splitlines()]
        out.append("\n".join(ln for ln in lines if ln))
    return out


# ------------------------------------------------------------------ pictures
def _png(width: int, height: int, depth: int, ctype: int, idat: bytes, plte: bytes | None = None) -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, ctype, 0, 0, 0)) +
            (chunk(b"PLTE", plte) if plte else b"") + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def picture(doc: Document, img: Stream) -> tuple[str, bytes] | None:
    """One image XObject as (mime, bytes) a browser and the vision encoders read, or None when its codec is not one
    of those (CCITT, JBIG2, JPEG 2000, 16-bit, CMYK Flate...)."""
    d = img.dict
    filters = [doc.get(f) for f in _as_list(doc.get(d.get("Filter")))]
    if filters and filters[-1] in ("DCTDecode", "DCT"):
        try:
            return "image/jpeg", doc.decode(img, keep_image=True)
        except PdfError:
            return None
    if any(f in ("JPXDecode", "CCITTFaxDecode", "CCF", "JBIG2Decode") for f in filters) or d.get("ImageMask"):
        return None
    w, h = doc.get(d.get("Width")), doc.get(d.get("Height"))
    bpc = doc.get(d.get("BitsPerComponent")) or 8
    if type(w) is not int or type(h) is not int or w <= 0 or h <= 0 or w * h > 40_000_000 or bpc not in (1, 8):
        return None
    cs = doc.get(d.get("ColorSpace"))
    plte = None
    if isinstance(cs, list) and cs and cs[0] == "ICCBased":
        icc = doc.get(cs[1]) if len(cs) > 1 else None
        n = doc.get(icc.dict.get("N")) if isinstance(icc, Stream) else 3
        n = n if type(n) is int else 3
        cs = Name({1: "DeviceGray", 3: "DeviceRGB"}.get(n, ""))
    if isinstance(cs, list) and cs and cs[0] in ("Indexed", "I") and len(cs) >= 4 and bpc == 8:
        base, lookup = doc.get(cs[1]), doc.get(cs[3])
        if isinstance(base, list) and base and base[0] == "ICCBased":
            base = "DeviceRGB"
        if isinstance(lookup, Stream):
            try:
                lookup = doc.decode(lookup)
            except PdfError:
                return None
        if base not in ("DeviceRGB", "RGB") or not isinstance(lookup, bytes):
            return None
        plte, ctype, colors = lookup[:768], 3, 1
    elif cs in ("DeviceGray", "G", "CalGray") or (cs is None and bpc == 1):
        ctype, colors = 0, 1
    elif cs in ("DeviceRGB", "RGB", "CalRGB"):
        ctype, colors = 2, 3
    else:
        return None
    try:
        raw = doc.decode(img)
    except PdfError:
        return None
    row = (w * colors * bpc + 7) // 8
    if len(raw) < row * h:
        return None
    if bpc == 1 and ctype == 0:
        dec = doc.get(d.get("Decode"))
        if isinstance(dec, list) and dec[:1] == [1]:
            raw = bytes(b ^ 0xFF for b in raw[:row * h])
    rows = b"".join(b"\0" + raw[k * row:(k + 1) * row] for k in range(h))
    return "image/png", _png(w, h, bpc, ctype, zlib.compress(rows, 6), plte)


def page_pictures(data: bytes, max_pages: int) -> list[tuple[str, bytes]]:
    """The largest readable picture on each of the first max_pages pages that carry one (a scanned page is one
    full-page picture), in page order."""
    doc = Document(data)
    out = []
    for page, res in doc.pages()[:max_pages]:
        doc.check_time()
        p = _Page(doc)
        p.run(doc.contents(page), res, text=False)
        def area(i: Stream) -> int:
            w, h = doc.get(i.dict.get("Width")), doc.get(i.dict.get("Height"))
            return w * h if type(w) is int and type(h) is int else 0
        best = None
        for img in sorted(p.images, key=area, reverse=True):
            best = picture(doc, img)
            if best:
                break
        if best:
            out.append(best)
    return out
