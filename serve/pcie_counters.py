"""The AMD driver's PCIe counters.  Its pcie_bw file gives the packets a card received and sent in the last second and
the largest payload a packet carries - an estimate of the card's traffic, by the kernel's own account.  A read waits
about a second for the counter's window, so a thread of the card's own makes it when a sample asks."""
from __future__ import annotations

import threading


def parse(text):
    """"6470 74533 256" -> (packets received, packets sent, bytes a packet carries at most); None for anything else."""
    parts = str(text).split()
    if len(parts) != 3:
        return None
    try:
        received, sent, payload = (int(p) for p in parts)
    except ValueError:
        return None
    if received < 0 or sent < 0 or payload <= 0:
        return None
    return received, sent, payload


def mb_per_s(packets, payload):
    return packets * payload / 2**20


def read_text(path):
    """The counter file's contents; OSError when it cannot be read."""
    with open(path, encoding="utf-8") as f:
        return f.read()


class AmdPcieBw:
    """The PCIe counters of one AMD card, read by a thread of its own: the read waits about a second and the sampler
    must not.  request() asks for a reading, latest() gives the last pair (received, sent; MB/s) - None before the
    first and from a file that cannot be read, whose thread ends.  `read` is the function that reads the file."""

    def __init__(self, path, read=read_text):
        self.path = path
        self.read = read
        self.rx = self.tx = None
        self._want = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    def request(self):
        self._want.set()
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="maya-pcie-bw", daemon=True)
            self._thread.start()

    def latest(self):
        return self.rx, self.tx

    def close(self):
        self._stop.set()
        self._want.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def poll(self):
        """One reading of the file into latest(): the pair, or None when the file cannot be read or understood."""
        try:
            got = parse(self.read(self.path))
        except OSError:
            got = None
        if got is None:
            self.rx = self.tx = None
        else:
            self.rx, self.tx = mb_per_s(got[0], got[2]), mb_per_s(got[1], got[2])
        return None if got is None else (self.rx, self.tx)

    def _run(self):
        while not self._stop.is_set():
            self._want.wait()
            self._want.clear()
            if self._stop.is_set():
                return
            if self.poll() is None:
                return
