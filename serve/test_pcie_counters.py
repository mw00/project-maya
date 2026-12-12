"""The AMD driver's PCIe counters (serve/pcie_counters.py): the file's three numbers, the reading of the file, and the
thread that reads it only when a sample asks - over a read the test lets begin and end."""
from pathlib import Path
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import pcie_counters as P  # noqa: E402

FIRST = (1.57958984375, 18.196533203125)      # 6,470 and 74,533 packets of 256 bytes: 1,656,320 and 19,080,448
SECOND = (0.0029296875, 0.0)                 # 12 packets: 3,072 bytes


class Parse(unittest.TestCase):
    def test_the_packets_and_the_payload(self):
        self.assertEqual(P.parse("6470 74533 256\n"), (6470, 74533, 256))
        self.assertEqual(P.parse("12 0 256"), (12, 0, 256))

    def test_anything_else_is_no_reading(self):
        for text in ("", "6470 74533", "6470 74533 0", "-1 4 256", "x y z", None, "1 2 3 4 5"):
            with self.subTest(text=text):
                self.assertIsNone(P.parse(text))

    def test_the_estimate_in_megabytes_a_second(self):
        self.assertEqual(P.mb_per_s(6470, 256), 1.57958984375)
        self.assertEqual(P.mb_per_s(0, 256), 0.0)


class Reading:
    """One read of the counter file that the test lets happen: its text; `began` is set when the read starts, and the
    read returns once `go` is set."""

    def __init__(self, text: str):
        self.text, self.began, self.go = text, threading.Event(), threading.Event()


class SlowFile:
    """The counter file with a read that waits: each read takes the next Reading queued (next)."""

    def __init__(self):
        self.queue: list[Reading] = []

    def next(self, text: str) -> Reading:
        reading = Reading(text)
        self.queue.append(reading)
        return reading

    def __call__(self, path):
        reading = self.queue.pop(0)
        reading.began.set()
        reading.go.wait(10)
        return reading.text


class Poller(unittest.TestCase):
    def poller(self) -> tuple[P.AmdPcieBw, SlowFile]:
        slow = SlowFile()
        poller = P.AmdPcieBw("pcie_bw", read=slow)
        self.addCleanup(poller.close)
        return poller, slow

    def thread(self, poller: P.AmdPcieBw) -> threading.Thread:
        thread = poller._thread
        if thread is None:
            self.fail("no request started the poller's thread")
        return thread

    def test_nothing_is_read_before_a_sample_asks(self):
        poller, _ = self.poller()
        self.assertIsNone(poller._thread)
        self.assertEqual(poller.latest(), (None, None))

    def test_each_asked_reading_takes_the_file_as_it_is_then(self):
        poller, slow = self.poller()
        first = slow.next("6470 74533 256\n")
        poller.request()
        self.assertTrue(first.began.wait(10))
        self.assertEqual(poller.latest(), (None, None))
        first.go.set()
        second = slow.next("12 0 256\n")
        poller.request()
        self.assertTrue(second.began.wait(10))
        self.assertEqual(poller.latest(), FIRST)
        second.go.set()
        poller.close()
        self.assertEqual(poller.latest(), SECOND)
        self.assertFalse(self.thread(poller).is_alive())

    def test_asks_that_pile_up_are_one_reading(self):
        poller, slow = self.poller()
        first = slow.next("6470 74533 256\n")
        poller.request()
        self.assertTrue(first.began.wait(10))
        poller.request()
        poller.request()
        first.go.set()
        second = slow.next("12 0 256\n")
        poller.request()
        self.assertTrue(second.began.wait(10))
        second.go.set()
        poller.close()
        self.assertEqual(poller.latest(), SECOND)
        self.assertEqual(slow.queue, [])

    def test_a_close_under_a_read_waits_the_read_out_and_then_the_thread_is_gone(self):
        poller, slow = self.poller()
        under = slow.next("829 9579 256\n")
        poller.request()
        self.assertTrue(under.began.wait(10))
        closing = threading.Thread(target=poller.close, daemon=True)
        closing.start()
        under.go.set()
        closing.join(10)
        self.assertFalse(closing.is_alive())
        self.assertFalse(self.thread(poller).is_alive())
        self.assertEqual(tuple(round(x, 3) for x in poller.latest() if x is not None), (0.202, 2.339))   # 212,224 and 2,452,224 bytes

    def test_the_thread_is_one_however_many_asks(self):
        poller, slow = self.poller()
        first = slow.next("6470 74533 256\n")
        poller.request()
        self.assertTrue(first.began.wait(10))
        thread = self.thread(poller)
        poller.request()
        self.assertIs(poller._thread, thread)
        first.go.set()
        self.assertEqual(thread.name, "maya-pcie-bw")


class OneReading(unittest.TestCase):
    def test_a_reading_in_the_open_needs_no_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "pcie_bw")
            poller = P.AmdPcieBw(path)
            self.assertIsNone(poller.poll())
            self.assertEqual(poller.latest(), (None, None))
            Path(path).write_text("12 0 256\n", encoding="utf-8")
            self.assertEqual(poller.poll(), SECOND)
            self.assertEqual(poller.latest(), SECOND)
            Path(path).write_text("nothing here\n", encoding="utf-8")
            self.assertIsNone(poller.poll())
            self.assertEqual(poller.latest(), (None, None))
            self.assertIsNone(poller._thread)


class TheFile(unittest.TestCase):
    def path(self) -> str:
        """The path of a counter file in a folder removed with the test (the file is the test's to write)."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return str(Path(tmp.name) / "pcie_bw")

    def ended(self, path: str) -> tuple[P.AmdPcieBw, threading.Thread]:
        """A poller over the file after one request and its close, and its thread, which has ended."""
        poller = P.AmdPcieBw(path)
        poller.request()
        poller.close()
        thread = poller._thread
        if thread is None:
            self.fail("no request started the poller's thread")
        self.assertFalse(thread.is_alive())
        return poller, thread

    def test_the_file_is_read_whole(self):
        path = self.path()
        with open(path, "w") as f:
            f.write("12 0 256\n")
        self.assertEqual(P.read_text(path), "12 0 256\n")
        self.assertEqual(P.parse(P.read_text(path)), (12, 0, 256))

    def test_a_missing_file_raises(self):
        with self.assertRaises(OSError):
            P.read_text(self.path())

    def test_a_file_that_cannot_be_read_ends_its_thread_and_asks_for_nothing_more(self):
        poller, thread = self.ended(self.path())
        self.assertEqual(poller.latest(), (None, None))
        poller.request()
        self.assertIs(poller._thread, thread)
        self.assertEqual(poller.latest(), (None, None))

    def test_a_file_that_is_not_the_counters(self):
        path = self.path()
        with open(path, "w") as f:
            f.write("nothing here\n")
        poller, _ = self.ended(path)
        self.assertEqual(poller.latest(), (None, None))


if __name__ == "__main__":
    unittest.main()
