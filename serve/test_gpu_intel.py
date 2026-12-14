"""An Intel card on Linux as the kernel's files show it (serve/gpu_intel.py): the link to the host over a fake kernel
tree, the processes' memory and engines' time over a fake /proc, the readings that need the one before them."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import gpu_intel as G  # noqa: E402

HOPS = [("0000:00:01.0", "8.0 GT/s PCIe", 4, None), ("0000:01:00.0", "32.0 GT/s PCIe", 8, None),
        ("0000:02:01.0", "2.5 GT/s PCIe", 1, None), ("0000:03:00.0", "2.5 GT/s PCIe", 1, None)]
SENSORS = (("hwmon/hwmon0/name", "xe"), ("hwmon/hwmon0/temp2_input", "41000"), ("hwmon/hwmon0/temp2_label", "pkg"),
           ("hwmon/hwmon0/temp3_input", "60000"), ("hwmon/hwmon0/temp3_label", "vram"),
           ("hwmon/hwmon0/temp6_input", "38000"), ("hwmon/hwmon0/temp6_label", "vram_ch_0"),
           ("hwmon/hwmon0/energy1_input", "2953427628601"), ("hwmon/hwmon0/energy1_label", "card"),
           ("hwmon/hwmon0/energy2_input", "1187063999084"), ("hwmon/hwmon0/energy2_label", "pkg"),
           ("hwmon/hwmon0/power1_cap", "200000000"))


class Tree:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def put(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def hops(self, cards, top="devices/pci0000:00"):
        """[(address, max speed, max width, files)]: the path to the card, the card last -> the card's folder."""
        d = self.root / top
        for address, speed, width, files in cards:
            d = d / address
            for name, text in dict(files or {}).items():
                self.put(d / name, text)
            if speed is not None:
                self.put(d / "max_link_speed", speed)
            if width is not None:
                self.put(d / "max_link_width", str(width))
        return d

    def process(self, pid, text, target="/dev/dri/renderD128", fd="5"):
        fds = self.root / "proc" / str(pid) / "fd"
        fds.mkdir(parents=True, exist_ok=True)
        if (fds / fd).is_symlink():
            (fds / fd).unlink()
        os.symlink(target, fds / fd)
        self.put(self.root / "proc" / str(pid) / "fdinfo" / fd, text)


def card_at(tree: Tree, path, index=0) -> str:
    """The DRM card `index` (class/drm/card<N>/device) linked to a device folder -> its path, as sysfs shows it."""
    card = tree.root / "class/drm" / f"card{index}" / "device"
    card.parent.mkdir(parents=True, exist_ok=True)
    if not card.is_symlink():
        os.symlink(path, card)
    return str(card)


class TreeCase(unittest.TestCase):
    def tree(self) -> Tree:
        tree = Tree()
        self.addCleanup(tree.tmp.cleanup)
        return tree


class Link(TreeCase):
    def test_the_link_is_the_slowest_hop_to_the_card_upstream_port(self):
        tree = self.tree()
        d = tree.hops(HOPS)
        self.assertEqual(G.link(card_at(tree, d)), {"pcie_gen": 3, "pcie_gen_max": 3, "pcie_own_gen": 5, "pcie_width": 4,
                                                    "pcie_path": "2/2"})
        self.assertEqual(G.pci_of(card_at(tree, d)), "0000:03:00")

    def test_a_slot_port_behind_a_host_switch_marks_where_the_card_begins(self):
        tree = self.tree()
        d = tree.hops([("0000:00:01.0", "16.0 GT/s PCIe", 16, None), ("0000:02:00.0", "16.0 GT/s PCIe", 16, None),
                       ("0000:02:01.0", "8.0 GT/s PCIe", 8, {"slot": "3"}),
                       ("0000:03:00.0", "32.0 GT/s PCIe", 8, None), ("0000:04:00.0", "2.5 GT/s PCIe", 1, None)])
        self.assertEqual(G.link(card_at(tree, d)), {"pcie_gen": 3, "pcie_gen_max": 3, "pcie_own_gen": 5, "pcie_width": 8,
                                                    "pcie_path": "4/4"})

    def test_a_card_directly_in_its_slot(self):
        tree = self.tree()
        d = tree.hops([("0000:00:01.0", "16.0 GT/s PCIe", 16, None), ("0000:01:00.0", "8.0 GT/s PCIe", 8, None)])
        self.assertEqual(G.link(card_at(tree, d)), {"pcie_gen": 3, "pcie_gen_max": 3, "pcie_own_gen": 3, "pcie_width": 8,
                                                    "pcie_path": "2/2"})

    def test_an_unreadable_hop_leaves_the_negotiated_link(self):
        tree = self.tree()
        d = tree.hops([("0000:00:01.0", None, None, None),
                       ("0000:01:00.0", "32.0 GT/s PCIe", 8, {"current_link_speed": "8.0 GT/s PCIe",
                                                               "current_link_width": "4"})])
        self.assertEqual(G.link(card_at(tree, d)), {"pcie_gen": 3, "pcie_gen_max": 3, "pcie_own_gen": 5, "pcie_width": 4,
                                                    "pcie_path": "1/2"})

    def test_no_path_above_the_card(self):
        tree = self.tree()
        d = tree.hops([("0000:03:00.0", "2.5 GT/s PCIe", 1, None)])
        self.assertEqual(G.link(card_at(tree, d)), {})
        self.assertEqual(G.pci_of(None), None)

    def test_the_name(self):
        self.assertEqual((G.product(0xE211, "Arc (Battlemage, e211)"), G.product(0xE20B, "Arc (Battlemage, e20b)")),
                         ("Intel Arc Pro B60", "Intel Arc (Battlemage, e20b)"))


class Scan(unittest.TestCase):
    def test_the_memory_the_processes_hold_and_the_engines_time(self):
        tree = Tree()
        self.addCleanup(tree.tmp.cleanup)
        tree.process(10, "pos:\t0\nflags:\t02400002\ndrm-pdev:\t0000:03:00.0\ndrm-total-vram0:\t1000 KiB\n"
                         "drm-cycles-ccs:\t900\ndrm-total-cycles-ccs:\t1000\ndrm-cycles-bcs:\t100\ndrm-total-cycles-bcs:\t1000\n"
                         "drm-cycles-rcs0:\t50\ndrm-total-cycles-rcs0:\t1000\n")
        tree.process(11, "drm-pdev:\t0000:03:00.0\ndrm-total-vram0:\t500 KiB\ndrm-cycles-ccs:\t100\ndrm-total-cycles-ccs:\t1000\n")
        tree.process(12, "drm-pdev:\t0000:13:00.0\ndrm-total-vram0:\t7 KiB\n", target="/dev/dri/card1")
        tree.process(13, "pos:\t0\n", target="/dev/null")
        tree.process(14, "drm-pdev:\t0000:03:00.0\ndrm-total-vram0:\t9 KiB\n", fd="6", target="/dev/dri/renderD128")
        tree.put(tree.root / "proc/14/fdinfo/6", "drm-pdev:\t0000:03:00.0\ndrm-total-vram0:\t9 KiB\n")
        self.assertEqual(G.scan(str(tree.root / "proc")), {
            "0000:03:00": {"vram": (1000 + 500 + 9) << 10,
                           "cycles": {"ccs": 1000, "bcs": 100, "rcs": 50}, "total": {"ccs": 1000, "bcs": 1000, "rcs": 1000}},
            "0000:13:00": {"vram": 7 << 10, "cycles": {}, "total": {}}})

    def test_without_proc(self):
        self.assertEqual(G.scan("/proc-that-is-not"), {})


class Readings(TreeCase):
    def live(self) -> tuple[G.Live, Tree]:
        """A card in the tree with its sensors (the package at 41 °C, its memory at 60 °C and one of its channels at
        38 °C, two energy counters, a cap of 200 W) -> (its readings, the tree they are in)."""
        tree = self.tree()
        d = tree.hops([*HOPS[:-1], ("0000:03:00.0", "2.5 GT/s PCIe", 1, {})])
        for f, v in SENSORS:
            tree.put(d / f, v)
        return G.Live(str(d), proc=str(tree.root / "proc")), tree

    def hold(self, live: G.Live, tree: Tree, vram: int, ccs: int, bcs: int, total: int, energy: int) -> None:
        """Process 10 holds `vram` KiB of the card and its compute and its copy engine have run `ccs` and `bcs` ns of
        `total` each; the card's energy counter reads `energy`."""
        tree.process(10, f"drm-pdev:\t0000:03:00.0\ndrm-total-vram0:\t{vram} KiB\ndrm-cycles-ccs:\t{ccs}\n"
                         f"drm-total-cycles-ccs:\t{total}\ndrm-cycles-bcs:\t{bcs}\ndrm-total-cycles-bcs:\t{total}\n")
        tree.put(Path(live.dev) / "hwmon/hwmon0/energy1_input", str(energy))

    def test_the_readings_need_the_one_before(self):
        live, tree = self.live()
        self.hold(live, tree, 21166980, 500, 100, 1000, 2953427628601)
        self.assertEqual(live.read(), {"pcie_gen": 3, "pcie_gen_max": 3, "pcie_own_gen": 5, "pcie_width": 4,
                                       "pcie_path": "2/2", "mem_used": 21166980 << 10, "temp": 41.0,
                                       "power_limit": 200.0})
        self.hold(live, tree, 21166980, 900, 950, 2000, 2953427628601 + 4_000_000)
        got = live.read()
        self.assertEqual((got["util"], got["copy_busy"]), (40.0, 85.0))
        self.assertIsNotNone(got["power"])
        self.assertGreater(got["power"], 0.0)
        self.assertEqual((got["temp"], got["power_limit"], got["mem_used"]), (41.0, 200.0, 21166980 << 10))

    def test_an_energy_counter_that_went_backwards_gives_no_power(self):
        live, tree = self.live()
        self.hold(live, tree, 1000, 500, 100, 1000, 5000)
        live.read()
        self.hold(live, tree, 1000, 700, 100, 2000, 4000)
        self.assertIsNone(live.read().get("power"))

    def test_a_card_whose_process_is_gone(self):
        live, tree = self.live()
        self.hold(live, tree, 1000, 500, 100, 1000, 5000)
        live.read()
        for f in (tree.root / "proc/10/fdinfo").iterdir():
            f.unlink()
        got = live.read()
        self.assertEqual((got.get("mem_used"), got.get("util"), got["temp"]), (None, None, 41.0))

    def test_without_hwmon(self):
        tree = self.tree()
        d = tree.hops(HOPS[:2])
        self.assertIsNone(G.hwmon_dir(str(d)))
        self.assertEqual(G.Live(str(d), proc="/proc-that-is-not").read(),
                         {"pcie_gen": 3, "pcie_gen_max": 3, "pcie_own_gen": 5, "pcie_width": 4, "pcie_path": "2/2"})

    def test_a_temperature_by_label_or_the_first_sensor(self):
        tree = self.tree()
        hw = tree.root / "hwmon0"
        for f, v in (("temp1_input", "50000"), ("temp1_label", "GPU Core"), ("temp2_input", "41000"), ("temp2_label", "pkg")):
            tree.put(hw / f, v)
        self.assertEqual((G.temperature(str(hw)), G.energy(str(hw))), (50.0, None))
        (hw / "temp2_label").unlink()
        self.assertEqual(G.temperature(str(hw)), 50.0)
        (hw / "temp1_label").unlink()
        self.assertEqual(G.temperature(str(hw)), 50.0)
        self.assertEqual(G.temperature(str(tree.root / "none")), None)


if __name__ == "__main__":
    unittest.main()
