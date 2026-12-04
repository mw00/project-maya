// include/strata/mgpu/pcie_link.hpp - what the operating system says about a GPU's PCIe link and about how two GPUs hang off the board.
// No GPU runtime call: Linux reads sysfs (NVIDIA and AMD alike), NVIDIA also asks NVML when the library is there (Windows, containers).
// The measured bandwidths in the DeviceSet are the truth; these are the labels that explain them (an idle card may sit at gen1).
#pragma once

#include <string>

namespace maya::qwen::mgpu {

struct PcieLink {
    bool ok = false;
    int gen = 0, width = 0;          // current state
    int gen_max = 0, width_max = 0;  // what the slot and the card allow
};

// "16.0 GT/s PCIe" (sysfs), "8.0 GT/s" -> generation 4, 3; 0 when the text is not a link speed
int pcie_gen_from_speed_text(const std::string& text);

// by PCI address ("0000:65:00.0"); ok = false when nothing could be read
PcieLink read_pcie_link(const std::string& bdf);

// PCI bridges two devices' resolved sysfs paths share ("/sys/devices/pci0000:00/0000:00:02.0/0000:03:00.0": the last component is the device itself).
// 0 = they hang off different root ports (the "PHB / NODE / SYS" case of nvidia-smi topo): P2P over such a board is where #2666 happened.
int common_bridges_of_paths(const std::string& path_a, const std::string& path_b);

// the same from two PCI addresses; -1 when the paths cannot be read (not Linux, or no such device)
int common_bridges(const std::string& bdf_a, const std::string& bdf_b);

}  // namespace strata::mgpu
