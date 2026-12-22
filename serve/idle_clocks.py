"""Opt-in idle clocks for the four-GPU, dual-Xeon Maya host."""

import subprocess
import sys
from pathlib import Path


def set_clocks(idle: bool) -> None:
    limits = sorted(Path("/sys/devices/system/cpu/intel_uncore_frequency").glob(
        "package_*/max_freq_khz"
    ))
    if len(limits) != 2:
        raise RuntimeError("idle clocks require two Xeon uncore controls")

    graphics = ["-lgc", "135,135"] if idle else ["-rgc"]
    frequency = "1200000\n" if idle else "2400000\n"
    errors = []
    for command, data in (
        (["nvidia-smi", *graphics], None),
        (["tee", *map(str, limits)], frequency),
    ):
        try:
            result = subprocess.run(
                ["sudo", "-n", *command], input=data, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5, check=True,
            )
            # Some nvidia-smi versions report an unsupported operation with exit code zero.
            if "not supported" in result.stdout.lower():
                raise RuntimeError(result.stdout.strip())
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            errors.append(str(exc))
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    if sys.argv[1:] != ["restore"]:
        sys.exit("usage: python -m serve.idle_clocks restore")
    set_clocks(False)
