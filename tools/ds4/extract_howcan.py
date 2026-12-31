"""Extract karminski's DeepSeek 1214 L15 basis without executing PyTorch pickle data."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

SOURCE = "https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov"
MEMBER = "subspace_L15_1214/data/2"
SIZE = 2 * 4 * 5120 * 4
SHA256 = "1e93d5b935237beac4d1f76a0988bea49001c67ddfe8f1435ef245006907d8f8"


def extract(checkpoint, output):
    """Read only the pinned, contiguous [2, 20480] little-endian float32 storage."""
    with ZipFile(checkpoint) as archive:
        if MEMBER not in archive.namelist() or archive.getinfo(MEMBER).file_size != SIZE:
            raise ValueError("expected the original subspace_L15_1214.pt from " + SOURCE)
        data = archive.read(MEMBER)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("unexpected 1214 basis checksum")
    with Path(output).open("xb") as f:
        f.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="subspace_L15_1214.pt from " + SOURCE)
    parser.add_argument("output", help="new raw float32 file for MAYA_DS4_HOWCAN_BASIS")
    args = parser.parse_args()
    extract(args.checkpoint, args.output)
