#!/usr/bin/env python3
"""rewrite.py IN.cu OUT.cpp: a kernel file's launches, `kernel<<<grid, threads, 0, s>>>(args);`, as calls of the host
emulation's nc_host::launch (nc_cuda_host.h) - the only CUDA syntax a C++ compiler does not take."""
import re, sys
src = open(sys.argv[1]).read()
pat = re.compile(r"([A-Za-z_]\w*(?:<[^<>;()]*>)?)<<<\s*([^,;]+),\s*([^,;]+),\s*0,\s*s\s*>>>\(([^;]*)\);")
out, n = pat.subn(r"nc_host::launch(\2, \3, [&] { \1(\4); });", src)
assert n > 0 and "<<<" not in out, (n, out.count("<<<"))
open(sys.argv[2], "w").write("// rewritten from %s by tests/nemochonk/cuda_host/rewrite.py\n" % sys.argv[1].split("/")[-1] + out)
