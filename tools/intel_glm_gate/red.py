# red.py <dump> <out.t64> [k] : reduces an engine score dump (MAYA_GLM_SCORE_DUMP: rows of n_vocab float32
# log-softmax values, one per scored position) to the compact layout MAYA_GLM_SCORE_TOPK reads: int32 k, then per
# position k int32 token ids (best first) and their k float32 log-probs.  <dump> may be a FIFO (read to its end).
import sys

import numpy as np

V = 154880
src, dst = sys.argv[1], sys.argv[2]
k = int(sys.argv[3]) if len(sys.argv) > 3 else 64
n = 0
with open(src, "rb") as f, open(dst, "wb") as o:
    o.write(np.int32(k).tobytes())
    while True:
        b = f.read(V * 4)
        while 0 < len(b) < V * 4:
            more = f.read(V * 4 - len(b))
            if not more:
                break
            b += more
        if len(b) < V * 4:
            if b:
                print("red: %d stray bytes at the end" % len(b))
            break
        row = np.frombuffer(b, dtype=np.float32)
        idx = np.argpartition(row, V - k)[V - k:]
        idx = idx[np.lexsort((idx, -row[idx]))].astype(np.int32)
        o.write(idx.tobytes())
        o.write(row[idx].astype(np.float32).tobytes())
        n += 1
print("red: %d rows -> %s" % (n, dst))
