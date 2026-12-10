"""Read members of a large remote zip with HTTP range requests (no full download).

  python -I optsearch/detfit/remotezip.py list    URL SIZE OUT_LIST.txt
  python -I optsearch/detfit/remotezip.py extract URL SIZE LIST_SUBSET.txt OUT_DIR [--workers 6]

Used for the 40-43 GB WiSARD and NOMAD archives so only a subset is fetched. Members are written as plain files;
nothing extracted is executed.
"""
import io
import os
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests

BLOCK = 4 << 20


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, size, block=BLOCK):
        self.url, self.size, self.block, self.pos = url, size, block, 0
        self.cache = {}
        self.sess = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, a, b):
        import time
        for t in range(120):          # Drive serves an intermittent 'quota exceeded' page: be patient
            try:
                r = self.sess.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == b - a + 1:
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(min(60, 3 * (t + 1)))
        raise IOError(f"range {a}-{b} failed: HTTP {r.status_code} len {len(r.content)} {r.content[:80]!r}")

    def _block(self, i):
        if i not in self.cache:
            if len(self.cache) > 16:
                self.cache.pop(next(iter(self.cache)))
            a = i * self.block
            self.cache[i] = self._get(a, min(a + self.block, self.size) - 1)
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 4 * self.block:                      # large read: one direct request
            data = self._get(self.pos, self.pos + n - 1)
            self.pos += n
            return data
        out = bytearray()
        while n > 0:
            i, o = divmod(self.pos, self.block)
            b = self._block(i)[o:o + n]
            out += b
            self.pos += len(b)
            n -= len(b)
        return bytes(out)

    def readinto(self, buf):
        d = self.read(len(buf))
        buf[:len(d)] = d
        return len(d)


def open_zip(url, size):
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url, size), buffer_size=1 << 20))


def main():
    cmd, url, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
    if cmd == "list":
        z = open_zip(url, size)
        with open(sys.argv[4], "w") as f:
            for i in z.infolist():
                f.write(f"{i.file_size}\t{i.compress_size}\t{i.header_offset}\t{i.compress_type}\t{i.filename}\n")
        print(len(z.infolist()), "entries")
        return
    # extract: argv[4] = listing subset (lines from `list`), one ranged request per member
    import struct
    import zlib
    rows = [ln.rstrip("\n").split("\t", 4) for ln in open(sys.argv[4]) if ln.strip()]
    out = os.path.realpath(sys.argv[5])
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    hf = HttpRangeFile(url, size)

    def one(row):
        usize, csize, off, ctype, name = int(row[0]), int(row[1]), int(row[2]), int(row[3]), row[4]
        dst = os.path.realpath(os.path.join(out, name))
        if not dst.startswith(out + os.sep) or name.endswith("/"):
            return None
        if os.path.exists(dst):
            return None
        raw = hf._get(off, min(off + 30 + len(name.encode()) + 1024 + csize, size) - 1)
        nlen, xlen = struct.unpack("<HH", raw[26:30])
        data = raw[30 + nlen + xlen: 30 + nlen + xlen + csize]
        if ctype == 8:
            data = zlib.decompress(data, -15)
        elif ctype != 0:
            return f"unsupported compression {ctype} {name}"
        if len(data) != usize:
            return f"size mismatch {name}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst + ".tmp", "wb") as f:
            f.write(data)
        os.replace(dst + ".tmp", dst)
        return None

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(one, rows):
            done += 1
            if r:
                print(r, flush=True)
            if done % 500 == 0:
                print(f"{done}/{len(rows)}", flush=True)
    print("extracted", done)


if __name__ == "__main__":
    main()
