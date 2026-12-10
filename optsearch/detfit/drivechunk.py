"""Fetch a public Google Drive file in small ranged chunks with patient retries (the Drive 'quota exceeded' page is
served intermittently for popular files).  python -I drivechunk.py FILE_ID SIZE OUT [CHUNK_BYTES]"""
import os
import sys
import time

import requests

fid, size, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ch = int(sys.argv[4]) if len(sys.argv) > 4 else 65536
url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
s = requests.Session()
have = os.path.getsize(out) if os.path.exists(out) else 0
fails = 0
with open(out, "ab") as f:
    while have < size:
        b = min(have + ch, size) - 1
        try:
            r = s.get(url, headers={"Range": f"bytes={have}-{b}"}, timeout=60)
            ok = r.status_code == 206 and len(r.content) == b - have + 1
        except requests.RequestException:
            ok = False
        if ok:
            f.write(r.content)
            f.flush()
            have = b + 1
            fails = 0
        else:
            fails += 1
            if fails > 400:
                sys.exit(f"giving up at {have}")
            time.sleep(min(60, 2 + fails))
print("done", out, have)
