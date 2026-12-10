#!/usr/bin/env bash
# Parallel ranged download with curl: pdl.sh URL OUTFILE SIZE [NPAR] [CHUNK_MB]
set -u
url="$1"; out="$2"; size="$3"; npar="${4:-8}"; chunk=$(( ${5:-200} * 1024 * 1024 ))
parts="${out}.parts"; mkdir -p "$parts"
n=$(( (size + chunk - 1) / chunk ))
seq 0 $((n-1)) | xargs -P "$npar" -I{} bash -c '
  i={}; a=$(( i * '"$chunk"' )); b=$(( a + '"$chunk"' - 1 )); [ $b -ge '"$size"' ] && b=$(( '"$size"' - 1 ))
  f="'"$parts"'/$(printf %05d $i)"; want=$(( b - a + 1 ))
  for try in 1 2 3 4 5 6 7 8; do
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    [ "$have" -eq "$want" ] && exit 0
    [ "$have" -gt "$want" ] && { rm -f "$f"; have=0; }
    curl -sL --max-time 1800 -r $(( a + have ))-$b "'"$url"'" >> "$f"
  done
  echo "chunk $i failed" >&2'
for f in "$parts"/*; do :; done
total=$(du -cb "$parts"/* | tail -1 | cut -f1)
if [ "$total" -eq "$size" ]; then cat "$parts"/* > "$out" && rm -rf "$parts" && echo "OK $out"; else echo "INCOMPLETE $total / $size"; fi
