"""Correlate the wheel's behaviour with the hip torque, from the same bus log."""
import sys
from bisect import bisect_right
from collections import defaultdict

PATH = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\21526\Desktop\2.csv"
raw = open(PATH, "rb").read()
for enc in ("utf-8-sig", "gbk", "utf-8"):
    try:
        text = raw.decode(enc)
        break
    except UnicodeDecodeError:
        continue

rows = []
for ln in text.splitlines()[1:]:
    p = [x.strip() for x in ln.split(",")]
    if len(p) < 9 or not p[0].isdigit():
        continue
    h, m, rest = p[1].split(":")
    sec, frac = rest.split(".")
    t = int(h) * 3600 + int(m) * 60 + int(sec) + float("0." + frac)
    rows.append((t, [int(x, 16) for x in p[6].split()], int(p[7], 16)))
t0 = rows[0][0]
for r in rows:
    if r[0] < t0 - 43200:
        t0 -= 86400
span = rows[-1][0] - t0

tau = defaultdict(list)      # motor -> [(t, torque)]
status, s4, cur = [], [], []
for t, d, cid in rows:
    typ, tgt, d2 = (cid >> 24) & 0x1F, cid & 0xFF, (cid >> 8) & 0xFFFF
    tt = t - t0
    if typ == 1:
        tau[tgt].append((tt, d2 / 65535.0 * 34.0 - 17.0))
    elif cid == 0x91A and len(d) == 8:
        status.append((tt,
                       int.from_bytes(bytes(d[0:4]), "big", signed=True),
                       int.from_bytes(bytes(d[4:6]), "big", signed=True) / 10.0,
                       int.from_bytes(bytes(d[6:8]), "big", signed=True) / 1000.0))
    elif cid == 0x11A:
        cur.append((tt, int.from_bytes(bytes(d[0:4]), "big", signed=True) / 1000.0))
    elif cid == 0x101A and len(d) == 8:
        s4.append((tt, int.from_bytes(bytes(d[4:6]), "big", signed=True) / 10.0))

def nearest(series, t):
    ts = [x[0] for x in series]
    i = bisect_right(ts, t) - 1
    return series[max(i, 0)] if series else None

print(f"span={span:.2f}s  status={len(status)}  cmd={len(cur)}")
print(f"command: min={min(c[1] for c in cur):+.2f} max={max(c[1] for c in cur):+.2f} A")

# bucket the wheel behaviour by |hip torque|
print("\n|hip tau| bucket -> wheel behaviour")
print(f"{'|tau| range':>14} {'n':>6} {'|erpm| mean':>12} {'|I_motor| mean':>15} "
      f"{'|I_in| mean':>12} {'erpm!=0':>8}")
buckets = [(0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20),
           (0.20, 0.40), (0.40, 0.80)]
for lo, hi in buckets:
    sel = []
    for tt, e, i, du in status:
        a = nearest(tau[0x02], tt)
        b = nearest(tau[0x04], tt)
        if a is None or b is None:
            continue
        m = max(abs(a[1]), abs(b[1]))
        if lo <= m < hi:
            sel.append((e, i, du))
    if not sel:
        continue
    nz = sum(1 for e, _, _ in sel if e != 0)
    print(f"{lo:6.2f}..{hi:5.2f} {len(sel):6d} "
          f"{sum(abs(e) for e, _, _ in sel)/len(sel):12.0f} "
          f"{sum(abs(i) for _, i, _ in sel)/len(sel):15.2f} "
          f"{'':12} {100*nz/len(sel):7.0f}%")

# same split for the input current
print("\ninput current (0x101A) vs |hip tau|")
for lo, hi in buckets:
    sel = []
    for tt, iin in s4:
        a = nearest(tau[0x02], tt)
        b = nearest(tau[0x04], tt)
        if a is None or b is None:
            continue
        m = max(abs(a[1]), abs(b[1]))
        if lo <= m < hi:
            sel.append(iin)
    if sel:
        print(f"  {lo:5.2f}..{hi:5.2f}  n={len(sel):5d}  |I_in| mean="
              f"{sum(abs(x) for x in sel)/len(sel):6.2f} A  max={max(map(abs, sel)):6.2f} A")

# time series: does the wheel spin only in specific phases?
print("\nerpm / motor current / hip torque, 1 s bins")
print(f"{'t':>6} {'|erpm|max':>10} {'|I|max':>7} {'tau02':>7} {'tau04':>7}")
binsz = 1.0
nb = int(span / binsz) + 1
for k in range(nb):
    lo, hi = k * binsz, (k + 1) * binsz
    e = [abs(x[1]) for x in status if lo <= x[0] < hi]
    i = [abs(x[2]) for x in status if lo <= x[0] < hi]
    a = [abs(x[1]) for x in tau[0x02] if lo <= x[0] < hi]
    b = [abs(x[1]) for x in tau[0x04] if lo <= x[0] < hi]
    if not e:
        continue
    print(f"{lo:6.1f} {max(e):10d} {max(i):7.1f} "
          f"{(sum(a)/len(a) if a else 0):7.3f} {(sum(b)/len(b) if b else 0):7.3f}")
