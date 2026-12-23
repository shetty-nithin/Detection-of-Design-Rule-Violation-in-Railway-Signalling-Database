"""show_loader.py - demo of the XML reader for the presentation.
   python show_loader.py --data data [--section Signals] [--rows 3]
Prints (1) raw XML snippet of one object, (2) the table row it becomes,
(3) per-project section/row counts and load time, (4) largest sections."""
import argparse, os, time
import xml.etree.ElementTree as ET
import pandas as pd
from sydb.loader import load_xml, load_sydb, EXCLUDE_SECTIONS

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--section", default=None)
ap.add_argument("--rows", type=int, default=3)
a = ap.parse_args()
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 12)
projs = sorted(p for p in os.listdir(a.data) if os.path.exists(os.path.join(a.data, p, "sydb.xml")))
first = os.path.join(a.data, projs[0], "sydb.xml")

root = ET.parse(first).getroot()
secs = [s for s in root if len(s)]
pref = a.section or "Signals"
sec = next((s for s in secs if s.tag == pref), next(s for s in secs if s.tag not in EXCLUDE_SECTIONS))
print("=" * 90, f"\n1) RAW XML  (project {projs[0]}, section {sec.tag}, first object)\n" + "=" * 90)
txt = ET.tostring(sec[0], encoding="unicode")
print(txt[:1500] + (" ..." if len(txt) > 1500 else ""))

raw = load_xml(first)
print("=" * 90, f"\n2) THE SAME OBJECT AS A TABLE ROW  (section {sec.tag})\n" + "=" * 90)
print(raw[sec.tag].head(a.rows).T.head(25).to_string())

print("=" * 90, "\n3) ALL PROJECTS: sections, objects, columns, load time\n" + "=" * 90)
rows = []
for p in projs:
    f = os.path.join(a.data, p, "sydb.xml")
    t0 = time.time(); r = load_xml(f); t_raw = time.time() - t0
    tb = load_sydb(f, cache=False, verbose=False)
    rows.append(dict(project=p, size_MB=round(os.path.getsize(f) / 1e6, 1), raw_sections=len(r),
                     kept_sections=len(tb), objects=sum(len(d) for d in tb.values()),
                     columns=sum(d.shape[1] for d in tb.values()), parse_s=round(t_raw, 1)))
print(pd.DataFrame(rows).to_string(index=False))

print("=" * 90, f"\n4) LARGEST SECTIONS in {projs[0]} (objects x columns)\n" + "=" * 90)
tb = load_sydb(first, cache=False, verbose=False)
big = sorted(tb.items(), key=lambda kv: -len(kv[1]))[:8]
print(pd.DataFrame([dict(section=k, objects=len(d), columns=d.shape[1]) for k, d in big]).to_string(index=False))
