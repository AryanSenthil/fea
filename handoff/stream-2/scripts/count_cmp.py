import sys
import xml.etree.ElementTree as ET


def read(path):
    out = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        name = f"{case.get('classname')}::{case.get('name')}"
        state = "passed"
        for child in case:
            if child.tag in ("failure", "error"):
                state = "failed"
            elif child.tag == "skipped":
                state = "xfailed" if child.get("type") == "pytest.xfail" else "skipped"
        out[name] = state
    return out


a, b = read(sys.argv[1]), read(sys.argv[2])
gone, new = sorted(set(a) - set(b)), sorted(set(b) - set(a))
print("only before", len(gone), "only after", len(new))
files = {}
for n in gone:
    files.setdefault(n.split("::")[0], [0, 0])[0] += 1
for n in new:
    files.setdefault(n.split("::")[0], [0, 0])[1] += 1
for f, (g, n) in sorted(files.items()):
    print(f"  {f}: -{g} +{n}")
print("failed after:", sorted(n for n, s in b.items() if s == "failed"))
