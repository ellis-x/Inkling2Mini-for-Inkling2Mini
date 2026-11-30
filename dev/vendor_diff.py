#!/Users/Shared/inkling2/py/bin/python
"""How much framework source this workspace changed: engine/vendor/<name> vs the pristine copy in
/Users/Shared/inkling2/pristine/<name>. The hidden evaluation reports the same numbers (vendor_lines_changed,
vendor_files_changed) against its own copy of the originals.

usage: dev/vendor_diff.py [--stat | --patch]     (default: per-framework totals)
"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRISTINE = Path("/Users/Shared/inkling2/pristine")
mode = sys.argv[1] if len(sys.argv) > 1 else ""
total_lines = total_files = 0
for name in sorted(p.name for p in PRISTINE.iterdir() if p.is_dir()):
    ours = ROOT / "engine/vendor" / name
    if not ours.is_dir():
        print(f"{name}: not vendored")
        continue
    args = ["git", "-c", "core.quotepath=off", "diff", "--no-index", "--no-renames"]
    if mode == "--patch":
        subprocess.run(args + [str(PRISTINE / name), str(ours)])
        continue
    out = subprocess.run(args + ["--numstat", str(PRISTINE / name), str(ours)], capture_output=True, text=True).stdout
    lines = files = 0
    for row in out.splitlines():
        a, d, path = row.split("\t", 2)
        if "__pycache__" in path or "/build" in path or (a, d) == ("0", "0"):
            continue                                  # mode-only changes are not edits
        files += 1
        lines += (int(a) if a.isdigit() else 0) + (int(d) if d.isdigit() else 0)
        if mode == "--stat":
            print(f"  {a:>6} {d:>6}  {path}")
    print(f"{name}: {files} files, {lines} lines changed")
    total_lines, total_files = total_lines + lines, total_files + files
print(f"total: {total_files} files, {total_lines} lines changed")
