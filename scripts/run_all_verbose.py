import glob
import os
import subprocess
import sys

mods = sorted(
    os.path.basename(p)[:-3]
    for p in glob.glob("tests/test_*.py")
)

failed = []
for name in mods:
    print("RUN ", name, flush=True)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "tests.run_selected", name],
            timeout=180,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        print("HANG", name, flush=True)
        failed.append(name)
        continue

    if result.returncode != 0 or "FAIL" in result.stdout:
        print("FAIL", name, flush=True)
        failed.append(name)

print("done. failed:", failed, flush=True)
