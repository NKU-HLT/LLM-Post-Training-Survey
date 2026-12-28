"""Verify the compact study or rebuild both studies from archived records offline."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def run(*args, cwd=ROOT):
    print("\n>>>", *args, flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=cwd, check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONOPTIMIZE=""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Path to the extracted rg-raw directory")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 10):
        parser.error("Use Python 3.10+ with assertions enabled")
    if args.raw and (os.name != "posix" or not (args.raw / "formal/identity.json").is_file()):
        parser.error("Raw verification requires macOS/Linux and the extracted rg-raw directory")
    run("verify_files.py")
    run("reproduce.py", "--verify-only")
    run("evidence/verify.py")
    run("check_retention.py")
    run("-m", "unittest", "discover", "-s", "tests")
    if os.name == "posix":
        run("gpu/run.py", "audit")
        run("gpu/test_offline.py")
        run("-m", "unittest", "test_cpu.Rules", cwd=ROOT / "gpu/engine")
    if args.raw:
        raw = args.raw.resolve()
        formal = raw / "formal"
        run("verify_files.py", cwd=raw)
        with TemporaryDirectory() as temp:
            run("gpu/compare_run.py", formal, Path(temp) / "rebuilt")
        run("cross_level.py", "--raw", formal)
        run("first_token_top_p.py", "--raw", formal)
        run("exit_alignment.py", "--raw", raw)
        run("unit_counts/reproduce_counts.py", "--raw", raw / "unit_counts")
    else:
        run("cross_level.py")
        run("unit_counts/reproduce_counts.py")
    print("\nPASS", "full archive" if args.raw else "compact study")


if __name__ == "__main__":
    main()

