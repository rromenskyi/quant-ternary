"""Round-robin A/B of bench_fork.py variants on a busy machine: each round
runs every variant once, in turn, so load and heat hit all of them alike.
Prints the median tok/s per variant.

  python ab.py OUT.jsonl ROUNDS MODEL TOKENS -- "VARIANT ARGS" ["VARIANT ARGS" ...]

VARIANT ARGS: the share and flags for bench_fork.py, e.g. "0.25 --no-ahead".
"""
import json
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def main():
    sep = sys.argv.index("--")
    out, rounds, model, tokens = sys.argv[1:sep]
    variants = sys.argv[sep + 1 :]
    got = {v: [] for v in variants}
    for r in range(int(rounds)):
        for v in variants:
            args = shlex.split(v)
            cmd = [sys.executable, "-I", str(HERE / "bench_fork.py"), model, args[0],
                   str(HERE / "prompt_code.txt"), tokens, *args[1:], "--plain", "--out", out]
            row = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
            got[v].append(row["decode_tps"])
            print(f"round {r + 1} | {v} | {row['decode_tps']} tok/s | free {row['before']['free_pct']}%", flush=True)
    print("median:")
    for v, xs in got.items():
        print(f"  {v}: {statistics.median(xs)} tok/s  {xs}")


if __name__ == "__main__":
    main()
