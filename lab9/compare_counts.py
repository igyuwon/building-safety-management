#!/usr/bin/env python3
"""Compare the parking sign's displayed available-space count against the count
detected from calibrated parking-spot occupancy (analyze_occupancy.py outputs),
and report the calibration error/offset.

Usage:
    python3 compare_counts.py --displayed 14 results/data1.json results/data2.json ...
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", type=Path, help="analyze_occupancy.py JSON outputs to sum together")
    ap.add_argument("--displayed", type=int, required=True, help="available-space count shown on the parking sign")
    args = ap.parse_args()

    total_spots = 0
    total_occupied = 0
    total_available = 0
    print(f"{'video':<20} {'total':>6} {'occupied':>8} {'available':>9}")
    for p in args.results:
        data = json.loads(p.read_text())
        total_spots += data["total_spots"]
        total_occupied += data["occupied"]
        total_available += data["available"]
        print(f"{Path(data['video']).name:<20} {data['total_spots']:>6} {data['occupied']:>8} {data['available']:>9}")

    print("-" * 46)
    print(f"{'TOTAL':<20} {total_spots:>6} {total_occupied:>8} {total_available:>9}")

    diff = args.displayed - total_available
    print()
    print(f"displayed on sign : {args.displayed}")
    print(f"detected (actual) : {total_available}")
    print(f"difference (sign - actual) : {diff:+d}")
    if diff != 0:
        print(f"=> suggested calibration offset for the sign: subtract {diff:+d} from its displayed count")
    else:
        print("=> sign matches detected count, no calibration needed")


if __name__ == "__main__":
    main()
