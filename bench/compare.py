"""Check a full forward sweep. Optionally include a complete reverse sweep."""
import argparse
import csv
from collections import defaultdict
from statistics import median


def load(path):
    groups = defaultdict(dict)
    with open(path) as stream:
        for row in csv.reader(stream):
            if not row or row[0] not in {"txccl", "moreh", "reverse"}:
                continue
            op, size, page, index, elapsed, cycles = row
            key = (op, int(size), int(page))
            if int(index) in groups[key] or int(elapsed) <= 0:
                raise ValueError(f"duplicate or invalid sample {row}")
            groups[key][int(index)] = (int(elapsed), cycles)
    ops = ["txccl", "moreh"]
    if any(key[0] == "reverse" for key in groups):
        ops.append("reverse")
    expected = {(op, mib << 20, page) for op in ops for mib in (1, 16, 256) for page in (4096, 32768)}
    if set(groups) != expected or any(set(rows) != set(range(5)) for rows in groups.values()):
        raise ValueError("expected both page sizes, all three payload sizes and five samples per case")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("--csv", help="write normalized sample data")
    args = parser.parse_args()
    groups = load(args.log)
    if args.csv:
        with open(args.csv, "w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["operation", "bytes", "page_bytes", "sample", "host_ns", "moreh_cycles"])
            for key, rows in sorted(groups.items()):
                for index, values in sorted(rows.items()):
                    writer.writerow([*key, index, *values])

    rates = {key: key[1] / median(t for t, _ in rows.values()) for key, rows in groups.items()}
    print("MiB  page_B  txccl_GB/s  moreh_GB/s  relative  reverse_GB/s")
    passed = True
    for op, size, page in sorted(rates):
        if op != "txccl":
            continue
        ours = rates[op, size, page]
        ref = rates["moreh", size, page]
        reverse = rates.get(("reverse", size, page), float("nan"))
        print(f"{size >> 20:3} {page:7} {ours:11.2f} {ref:11.2f} {ours/ref:9.1%} {reverse:13.2f}")
        passed &= ours >= 0.8 * ref
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
