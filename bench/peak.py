"""Evaluate host-observed unidirectional throughput against physical line rate."""
import argparse
import csv
from statistics import median

# Fixed denominators for the tested pairs. A disabled link does not lower the target.
TOPOLOGY = {"wh": (2, 100), "bh": (4, 200)}
SIZES = (1, 16, 256)
PAGES = (4096, 32768)
DIRECTIONS = ("txccl", "reverse")


def read_samples(path, links):
    samples = {}
    with open(path) as stream:
        for line in stream:
            if not line.startswith(("txccl,", "reverse,")):
                continue
            direction, size, page, index, elapsed, active = line.strip().split(",")
            key = direction, int(size), int(page), int(index)
            if key in samples or int(elapsed) <= 0 or int(active) != links:
                raise ValueError(f"duplicate sample, invalid time or wrong link count: {line}")
            samples[key] = int(elapsed)
    expected = {(d, m << 20, p, i) for d in DIRECTIONS for m in SIZES for p in PAGES for i in range(5)}
    if set(samples) != expected:
        raise ValueError(f"incomplete sweep or unexpected samples: {set(samples) ^ expected}")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=TOPOLOGY)
    parser.add_argument("log")
    parser.add_argument("--csv")
    args = parser.parse_args()
    links, gbps = TOPOLOGY[args.arch]
    peak = links * gbps / 8
    samples = read_samples(args.log, links)
    if args.csv:
        with open(args.csv, "w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["direction", "bytes", "page_bytes", "sample", "host_ns", "active_links"])
            for key, elapsed in sorted(samples.items()):
                writer.writerow([*key, elapsed, links])

    print(f"{args.arch}: {links} x {gbps} Gbit/s = {peak:g} GB/s, target {0.8*peak:g} GB/s")
    print("direction   MiB  page_B    GB/s    peak   >=80%")
    passed = True
    for d in DIRECTIONS:
        for mib in SIZES:
            for page in PAGES:
                size = mib << 20
                ns = median(samples[d, size, page, i] for i in range(5))
                rate = size / ns
                ok = rate >= 0.8 * peak
                print(f"{d:10} {mib:4} {page:7} {rate:7.2f} {rate/peak:7.2%}  {ok}")
                if mib == 256:
                    passed &= ok
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
