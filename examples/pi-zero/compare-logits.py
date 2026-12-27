#!/usr/bin/env python3
"""Compare FlashZero float32 verification outputs on the machine that wrote them."""

import argparse
import math
from array import array
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--vocab-size", type=int, default=128000)
    args = parser.parse_args()
    if args.vocab_size < 1:
        parser.error("--vocab-size must be positive")

    try:
        serial = array("f", args.serial.read_bytes())
        batch = array("f", args.batch.read_bytes())
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if not serial or len(serial) != len(batch) or len(serial) % args.vocab_size:
        parser.error("expected equally sized files with complete vocabulary rows")
    if not all(map(math.isfinite, serial)) or not all(map(math.isfinite, batch)):
        parser.error("expected finite logits in both files")

    matches = True
    for start in range(0, len(serial), args.vocab_size):
        end = start + args.vocab_size
        left = serial[start:end]
        right = batch[start:end]
        serial_token = left.index(max(left))
        batch_token = right.index(max(right))
        delta = max(abs(a - b) for a, b in zip(left, right))
        print(f"position {start // args.vocab_size + 1}: "
              f"serial={serial_token} batch={batch_token} max_abs_diff={delta:.8g}")
        matches &= serial_token == batch_token
    return 0 if matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
