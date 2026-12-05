"""Inspect only the local hash-pinned numerical Open model. No model data is written."""

import argparse
import json

from ai.flame2023.asset_loader import load_asset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    args = parser.parse_args()
    _, report = load_asset(args.model)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
