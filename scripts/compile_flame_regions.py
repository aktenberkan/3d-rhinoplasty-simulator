"""Compile private, unverified FLAME ROI candidates without granting review approval."""

import argparse
import json
from pathlib import Path

import numpy as np

from ai.flame2023.asset_loader import load_asset, sha256_file
from ai.flame2023.provenance import code_provenance
from ai.flame2023.region_compiler import compile_candidates
from scripts.inspect_london_face_set import private_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--raw-weights", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = private_output(Path(args.output) / "regions.unverified.v2.json").parent
    arrays, asset = load_asset()
    mapping = json.loads(Path(args.mapping).read_text())
    if mapping.get("model_sha256") != asset["weights_sha256"]:
        raise ValueError("candidate mapping model hash mismatch")
    lm = {row["name"]: row["vertex_index"] for row in mapping["points"]}
    with np.load(args.raw_weights, allow_pickle=False) as archive:
        raw = {k: archive[k] for k in archive.files}
    masks, document = compile_candidates(arrays["v_template"], arrays["f"], raw, lm)
    weights = out / "weights.unverified.v2.npz"
    np.savez(weights, **dict(masks))
    document.update(
        code=code_provenance(),
        model_sha256=asset["weights_sha256"],
        weights_sha256=sha256_file(weights),
        source_mapping_sha256=sha256_file(args.mapping),
        source_raw_weights_sha256=sha256_file(args.raw_weights),
    )
    (out / "regions.unverified.v2.json").write_text(json.dumps(document, indent=2))
    print(
        json.dumps(
            {
                k: document[k]
                for k in (
                    "review_status",
                    "production_allowed",
                    "support_counts",
                    "local_mirror_faces_checked",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
