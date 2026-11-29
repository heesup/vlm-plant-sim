#!/usr/bin/env python3
"""Delete all erroneous *_rad.jpeg files from the HuggingFace dataset repo.

Background
----------
The renderer was mistakenly renaming canonical radiometric JPEG outputs to
``*_0000_rad.jpeg``.  All such files are either:
  - Black-and-white artifacts from a mis-applied colour pipeline, or
  - Duplicates of the canonical ``*_0000.jpeg`` images.

This script lists every file under ``data/synthetic/`` in the remote repo whose
name ends with ``_rad.jpeg`` or ``_rad.jpg`` and deletes them in a single
commit per batch.

Usage
-----
    python huggingface/purge_rad_jpegs_from_hf.py [--dry-run] [--repo-id REPO_ID]

Environment
-----------
    Requires HUGGING_FACE_HUB_TOKEN (or ``huggingface-cli login``) to be set.
"""
from __future__ import annotations

import argparse

from huggingface_hub import HfApi, CommitOperationDelete


REPO_ID_DEFAULT = "heesup/vlm-plant-sim"
REPO_TYPE = "dataset"
FOLDER_PREFIX = "data/synthetic/"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-id", default=REPO_ID_DEFAULT)
    p.add_argument("--revision", default="main")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be deleted, but do not delete them.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of files to delete per HF commit (default: 100).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    api = HfApi()

    print(f"Listing files in {args.repo_id}/{FOLDER_PREFIX} ...")
    all_files = list(api.list_repo_files(
        repo_id=args.repo_id,
        repo_type=REPO_TYPE,
        revision=args.revision,
    ))

    rad_files = [
        f for f in all_files
        if f.startswith(FOLDER_PREFIX)
        and (f.endswith("_rad.jpeg") or f.endswith("_rad.jpg"))
    ]

    if not rad_files:
        print("No *_rad.jpeg files found — nothing to delete.")
        return

    print(f"Found {len(rad_files)} *_rad.jpeg files to purge:")
    for f in rad_files[:20]:
        print(f"  {f}")
    if len(rad_files) > 20:
        print(f"  ... and {len(rad_files) - 20} more")

    if args.dry_run:
        print("\n[DRY RUN] No files were deleted.")
        return

    # Delete in batches to avoid oversized commits
    batches = [rad_files[i:i + args.batch_size] for i in range(0, len(rad_files), args.batch_size)]
    total_deleted = 0

    for batch_idx, batch in enumerate(batches, start=1):
        print(f"\nDeleting batch {batch_idx}/{len(batches)} ({len(batch)} files) ...")
        ops = [CommitOperationDelete(path_in_repo=f) for f in batch]
        commit = api.create_commit(
            repo_id=args.repo_id,
            repo_type=REPO_TYPE,
            operations=ops,
            commit_message=f"chore: purge erroneous _rad.jpeg files (batch {batch_idx}/{len(batches)})",
            revision=args.revision,
        )
        total_deleted += len(batch)
        print(f"  Committed: {commit.commit_url}")

    print(f"\nDone. Deleted {total_deleted} *_rad.jpeg files from {args.repo_id}.")


if __name__ == "__main__":
    main()
