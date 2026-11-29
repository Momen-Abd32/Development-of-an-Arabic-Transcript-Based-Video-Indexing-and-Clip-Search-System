"""Import a small ViSpeR Arabic video/transcript sample into the archive."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.media.visper_dataset_importer import VisperDatasetImporter


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Import a small ViSpeR Arabic sample. Place extracted metadata JSON "
            "files and their matching original MP4 videos in separate folders first."
        )
    )
    parser.add_argument(
        "--metadata-dir",
        default="data/external/visper/metadata",
        help="Directory containing extracted ViSpeR JSON metadata files.",
    )
    parser.add_argument(
        "--video-dir",
        default="data/external/visper/videos",
        help="Directory containing original MP4 files named <video_id>.mp4.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=3,
        help="Maximum number of videos to import (default: 3).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.max_videos < 1:
        parser.error("--max-videos must be at least 1")

    importer = VisperDatasetImporter(
        metadata_dir=args.metadata_dir,
        video_source_dir=args.video_dir,
        max_videos=args.max_videos,
    )
    results = importer.import_dataset(dry_run=args.dry_run)

    imported = 0
    failed = 0
    for item in results:
        status = item["status"].upper()
        print(
            f"[{status}] {item['video_id']} — "
            f"{item.get('segments', 0)} transcript segments"
        )
        if item.get("video_path"):
            print(f"  Video: {item['video_path']}")
        if item.get("error"):
            print(f"  Error: {item['error']}")
        imported += item["status"] == "imported"
        failed += item["status"] in {"failed", "invalid_video_id", "missing_video"}

    if args.dry_run:
        print(f"\nDry run: {len(results) - failed} ready, {failed} unavailable.")
        return 0 if failed == 0 else 1

    print(f"\nImported: {imported} / {len(results)} videos")
    return 0 if failed == 0 and imported == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
