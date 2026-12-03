"""Import ViSpeR Arabic video annotations into the searchable media archive.

ViSpeR metadata maps each source video ID to timestamped clips containing
Arabic labels. The importer indexes those labels against the original MP4
source, preserving the original video so search results can be previewed and
exported as normal MP4 clips. It does not run Whisper or crop mouth-only video.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

from src.indexing.indexer import TranscriptIndexer
from src.media.media_catalog import MediaCatalog
from src.transcription.transcript_manager import TranscriptManager


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_verified(source: Path, destination: Path, digest: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and _sha256(destination) == digest:
        return
    if source.resolve() == destination.resolve():
        return

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copy2(source, temporary)
        if _sha256(temporary) != digest:
            raise RuntimeError(f"SHA-256 mismatch while copying {source}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _clean_label(value: object) -> str:
    if not isinstance(value, str):
        return ""
    # ViSpeR labels can include the language marker used during preparation.
    return re.sub(r"</?ar>", "", value, flags=re.IGNORECASE).strip()


def _read_metadata(metadata_dir: Path) -> dict[str, list[dict]]:
    if not metadata_dir.is_dir():
        raise FileNotFoundError(f"ViSpeR metadata directory not found: {metadata_dir}")

    metadata: dict[str, list[dict]] = {}
    json_files = sorted(metadata_dir.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No ViSpeR JSON metadata files found in {metadata_dir}")

    for json_path in json_files:
        with json_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        if not isinstance(payload, dict):
            raise ValueError(f"ViSpeR metadata must be a JSON object: {json_path}")
        for video_id, clips in payload.items():
            if not isinstance(video_id, str) or not video_id.strip():
                continue
            if not isinstance(clips, list):
                raise ValueError(f"Expected a clip list for ViSpeR video {video_id!r}")
            if video_id in metadata and metadata[video_id] != clips:
                raise ValueError(f"Conflicting metadata for ViSpeR video {video_id!r}")
            metadata[video_id] = clips

    return metadata


def _segments_for_video(video_id: str, clips: list[dict]) -> list[dict]:
    segments = []
    for index, clip in enumerate(clips):
        if not isinstance(clip, dict):
            raise ValueError(f"Invalid clip metadata for video {video_id!r}")
        text = _clean_label(clip.get("label"))
        if not text:
            continue
        try:
            start = float(clip["start"])
            end = float(clip["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Missing or invalid start/end for ViSpeR video {video_id!r}, clip {index}"
            ) from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(
                f"Invalid timestamp range {start}-{end} for video {video_id!r}, clip {index}"
            )
        segments.append({
            "start": start,
            "end": end,
            "text": text,
            "speaker": None,
            "source_segment_id": f"{video_id}:{index:05d}",
            "segment_length": end - start,
        })

    segments.sort(key=lambda item: (item["start"], item["end"]))
    if not segments:
        raise ValueError(f"No usable Arabic transcript labels for ViSpeR video {video_id!r}")
    return segments


class VisperDatasetImporter:
    """Import a bounded sample of ViSpeR Arabic video/transcript pairs."""

    def __init__(
        self,
        metadata_dir: str = "data/external/visper/metadata",
        video_source_dir: str = "data/external/visper/videos",
        max_videos: int | None = 3,
        video_archive_dir: str = "data/videos",
        transcript_dir: str = "data/transcripts",
        database_path: str = "data/database/videos.db",
        catalog_path: str = "data/database/media_catalog.json",
    ):
        if max_videos is not None and max_videos < 1:
            raise ValueError("max_videos must be at least 1 or None")
        self.metadata_dir = Path(metadata_dir)
        self.video_source_dir = Path(video_source_dir)
        self.max_videos = max_videos
        self.video_archive_dir = Path(video_archive_dir)
        self.transcript_dir = Path(transcript_dir)
        self.database_path = database_path
        self.catalog = MediaCatalog(catalog_path)

    def import_dataset(self, dry_run: bool = False) -> list[dict]:
        metadata = _read_metadata(self.metadata_dir)
        selected = [
            (video_id, clips)
            for video_id, clips in metadata.items()
            if clips
        ]
        if self.max_videos is not None:
            selected = selected[:self.max_videos]
        if not selected:
            raise ValueError(f"No ViSpeR Arabic video entries found in {self.metadata_dir}")

        results = []
        for video_id, clips in selected:
            if Path(video_id).name != video_id or video_id in {".", ".."}:
                results.append({
                    "video_id": video_id,
                    "status": "invalid_video_id",
                    "segments": 0,
                })
                continue

            source = self.video_source_dir / f"{video_id}.mp4"
            if not source.is_file():
                results.append({
                    "video_id": video_id,
                    "status": "missing_video",
                    "segments": len(clips),
                })
                continue

            try:
                segments = _segments_for_video(video_id, clips)
                digest = _sha256(source)
                destination = self.video_archive_dir / f"{digest}.mp4"
                transcript_path = self.transcript_dir / f"{digest}.json"

                if dry_run:
                    results.append({
                        "video_id": video_id,
                        "status": "ready",
                        "segments": len(segments),
                        "video_bytes": source.stat().st_size,
                    })
                    continue

                registered = False
                try:
                    _copy_verified(source, destination, digest)
                    self.catalog.register_media(
                        media_id=digest,
                        media_type="video",
                        source_name=f"ViSpeR/Arabic/{video_id}.mp4",
                        stored_path=str(destination),
                        status="processing",
                    )
                    registered = True

                    TranscriptManager.save(segments, str(transcript_path))
                    indexer = TranscriptIndexer(self.database_path)
                    try:
                        indexed = indexer.index_segments(digest, segments)
                    finally:
                        indexer.close()

                    self.catalog.update_status(digest, "transcribed")
                    self.catalog.update_archive_metadata(
                        digest,
                        collection="ViSpeR Arabic",
                        tags=["ViSpeR", "Arabic", "Visual Speech Recognition"],
                    )
                    results.append({
                        "video_id": video_id,
                        "media_id": digest,
                        "status": "imported",
                        "segments": indexed,
                        "video_path": str(destination),
                        "transcript_path": str(transcript_path),
                    })
                except Exception as exc:
                    if registered:
                        try:
                            self.catalog.update_status(digest, "failed", str(exc))
                        except Exception:
                            pass
                    raise
            except Exception as exc:
                results.append({
                    "video_id": video_id,
                    "status": "failed",
                    "error": str(exc),
                })

        return results
