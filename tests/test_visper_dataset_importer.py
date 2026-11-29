import json
from pathlib import Path

from src.database.database_manager import DatabaseManager
from src.media.media_catalog import MediaCatalog
from src.media.visper_dataset_importer import (
    VisperDatasetImporter,
    _segments_for_video,
)


def _write_visper_sample(root):
    metadata_dir = root / "metadata"
    video_dir = root / "videos"
    metadata_dir.mkdir()
    video_dir.mkdir()
    payload = {
        "sample-video-01": [
            {
                "start": 1.2,
                "end": 2.8,
                "label": "<ar>مرحبا بالعالم</ar>",
                "bboxs": [],
                "landmarks": [],
            },
            {
                "start": 3.0,
                "end": 4.25,
                "label": "هذا اختبار للبحث",
                "bboxs": [],
                "landmarks": [],
            },
        ]
    }
    (metadata_dir / "train.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    (video_dir / "sample-video-01.mp4").write_bytes(b"sample-video-bytes")
    return metadata_dir, video_dir


def test_maps_visper_labels_to_original_video_timestamps():
    segments = _segments_for_video(
        "sample-video-01",
        [
            {"start": 1.2, "end": 2.8, "label": "<ar>مرحبا بالعالم</ar>"},
            {"start": 3, "end": 4.25, "label": "هذا اختبار"},
        ],
    )
    assert [
        (item["start"], item["end"], item["text"])
        for item in segments
    ] == [
        (1.2, 2.8, "مرحبا بالعالم"),
        (3.0, 4.25, "هذا اختبار"),
    ]
    assert segments[0]["source_segment_id"] == "sample-video-01:00000"


def test_imports_video_and_indexes_supplied_transcript_without_whisper(tmp_path):
    metadata_dir, video_dir = _write_visper_sample(tmp_path)
    importer = VisperDatasetImporter(
        metadata_dir=str(metadata_dir),
        video_source_dir=str(video_dir),
        max_videos=1,
        video_archive_dir=str(tmp_path / "archive"),
        transcript_dir=str(tmp_path / "transcripts"),
        database_path=str(tmp_path / "database" / "videos.db"),
        catalog_path=str(tmp_path / "database" / "catalog.json"),
    )

    result = importer.import_dataset()
    assert result[0]["status"] == "imported"
    assert result[0]["segments"] == 2
    assert Path(result[0]["video_path"]).is_file()

    database = DatabaseManager(str(tmp_path / "database" / "videos.db"))
    try:
        rows = database.connection.execute(
            "SELECT start, end, original_text FROM segments WHERE video_id = ? ORDER BY start",
            (result[0]["media_id"],),
        ).fetchall()
        assert [tuple(row) for row in rows] == [
            (1.2, 2.8, "مرحبا بالعالم"),
            (3.0, 4.25, "هذا اختبار للبحث"),
        ]
    finally:
        database.close()

    catalog = MediaCatalog(str(tmp_path / "database" / "catalog.json"))
    record = catalog.get_by_id(result[0]["media_id"])
    assert record["media_type"] == "video"
    assert record["collection"] == "ViSpeR Arabic"
    assert record["status"] == "transcribed"


def test_dry_run_does_not_copy_or_register_media(tmp_path):
    metadata_dir, video_dir = _write_visper_sample(tmp_path)
    importer = VisperDatasetImporter(
        metadata_dir=str(metadata_dir),
        video_source_dir=str(video_dir),
        max_videos=1,
        video_archive_dir=str(tmp_path / "archive"),
        transcript_dir=str(tmp_path / "transcripts"),
        database_path=str(tmp_path / "database" / "videos.db"),
        catalog_path=str(tmp_path / "database" / "catalog.json"),
    )

    result = importer.import_dataset(dry_run=True)
    assert result[0]["status"] == "ready"
    assert not (tmp_path / "archive").exists()
    assert not (tmp_path / "database" / "catalog.json").exists()


def test_reports_missing_original_video(tmp_path):
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    (metadata_dir / "train.json").write_text(
        json.dumps({
            "video-not-downloaded": [
                {"start": 0, "end": 1, "label": "نص عربي"}
            ]
        }),
        encoding="utf-8",
    )
    importer = VisperDatasetImporter(
        metadata_dir=str(metadata_dir),
        video_source_dir=str(tmp_path / "videos"),
        max_videos=1,
        video_archive_dir=str(tmp_path / "archive"),
        transcript_dir=str(tmp_path / "transcripts"),
        database_path=str(tmp_path / "database" / "videos.db"),
        catalog_path=str(tmp_path / "database" / "catalog.json"),
    )
    result = importer.import_dataset()
    assert result[0]["status"] == "missing_video"
