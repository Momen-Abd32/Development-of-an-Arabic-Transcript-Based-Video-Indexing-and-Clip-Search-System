# ViSpeR Arabic Video Dataset

ViSpeR is an Arabic audio-visual speech dataset. The published statistics list
approximately 1.06 million Arabic clips. The repository provides video-ID
lists and timestamped JSON annotations; original source MP4 files must be
downloaded separately and placed locally before importing.

## Important distinction

The ViSpeR preparation pipeline can crop mouth-region clips for visual speech
recognition. This project does **not** need that crop pipeline for archive
search. It indexes each annotation's Arabic \`label\` against the original
source video's \`start\` and \`end\` timestamps. This preserves the full
original video for playback and MP4 clip extraction.

The importer expects the raw metadata shape used by ViSpeR:

\`\`\`json
{
  "youtube_video_id": [
    {
      "start": 12.4,
      "end": 14.8,
      "label": "<ar>النص العربي هنا</ar>",
      "bboxs": [],
      "landmarks": []
    }
  ]
}
\`\`\`

Only \`start\`, \`end\`, and \`label\` are required by this project. The
timestamps are seconds in the original source video. Language wrapper
markers such as \`<ar>\` are removed before indexing.

## Local folder layout

Extract the Arabic metadata archive into:

\`\`\`text
data/external/visper/metadata/
  train.json
  ... other extracted JSON files

data/external/visper/videos/
  <video_id>.mp4
  ...
\`\`\`

The MP4 filenames must match the video IDs used as keys in the JSON metadata.
Do not put the ViSpeR model-training environment or its optional lip-cropping
dependencies into this project's requirements.

## Import a small sample

Start with three videos:

\`\`\`bash
python scripts/import_visper_sample.py --max-videos 3 --dry-run
python scripts/import_visper_sample.py --max-videos 3
\`\`\`

If the dry run reports missing videos, download the matching original MP4 files
and place them in \`data/external/visper/videos/\`, then repeat.

The importer stores each original MP4 under its SHA-256 media ID in
\`data/videos/\`, writes timestamped transcript JSON under
\`data/transcripts/\`, registers the source as a video, and indexes the Arabic
labels in the existing SQLite search database. It does not run Whisper.

## Dataset and rights notes

The Hugging Face dataset card currently declares **CC-BY-NC-2.0**. This is a
non-commercial license; review its attribution and non-commercial conditions
before using the dataset in a public or commercial deployment. The source
videos originate from YouTube. Download and reuse them only where permitted by
the original uploader, platform terms, and applicable law. Keep attribution
and source identifiers with any research/evaluation release.

## References

- ViSpeR code and instructions: https://github.com/YasserdahouML/visper
- ViSpeR metadata and video-ID lists: https://huggingface.co/datasets/tiiuae/visper
