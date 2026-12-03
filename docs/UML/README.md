# UML Diagrams — Arabic Media Archiving and Search System

**Source branch:** `feature/sqlite-vector-retrieval-backend`  
**Documentation branch:** `docs/uml-diagrams`

These diagrams describe the implementation visible in the repository, especially `app.py` and the classes under `src/media`, `src/transcription`, `src/indexing`, `src/search`, `src/clips`, and `src/security`.

> **Scope note:** These are high-level design diagrams, not an exhaustive inventory of every class or UI action. Authentication is configurable; the role actors below apply when authentication is enabled. Some class operations are intentionally omitted where the diagram focuses on responsibilities rather than every method signature.

## 1. Use Case Diagram

The system supports three configured roles when authentication is enabled:
- **Administrator:** all listed archive features, including user management.
- **Editor:** media processing and archive-management features, but not user management.
- **Search-only:** search, visual search, archive Q&A, and dashboard access.

```mermaid
flowchart LR
    Admin["Administrator"]
    Editor["Editor"]
    Searcher["Search-only User"]

    subgraph System["Arabic Media Archiving and Search System"]
        U1(["Import Video / Audio"])
        U2(["Process Media Batch"])
        U3(["Transcribe Speech"])
        U4(["Review / Edit Transcript"])
        U5(["Search Transcript"])
        U6(["Visual / Cross-modal Search"])
        U7(["Ask Archive Questions"])
        U8(["Create and Export Clips"])
        U9(["Manage Archive and Notes"])
        U10(["Manage Processing Queue"])
        U11(["View Dashboard and Audit Log"])
        U12(["Manage Users and Roles"])
        U13(["Evaluate Search"])
    end

    Admin --> U1
    Admin --> U2
    Admin --> U3
    Admin --> U4
    Admin --> U5
    Admin --> U6
    Admin --> U7
    Admin --> U8
    Admin --> U9
    Admin --> U10
    Admin --> U11
    Admin --> U12
    Admin --> U13

    Editor --> U1
    Editor --> U2
    Editor --> U3
    Editor --> U4
    Editor --> U5
    Editor --> U6
    Editor --> U7
    Editor --> U8
    Editor --> U9
    Editor --> U10
    Editor --> U11
    Editor --> U13

    Searcher --> U5
    Searcher --> U6
    Searcher --> U7
    Searcher --> U11
```

## 2. Class Diagram

The diagram highlights core processing, indexing, retrieval, clip, catalog, queue, and security components. Arrows indicate dependency/usage relationships, not inheritance.

```mermaid
classDiagram
    class MediaBatchProcessor {
        +process_directory()
        +_calculate_sha256()
        +_store_source()
        +_index()
    }
    class AudioExtractor {
        +prepare(media_path, output_path)$
        +extract(video_path, output_path)$
    }
    class FasterWhisperEngine
    class TranscriptManager {
        +save(segments, output_path)$
        +load(input_path)$
        +_validate_segments(segments)$
    }
    class TranscriptIndexer {
        +index_segments(video_id, segments)
        +close()
    }
    class ArabicTextProcessor {
        +normalize(text)$
    }
    class DatabaseManager {
        +connection
        +close()
    }
    class SearchEngine {
        +exact_search()
        +fuzzy_search()
        +list_metadata_values()
    }
    class SemanticSearchIndex
    class CrossModalSearch {
        +search_text()
        +search_image()
    }
    class KeyframeSearchIndex {
        +search_text()
        +search_image()
    }
    class ClipManager {
        +create_clip()
        +create_audio_clip()
    }
    class ClipMetadata {
        +save_clip()
        +load()
    }
    class MediaCatalog
    class ProcessingQueue
    class AuthManager {
        +authenticate()
        +create_user()
        +update_user()
    }
    class AuditLog {
        +record()
    }

    MediaBatchProcessor --> AudioExtractor : prepares audio
    MediaBatchProcessor --> FasterWhisperEngine : transcribes
    MediaBatchProcessor --> TranscriptManager : saves transcript
    MediaBatchProcessor --> TranscriptIndexer : indexes segments
    MediaBatchProcessor --> MediaCatalog : tracks media

    TranscriptIndexer --> DatabaseManager : persists segments
    TranscriptIndexer --> ArabicTextProcessor : normalizes text

    SearchEngine --> DatabaseManager : queries SQLite / FTS5
    SearchEngine --> ArabicTextProcessor : normalizes query
    SearchEngine --> SemanticSearchIndex : semantic retrieval

    CrossModalSearch --> SearchEngine : transcript results
    CrossModalSearch --> KeyframeSearchIndex : visual results

    ClipManager --> ClipMetadata : stores clip metadata
    ProcessingQueue --> AuditLog : records events
    AuthManager --> AuditLog : records account events
    MediaCatalog --> AuditLog : records catalog events
```

## 3. Sequence Diagram — Transcript Search

This sequence shows the exact transcript-search path: the query is normalized, safely quoted for FTS5, filtered, ranked with BM25, and returned with segment timestamps. Fuzzy and semantic retrieval are additional capabilities and are not represented as mandatory steps in this exact-search sequence.

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant SE as SearchEngine
    participant NLP as ArabicTextProcessor
    participant DB as DatabaseManager / SQLite
    participant FTS as SQLite FTS5

    User->>UI: Enter Arabic query and search filters
    UI->>SE: exact_search(query, limit, filters)
    SE->>NLP: normalize(query)
    NLP-->>SE: normalized query
    SE->>SE: Validate limit and query
    SE->>DB: Execute parameterized search
    DB->>FTS: MATCH normalized query
    FTS-->>DB: Matching segment rows
    DB->>DB: Apply media, speaker and metadata filters
    DB->>DB: Order by BM25 score and apply limit
    DB-->>SE: Ranked segments with timestamps
    SE-->>UI: Search result list
    UI-->>User: Display matching transcript and timestamp
    User->>UI: Select a result
    UI-->>User: Open / preview media at the selected time
```

## 4. Activity Diagram — Media Ingestion and Indexing

The flow reflects the batch processor and its collaborators. Audio normalization is performed through FFmpeg; Faster-Whisper produces transcript segments; the transcript manager validates and saves them; the indexer normalizes Arabic text and writes segment records to SQLite, where the FTS index supports retrieval.

```mermaid
flowchart TD
    A([Start]) --> B["Select / upload video or audio"]
    B --> C["Validate supported extension and upload size"]
    C --> D{"Input valid?"}
    D -- No --> E["Show validation error"]
    E --> Z([End])
    D -- Yes --> F["Calculate SHA-256 and check media identity"]
    F --> G["Store verified source media"]
    G --> H["Prepare audio with FFmpeg"]
    H --> I["Convert to mono, 16 kHz WAV"]
    I --> J["Transcribe with Faster-Whisper"]
    J --> K["Validate transcript segments and timestamps"]
    K --> L["Save transcript JSON"]
    L --> M["Normalize Arabic text"]
    M --> N["Index segments in SQLite"]
    N --> O["Update / synchronize searchable FTS index"]
    O --> P["Update media catalog status"]
    P --> Q["Media is available for search"]
    Q --> Z
```

## Implementation notes

- **UI:** Streamlit (`app.py`).
- **Speech-to-text:** Faster-Whisper, with audio preparation through FFmpeg.
- **Transcript persistence:** JSON via `TranscriptManager`.
- **Text indexing and retrieval:** SQLite, FTS5, BM25, Arabic normalization, RapidFuzz, and optional semantic retrieval.
- **Visual retrieval:** keyframe index and cross-modal search components.
- **Clip handling:** `ClipManager` and `ClipMetadata`.
- **Security:** configurable local authentication in `AuthManager`, with administrator, editor, and search-only roles in `src/security/permissions.py`.
- **Operational support:** persistent processing queue, media catalog, and audit log.

## Suggested report caption

**Figure X.** UML and workflow diagrams of the Arabic transcript-based media indexing and clip-search system. The diagrams summarize user roles, core software components, transcript-search interactions, and the media ingestion/indexing workflow.
