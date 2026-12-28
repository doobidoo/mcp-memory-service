# memory-ingest-dir

Batch ingest all supported documents from a directory into the MCP Memory Service database.

## Usage

```
claude /memory-ingest-dir <directory_path> [--tags TAG1,TAG2] [--recursive] [--file-extensions EXT1,EXT2] [--chunk-size SIZE] [--chunk-overlap SIZE] [--max-files COUNT]
```

## Parameters

- `directory_path`: Path to the directory containing documents to ingest (required)
- `--tags`: Comma-separated list of tags to apply to all memories created
- `--recursive`: Process subdirectories recursively (default: true)
- `--file-extensions`: Comma-separated list of file extensions to process (default: pdf,txt,md,json)
- `--chunk-size`: Target size for text chunks in characters (default: 1000)
- `--chunk-overlap`: Characters to overlap between chunks (default: 200)
- `--max-files`: Maximum number of files to process (default: 100)

## Supported Formats

- PDF files (.pdf)
- Text files (.txt, .md, .csv)
- JSON files (.json)
- Office files (.docx, .doc, .pptx, .xlsx), if `semtools` is installed on the server

## Implementation

I'll upload the files one by one to the HTTP API of your MCP Memory Service. The server address is `$MEMORY_URL`, or `http://127.0.0.1:8000` if that is not set. I send `$MCP_API_KEY` in the `X-API-Key` header when it is set, and use curl's `-k` flag only for a self-signed certificate.

```bash
URL="${MEMORY_URL:-http://127.0.0.1:8000}"
curl -sf "$URL/api/health" || echo "No memory server at $URL"

# One -iname per extension; leave out chunk_size and chunk_overlap for the defaults
find "$DIRECTORY_PATH" -type f \( -iname "*.pdf" -o -iname "*.txt" -o -iname "*.md" -o -iname "*.json" \) |
  head -n "$MAX_FILES" |
  while IFS= read -r file; do
    echo "Uploading: $file"
    curl -s -X POST "$URL/api/documents/upload" \
      -H "X-API-Key: $MCP_API_KEY" \
      -F "file=@$file" \
      --form-string "tags=$TAGS" \
      -F "chunk_size=$CHUNK_SIZE" \
      -F "chunk_overlap=$CHUNK_OVERLAP" \
      -F "memory_type=document"
    echo
  done
```

The server processes the documents in the background. I'll follow each one with the `upload_id` from its response: `GET /api/documents/status/{upload_id}`.

## Examples

```
# Ingest all PDFs from a directory
claude /memory-ingest-dir ./docs --file-extensions pdf --tags documentation

# Recursively ingest from knowledge base
claude /memory-ingest-dir ./knowledge-base --recursive --tags knowledge,reference

# Limit processing to specific formats
claude /memory-ingest-dir ./articles --file-extensions md,txt --max-files 50 --tags articles
```

## Actual Execution Steps

When you run this command, I will:

1. **Scan the directory** for files with the given extensions (default: PDF, TXT, MD, JSON)
2. **Apply filtering** based on file extensions and max files limit
3. **Validate the service** is running and accessible
4. **Upload the files one by one** using the documents API endpoint
5. **Monitor progress** for each file and show real-time updates
6. **Report results** including total chunks created and any errors

All documents will be processed with consistent tagging and chunking parameters.

## Notes

- Progress is displayed with file counts and chunk statistics
- Each document gets processed independently - failures in one don't stop others
- Large directories may take time - consider using --max-files for testing
