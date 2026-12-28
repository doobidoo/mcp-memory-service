# memory-ingest

Ingest a document file into the MCP Memory Service database.

## Usage

```
claude /memory-ingest <file_path> [--tags TAG1,TAG2] [--chunk-size SIZE] [--chunk-overlap OVERLAP] [--memory-type TYPE]
```

## Parameters

- `file_path`: Path to the document file to ingest (required)
- `--tags`: Comma-separated list of tags to apply to all memories created from this document
- `--chunk-size`: Target size for text chunks in characters (default: 1000)
- `--chunk-overlap`: Characters to overlap between chunks (default: 200)
- `--memory-type`: Type label for created memories (default: "document")

## Supported Formats

- PDF files (.pdf)
- Text files (.txt, .md, .csv)
- JSON files (.json)
- Office files (.docx, .doc, .pptx, .xlsx), if `semtools` is installed on the server

## Implementation

I'll upload the document to the HTTP API of your MCP Memory Service. The server address is `$MEMORY_URL`, or `http://127.0.0.1:8000` if that is not set. I send `$MCP_API_KEY` in the `X-API-Key` header when it is set, and use curl's `-k` flag only for a self-signed certificate.

```bash
URL="${MEMORY_URL:-http://127.0.0.1:8000}"
curl -sf "$URL/api/health" || echo "No memory server at $URL"

# Leave out chunk_size and chunk_overlap to use the server's defaults
curl -s -X POST "$URL/api/documents/upload" \
  -H "X-API-Key: $MCP_API_KEY" \
  -F "file=@$FILE_PATH" \
  --form-string "tags=$TAGS" \
  -F "chunk_size=$CHUNK_SIZE" \
  -F "chunk_overlap=$CHUNK_OVERLAP" \
  --form-string "memory_type=$MEMORY_TYPE"
```

The server processes the document in the background. I'll follow it with the `upload_id` from the response until its status is `completed` or `failed`:

```bash
curl -s -H "X-API-Key: $MCP_API_KEY" "$URL/api/documents/status/$UPLOAD_ID"
```

## Examples

```
# Ingest a PDF with tags
claude /memory-ingest manual.pdf --tags documentation,reference

# Ingest a markdown file with custom chunking
claude /memory-ingest README.md --chunk-size 1500 --chunk-overlap 300 --tags project,readme

# Ingest a document as reference material
claude /memory-ingest api-docs.json --tags api,reference --memory-type reference
```

## Actual Execution Steps

When you run this command, I will:

1. **Validate the file exists** and check if it's a supported format
2. **Check that the server answers**
3. **Upload the file** using the documents API endpoint with your specified parameters
4. **Monitor progress** and show real-time updates
5. **Report results** including chunks created and any errors

The document will be automatically parsed, chunked, and stored as searchable memories in your MCP Memory Service database.

## Notes

- The document will be automatically parsed and chunked for optimal retrieval
- Each chunk becomes a separate memory entry with semantic embeddings
- Progress will be displayed during ingestion
- Failed chunks will be reported but won't stop the overall process
