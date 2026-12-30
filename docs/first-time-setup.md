# First run

Start with the [setup guide](setup-guide.md) to install the service and
choose how your client connects.

## Model downloads

With local embeddings, the first search or server startup can take longer
while the service downloads the model. A later run can reuse the files
when it uses the same model and cache directory.

- A message about a missing snapshots directory can mean the cache is empty.
  If a download follows, let it finish.
- A `TRANSFORMERS_CACHE` deprecation warning alone does not mean startup failed.
- If the download stops, check network and proxy access from the machine
  running the service. For permission errors, check the
  [data directory](mastery/troubleshooting.md#file-permission-or-path-errors)
  and [model cache settings](mastery/configuration-guide.md#embedding-model)
  as the user running the server.

## Check the connection

For stdio, reconnect the MCP client and check that it lists the memory tools.
For the HTTP server, run the following against your configured address.
The example uses the default local port.

```bash
curl --fail http://127.0.0.1:8000/api/health
```

Look for `"status": "healthy"` in the response. If the server exits, check
the startup log for the first error.

## If installation fails

- [pip cannot install sqlite-vec](troubleshooting/general.md#python-313-sqlite-vec-issues)
- [Python cannot load the SQLite extension](troubleshooting/general.md#macos-sqlite-extension-issues)
- [Other startup or client errors](troubleshooting/general.md)
