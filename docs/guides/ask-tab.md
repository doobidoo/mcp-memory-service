# Ask tab: questions answered from your memories

The dashboard can answer a question in one to three sentences and link each statement to the
memory it comes from. The language model runs in your browser. It is off by default: without the
installation below, the dashboard has no Ask tab.

## Install

```bash
memory ask-install
memory restart
```

`ask-install` downloads 81 files, 2.3 GB in total, into `ask-model` below the
[base directory](../mastery/configuration-guide.md#base-paths): the library
[WebLLM](https://github.com/mlc-ai/web-llm) and the model Qwen3 4B. Every file is pinned to a
fixed revision and a SHA-256. If the download stops, run the command again; it only fetches what
is missing. To remove the tab, delete the folder and restart.

After that the server needs no internet for this, and neither does the browser.

## Requirements

- A browser with WebGPU and about 3.5 GB of free graphics memory.
- The dashboard opened over HTTPS or as `localhost`. Browsers do not offer WebGPU on a plain
  `http://` address in the local network.
- Disk space in every browser that uses the tab: it keeps its own copy of the 2.3 GB.

## What happens with a question

1. The model turns the question into keywords and a period. The tab shows what it searched for.
2. The dashboard runs `POST /api/search` with your own sign-in, in the `default` store, as the
   Search tab does.
3. If something was found, the model writes the answer from those memories. `[2]` opens memory 2.

The tab is read-only and keeps no history. Questions and memories go to this server only. The
library runs in a worker that cannot read the dashboard's API key, and only that worker may run
WebAssembly.

## Limits

- **Answers can be wrong, also with a source.** A model of this size confuses who did what and
  overlooks matching notes. Check the linked memories.
- An overview of a busy day reads at most 20 memories, each shortened to 700 characters.
- The `ask-model` folder is served without sign-in, like the other static files. It holds no
  memories.
