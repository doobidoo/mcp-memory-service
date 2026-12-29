# SecondBrain Pro on iPhone and iPad

[SecondBrain Pro](https://apps.apple.com/app/id6757423935) can save and search
memories on your own MCP Memory Service starting with version 2.1.0. This mode
requires the app's one-time Premium upgrade. For a simple share-sheet action
without the app, see the [iOS Shortcut](ios-shortcut.md).

[Copy a setup prompt for your AI agent](https://secondbrain-pro.netlify.app/memory-service.html#prompts)
in English or German. Choose an existing server, a new installation, an MCP
client or a connection test. Keep keys and personal notes out of the chat.

## Prepare the service

1. Identify the instance and store your tools use. For a new server, use the
   [setup guide](../setup-guide.md). Configure persistent storage and provide a
   strong `MCP_API_KEY` through a protected environment before running
   `memory launch`. Check the listener with `memory info`. A stdio connection
   alone gives the phone no HTTP endpoint.
2. Confirm that an anonymous `GET /api/types` is denied. With the key in the
   Bearer authorization header, expect HTTP 200 and a JSON array of strings.
   Stop if the server allows anonymous access.
3. Use a private HTTPS address with a certificate the phone trusts. For a
   loopback HTTP listener on port 8000, connect both devices to your tailnet,
   enable HTTPS certificates and check existing routes with `tailscale serve status`.
   If the route is free, run `tailscale serve --bg http://127.0.0.1:8000` on
   the server. See [Tailscale Serve](https://tailscale.com/docs/reference/tailscale-cli/serve).
   Check tailnet access rules and repeat both API checks over HTTPS.

## Connect the app

Finish pending uploads and save your old credentials before switching remote
backends. Changing remote modes clears the previous credentials.

1. Open **Profile → Storage Backend → Change Storage Mode**.
2. Choose **MCP Memory Service → Continue to API Setup**.
3. Enter the key on the device and use your HTTPS base URL, for example
   `https://memory.example-tailnet.ts.net`. Omit `/api` and `/mcp`.
4. Tap **Save & Validate**. The app reads `/api/types` and can use
   `/api/ontology` when available.

The app uses REST. Notes, tags, metadata and search queries go to your server.
Deleting a synced memory can remove it from the shared store. Review the
[app's data handling](https://secondbrain-pro.netlify.app/privacy.html) and
your AI client's data settings.

## Check capture and search

Save an invented phrase with a random number in the app. Wait for sync, find
it in **Recall** and confirm the exact note in the service dashboard. Offline
captures can remain queued. Similar content may be treated as a duplicate.

For an agent, configure the same instance and store. A compatible client with
private network access can use [Remote MCP](../remote-mcp-setup.md) at
`/mcp` with supported authentication. Check the phrase through that client too.
Starting a separate local server can point the client at a different database.

| Symptom | Check |
| --- | --- |
| Timeout or TLS warning | Private network, DNS, port and certificate trust on the phone |
| 401 or 403 with a key | Key, permissions and forwarding of the Authorization header |
| 404 or HTML during validation | Base URL and proxy route for `GET /api/types` |
| Validation succeeds but the note is missing | Pending uploads, `POST /api/memories`, `POST /api/search` and the selected store |
