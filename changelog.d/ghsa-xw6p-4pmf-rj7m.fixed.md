- **`POST /api/harvest` no longer returns the server's directory path.** A request for a
  project that does not exist answered with the absolute path, which includes the home
  directory of the user running the server.
