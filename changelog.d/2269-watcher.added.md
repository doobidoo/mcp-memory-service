- **A reference job watcher under `examples/job-watcher` (#2269).**
  It watches one store for memories tagged `job`, claims a pending one with a
  conditional `memory_update`, runs a local command and writes the outcome back. A job
  can only name an action from a file on the worker's machine; it never supplies a
  command or arguments. The watcher refuses to start unless its token's scope is exactly
  `read:<store> write:<store>`, the hub rejects cross-store reads and anonymous writes,
  the store is not a shared one and the actions file is not writable by others. Before
  its first claim it checks that the hub does not ignore `if_metadata`. If the hub is
  briefly unreachable when a command ends, it keeps trying to record the result for about
  10 minutes, and it reads the job when it cannot tell whether an update was applied. An
  optional heartbeat stamps `job_last_seen` while a command runs. Standard library only.
