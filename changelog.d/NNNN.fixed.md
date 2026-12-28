- **`BackupService.restore_backup()` restores databases in WAL mode (#NNNN, prygw).**
  It copied the backup over the database file and left the `-wal` file in place, so SQLite
  replayed the newer commits and the restore reported success without changing anything.
  The `.pre_restore` copy had the opposite problem and missed everything still in the
  `-wal` file. Both copies use SQLite's backup API now. A database too damaged to read is
  moved aside, and an unreadable backup file is refused instead of overwriting the database.
