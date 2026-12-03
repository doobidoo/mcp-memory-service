-- Rollback 024: drop the forward window columns (#1506 part 2). Needs SQLite 3.35+.
-- The runner tracks applied migrations in migration_registry, so the deregistration
-- below is REQUIRED: if 024 stays registered, the next upgrade skips it, the columns
-- stay missing, and every forward fails in _begin. Run the whole file.
DELETE FROM migration_registry WHERE version = 24;
UPDATE metadata SET value = '23' WHERE key = 'schema_version';
ALTER TABLE secondary_forwarded DROP COLUMN acked;
ALTER TABLE secondary_forwarded DROP COLUMN started_at;
