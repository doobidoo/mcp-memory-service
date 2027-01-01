- **A delete in one store no longer blocks the same content in another store.** With the
  sync event log on, storing content that another store had deleted was refused, and the
  refusal named that delete. Only a delete made in the store you write to is refused now.
  Sync still marks the new memory as replacing the earlier delete, so all peers agree.
