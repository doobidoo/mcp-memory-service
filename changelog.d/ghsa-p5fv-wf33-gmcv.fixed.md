- **On Milvus, deleting one memory could delete others (mbreitkreuz).** A memory hash was
  handed to pymilvus as an id, which puts it into the filter without escaping it. A hash
  with a crafted quote could add conditions of its own: a delete without a store could
  remove every memory, and a caller limited to one store could learn whether another store
  held a matching memory. Hashes are now escaped in every read and delete. Other storage
  backends are not affected.
