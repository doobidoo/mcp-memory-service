"""Run inside the SQLite Docker image with the MiniLM model cached or accessible."""

import asyncio
from tempfile import TemporaryDirectory

import tokenizers

from mcp_memory_service.embeddings.onnx_embeddings import ONNXEmbeddingModel
from mcp_memory_service.models.memory import Memory
from mcp_memory_service.storage.sqlite_vec import SqliteVecMemoryStorage
from mcp_memory_service.utils.hashing import generate_content_hash


async def main() -> None:
    """Verify real ONNX storage and retrieval without relying on exact matches."""
    with TemporaryDirectory() as directory:
        storage = SqliteVecMemoryStorage(db_path=f"{directory}/smoke.db")
        await storage.initialize()
        try:
            assert isinstance(storage.embedding_model, ONNXEmbeddingModel)
            target = "The kitten is sleeping on the sofa."
            for text in ("The stock market fell sharply today.", target):
                memory = Memory(content=text, content_hash=generate_content_hash(text))
                ok, message = await storage.store(memory)
                assert ok, message
            results = await storage.retrieve("A cat rests on a couch", n_results=1)
            assert results and results[0].memory.content == target
            print(f"tokenizers {tokenizers.__version__}: ONNX store and retrieval OK")
        finally:
            await storage.close()


if __name__ == "__main__":
    asyncio.run(main())
