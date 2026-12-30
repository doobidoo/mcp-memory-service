# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Memory export functionality for database synchronization.
"""

import json
import os
import platform
import shutil
import tempfile
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from ..compat import _sanitize_log_value
from ..models.memory import Memory
from ..storage.base import MemoryStorage
from ..storage.read_policy import strict_reads

logger = logging.getLogger(__name__)


class MemoryExporter:
    """
    Exports memories from a storage backend to JSON format.
    
    Preserves all metadata, timestamps, and adds source tracking for
    multi-machine synchronization workflows.
    """
    
    def __init__(self, storage: MemoryStorage):
        """
        Initialize the exporter.
        
        Args:
            storage: The memory storage backend to export from
        """
        self.storage = storage
        self.machine_name = self._get_machine_name()
    
    def _get_machine_name(self) -> str:
        """Get a unique machine identifier."""
        # Try various methods to get a unique machine name
        machine_name = (
            os.environ.get('COMPUTERNAME') or  # Windows
            os.environ.get('HOSTNAME') or      # Linux/macOS
            platform.node() or                # Platform module
            'unknown-machine'
        )
        return machine_name.lower().replace(' ', '-')
    
    async def export_to_json(
        self, 
        output_file: Path,
        include_embeddings: bool = False,
        filter_tags: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Export all memories to JSON format.
        
        Args:
            output_file: Path to write the JSON export
            include_embeddings: Whether to include embedding vectors (large)
            filter_tags: Only export memories with these tags (optional)
            
        Returns:
            Export metadata dictionary with statistics
        """
        logger.info("Starting memory export to %s", _sanitize_log_value(output_file))
        
        # Get all memories from storage
        with strict_reads():
            all_memories = await self._get_filtered_memories(filter_tags)
        
        # Create export metadata
        export_metadata = {
            "source_machine": self.machine_name,
            "export_timestamp": datetime.now().isoformat(),
            "total_memories": len(all_memories),
            "database_path": str(self.storage.db_path) if hasattr(self.storage, 'db_path') else 'unknown',
            "platform": platform.system(),
            "python_version": platform.python_version(),
            "include_embeddings": include_embeddings,
            "filter_tags": filter_tags,
            "stores": sorted({store for store, _ in all_memories}),
            "exporter_version": "5.0.1"
        }
        
        # Convert memories to exportable format
        exported_memories = []
        for store, memory in all_memories:
            memory_dict = await self._memory_to_dict(memory, include_embeddings, store)
            exported_memories.append(memory_dict)
        
        # Create final export structure
        export_data = {
            "export_metadata": export_metadata,
            "memories": exported_memories
        }
        
        # Publish only after the temporary file has been written and closed.
        target = output_file.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_file = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        )
        temp_path = Path(temp_file.name)
        try:
            with temp_file:
                json.dump(export_data, temp_file, indent=2, ensure_ascii=False)
            temp_stat = temp_path.stat()
            file_size = temp_stat.st_size
            if target.exists():
                if not target.is_file():
                    raise OSError("Export target must be a regular file")
                target_stat = target.stat()
                if hasattr(os, "chown") and (
                    temp_stat.st_uid, temp_stat.st_gid
                ) != (target_stat.st_uid, target_stat.st_gid):
                    # Preserve ownership before granting the original permissions.
                    os.chown(temp_path, target_stat.st_uid, target_stat.st_gid)
                shutil.copymode(target, temp_path)
            os.replace(temp_path, target)
        finally:
            temp_path.unlink(missing_ok=True)

        # Log success
        logger.info(
            "Export completed: %d memories written to %s", len(all_memories), _sanitize_log_value(output_file)
        )
        logger.info("File size: %.2f MB", file_size / 1024 / 1024)
        
        # Return summary statistics
        return {
            "success": True,
            "exported_count": len(all_memories),
            "output_file": str(output_file),
            "file_size_bytes": file_size,
            "source_machine": self.machine_name,
            "export_timestamp": export_metadata["export_timestamp"]
        }
    
    async def _get_all_memories_by_store(self) -> List[Tuple[str, Memory]]:
        """Every live memory, paired with the store it lives in.

        ``get_all_memories()`` reads one store (``default`` unless told otherwise), so the
        export walks ``get_stores()`` and asks for each name in turn (#1520).
        """
        memories = []
        for store in await self.storage.get_stores():
            for memory in await self.storage.get_all_memories(store=store):
                memories.append((store, memory))
        return memories

    async def _get_filtered_memories(self, filter_tags: Optional[List[str]]) -> List[Tuple[str, Memory]]:
        """Get (store, memory) pairs with optional tag filtering."""
        all_memories = await self._get_all_memories_by_store()
        if not filter_tags:
            return all_memories

        return [
            (store, memory) for store, memory in all_memories
            if any(tag in memory.tags for tag in filter_tags)
        ]
    
    async def _memory_to_dict(self, memory: Memory, include_embeddings: bool, store: str = "default") -> Dict[str, Any]:
        """Convert a Memory object to a dictionary for JSON export."""
        memory_dict = {
            "content": memory.content,
            "content_hash": memory.content_hash,
            "tags": memory.tags,
            "created_at": memory.created_at,  # Preserve original timestamp
            "updated_at": memory.updated_at,
            "memory_type": memory.memory_type,
            "metadata": memory.metadata or {},
            "store": store,
            "export_source": self.machine_name
        }
        
        # Add embedding if requested and available
        if include_embeddings and hasattr(memory, 'embedding') and memory.embedding:
            memory_dict["embedding"] = memory.embedding.tolist() if hasattr(memory.embedding, 'tolist') else memory.embedding
        
        return memory_dict
    
    async def export_summary(self) -> Dict[str, Any]:
        """
        Get a summary of what would be exported without actually exporting.
        
        Returns:
            Summary statistics about the memories in the database
        """
        all_memories = await self._get_all_memories_by_store()
        
        # Analyze tags
        tag_counts = {}
        memory_types = {}
        stores = {}
        date_range = {"earliest": None, "latest": None}
        
        for store, memory in all_memories:
            stores[store] = stores.get(store, 0) + 1

            # Count tags
            for tag in memory.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
            
            # Count memory types
            memory_types[memory.memory_type] = memory_types.get(memory.memory_type, 0) + 1
            
            # Track date range
            if date_range["earliest"] is None or memory.created_at < date_range["earliest"]:
                date_range["earliest"] = memory.created_at
            if date_range["latest"] is None or memory.created_at > date_range["latest"]:
                date_range["latest"] = memory.created_at
        
        return {
            "total_memories": len(all_memories),
            "machine_name": self.machine_name,
            "tag_counts": dict(sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)),
            "memory_types": memory_types,
            "stores": stores,
            "date_range": date_range,
            "estimated_json_size_mb": len(all_memories) * 0.001  # Rough estimate
        }