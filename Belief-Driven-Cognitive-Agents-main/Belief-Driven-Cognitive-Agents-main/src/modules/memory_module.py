
from typing import Dict, Any, List, Optional
import datetime
import uuid
import math
from src.database import ES_CLIENT

from .ai_service import AIService
from elasticsearch.exceptions import NotFoundError

MEMORIES_INDEX = "memories"
HISTORICAL_MEMORIES_INDEX = "historical_memories"
EBBINGHAUS_DECAY_RATE = 0.05

class MemoryModule:

    def __init__(self, ai_service: AIService):

        self.ai_service = ai_service
        print("MemoryModule initialized.")

    def create_memory(self, action_payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:

        user_id = action_payload.get('user_id')
        print(f"MemoryModule: Creating memory for user '{user_id}'...")
        try:
            if not user_id:
                raise ValueError("user_id is required in action_payload")

            memory_id = f"mem_{user_id}_{uuid.uuid4().hex[:8]}"
            content = action_payload.get('content', '')

            core_proposition = self.ai_service.get_core_proposition(content)
            emotional_impact = self.ai_service.analyze_emotional_impact(content)
            embedding = self.ai_service.get_embedding(core_proposition)

            memory_doc = {
                "memory_id": memory_id,
                "user_id": user_id,
                "timestamp": action_payload.get('timestamp', datetime.datetime.now(datetime.timezone.utc)),
                "type": action_payload.get('action_type'),
                "source": action_payload.get('source', {}),
                "emotional_impact": emotional_impact,
                "content": content,
                "core_proposition": core_proposition,
                "embedding": embedding
            }

            ES_CLIENT.index(index=MEMORIES_INDEX, id=memory_id, document=memory_doc, refresh=True)
            print(f"MemoryModule: Successfully created memory '{memory_id}'")
            return memory_doc
        except Exception as e:
            print(f"MemoryModule: Error creating memory for user '{user_id}': {e}")
            return None

    def get_agent_memories(self, user_id: str, limit: int = 100, include_historical: bool = False) -> List[Dict[str, Any]]:

        try:

            query = {"term": {"user_id": user_id}}

            active_response = ES_CLIENT.search(
                index=MEMORIES_INDEX,
                query=query,
                size=limit,
                sort=[{"timestamp": {"order": "desc"}}]
            )

            memories = []
            for hit in active_response['hits']['hits']:
                memory = hit['_source']
                memory['memory_id'] = hit['_id']
                memories.append(memory)

            if include_historical and len(memories) < limit:
                remaining = limit - len(memories)
                historical_response = ES_CLIENT.search(
                    index=HISTORICAL_MEMORIES_INDEX,
                    query=query,
                    size=remaining,
                    sort=[{"timestamp": {"order": "desc"}}]
                )

                for hit in historical_response['hits']['hits']:
                    memory = hit['_source']
                    memory['memory_id'] = hit['_id']
                    memory['is_historical'] = True
                    memories.append(memory)

            return memories

        except Exception as e:
            print(f"MemoryModule: Error getting memories for user '{user_id}': {e}")
            return []

    def get_stm_queue(self, user_id: str, time_window_hours: int = 24) -> List[Dict[str, Any]]:

        print(f"MemoryModule: Getting STM queue for user '{user_id}'...")
        try:
            cutoff_time = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=time_window_hours)
            query = {"bool": {"must": [{"term": {"user_id": user_id}}], "filter": [{"range": {"timestamp": {"gte": cutoff_time.isoformat()}}}]}}
            response = ES_CLIENT.search(index=MEMORIES_INDEX, query=query, sort=[{"timestamp": {"order": "desc"}}], size=100)

            memories = []
            for hit in response['hits']['hits']:
                memory = hit['_source']
                memory['memory_id'] = hit['_id']
                memories.append(memory)
            return memories
        except Exception as e:
            print(f"MemoryModule: Error getting STM queue: {e}")
            return []

    def get_memory_by_id(self, memory_id: str, from_history: bool = False) -> Optional[Dict[str, Any]]:

        index = HISTORICAL_MEMORIES_INDEX if from_history else MEMORIES_INDEX
        try:
            response = ES_CLIENT.get(index=index, id=memory_id)
            memory = response['_source']
            memory['memory_id'] = memory_id
            return memory
        except NotFoundError:
            print(f"MemoryModule: Memory '{memory_id}' not found in '{index}'")
            return None
        except Exception as e:
            print(f"MemoryModule: Error getting memory '{memory_id}' from '{index}': {e}")
            return None

    def move_memory_to_history(self, memory_id: str) -> bool:

        try:

            response = ES_CLIENT.get(index=MEMORIES_INDEX, id=memory_id)
            memory_doc = response['_source']

            ES_CLIENT.index(index=HISTORICAL_MEMORIES_INDEX, id=memory_id, document=memory_doc, refresh=True)

            ES_CLIENT.delete(index=MEMORIES_INDEX, id=memory_id, refresh=True)

            return True
        except NotFoundError:

            print(f"MemoryModule: Memory '{memory_id}' not found in active index, may already be moved.")
            return False
        except Exception as e:
            print(f"MemoryModule: Error moving memory '{memory_id}': {e}")
            return False

    def calculate_memory_activation(self, memory_timestamp: datetime.datetime) -> float:

        if memory_timestamp.tzinfo is None:
            memory_timestamp = memory_timestamp.replace(tzinfo=datetime.timezone.utc)
        age_in_days = (datetime.datetime.now(datetime.timezone.utc) - memory_timestamp).total_seconds() / 86400
        return math.exp(-EBBINGHAUS_DECAY_RATE * age_in_days) if age_in_days > 0 else 1.0

    def prune_old_memories(self, user_id: str, activation_threshold: float = 0.2) -> int:

        if not (0 <= activation_threshold <= 1):
            raise ValueError("activation_threshold must be between 0 and 1.")

        if activation_threshold == 1.0:
            days_to_keep = 0
        elif activation_threshold == 0.0:

            return 0
        else:
            days_to_keep = -math.log(activation_threshold) / EBBINGHAUS_DECAY_RATE

        cutoff_time = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_to_keep)
        query = {"bool": {"must": [{"term": {"user_id": user_id}}], "filter": [{"range": {"timestamp": {"lt": cutoff_time.isoformat()}}}]}}

        try:
            response = ES_CLIENT.search(index=MEMORIES_INDEX, query=query, size=100)
            memories_to_move = [hit['_id'] for hit in response['hits']['hits']]
            moved_count = sum(1 for mem_id in memories_to_move if self.move_memory_to_history(mem_id))
            print(f"MemoryModule: Pruned {moved_count} old memories for user '{user_id}'.")
            return moved_count
        except Exception as e:
            print(f"MemoryModule: Error pruning old memories: {e}")
            return 0

    def calculate_memory_credibility_score(self, action_type: str, source_info: Dict[str, Any]) -> float:

        from config.config import Config
        credibility_config = Config.get_memory_credibility_config()
        type_base_scores = {
            "READ_POST": credibility_config["read_post"],
            "CREATE_COMMENT": credibility_config["create_comment"],
            "CREATE_POST": credibility_config["create_post"],
            "REPLY_COMMENT": credibility_config["reply_comment"]
        }

        base_score = type_base_scores.get(action_type, 0.5)
        source_credibility = source_info.get('credibility_score', 0.5)

        final_score = base_score * 0.3 + source_credibility * 0.7

        return max(0.1, min(0.9, final_score))

    def get_memories_by_type(self, user_id: str, memory_type: str, limit: int = 50, from_history: bool = False) -> List[Dict[str, Any]]:

        index = HISTORICAL_MEMORIES_INDEX if from_history else MEMORIES_INDEX
        try:
            query = {"bool": {"must": [{"term": {"user_id": user_id}}, {"term": {"type": memory_type}}]}}
            response = ES_CLIENT.search(index=index, query=query, sort=[{"timestamp": {"order": "desc"}}], size=limit)

            memories = []
            for hit in response['hits']['hits']:
                memory = hit['_source']
                memory['memory_id'] = hit['_id']
                memories.append(memory)
            return memories
        except Exception as e:
            print(f"MemoryModule: Error getting memories by type: {e}")
            return []

    def get_recent_memories(self, user_id: str, limit: int = 5) -> List[Dict[str, Any]]:

        print(f"MemoryModule: Getting recent memories for user '{user_id}' (limit: {limit})...")

        try:
            recent_memories = []

            historical_query = {"term": {"user_id": user_id}}
            historical_response = ES_CLIENT.search(
                index=HISTORICAL_MEMORIES_INDEX,
                query=historical_query,
                sort=[{"timestamp": {"order": "desc"}}],
                size=limit * 2
            )

            for hit in historical_response['hits']['hits']:
                memory = hit['_source']
                memory['memory_id'] = hit['_id']
                memory['from_history'] = True
                recent_memories.append(memory)

            if len(recent_memories) < limit:
                needed = limit - len(recent_memories)
                active_query = {"term": {"user_id": user_id}}
                active_response = ES_CLIENT.search(
                    index=MEMORIES_INDEX,
                    query=active_query,
                    sort=[{"timestamp": {"order": "desc"}}],
                    size=needed * 2
                )

                for hit in active_response['hits']['hits']:
                    memory = hit['_source']
                    memory['memory_id'] = hit['_id']
                    memory['from_history'] = False
                    recent_memories.append(memory)

            recent_memories.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
            final_memories = recent_memories[:limit]

            valid_memories = []
            for memory in final_memories:
                content = memory.get('content', '')
                core_proposition = memory.get('core_proposition', '')
                if content or core_proposition:
                    valid_memories.append(memory)

            print(f"MemoryModule: Found {len(valid_memories)} valid recent memories for user '{user_id}'")
            return valid_memories

        except Exception as e:
            print(f"MemoryModule: Error getting recent memories for user '{user_id}': {e}")
            return []
