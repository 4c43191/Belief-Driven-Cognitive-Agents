import os
import requests
import time
import json
import re
from typing import Dict, Any, List, Optional, Union

from elasticsearch import NotFoundError

from ..database import ES_CLIENT

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.config import Config

class AIService:

    def __init__(
        self, api_key: str, base_url: str, embedding_url: str, reranker_url: str
    ):
        self.api_key = api_key or "default_key"
        self.base_url = base_url or "http://localhost:8060"
        self.embedding_url = embedding_url or "http://localhost:30000/v1"
        self.reranker_url = reranker_url or "http://localhost:30001/v1"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        self.MAX_RETRIES = 3
        self.RETRY_DELAY = 2
        self.OPENAI_MODEL = ""
        self.EMBEDDING_MODEL = "Qwen3-Embedding-8B"
        self.RERANKER_MODEL = "Qwen3-Reranker-8B"

        self.content_generator = None

    def _get_content_generator(self):

        if self.content_generator is None:
            from .content_generator import ContentGenerator

            self.content_generator = ContentGenerator(es_client=ES_CLIENT, ai_service=self)
        return self.content_generator

    def call_llm_api(self, prompt: str, model: Optional[str] = None) -> str:

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": model if model else self.OPENAI_MODEL,
            "messages": [{"role": "user", "content": prompt}],
        }

        for attempt in range(self.MAX_RETRIES):
            try:

                api_endpoint = f"{self.base_url}/v1/chat/completions"

                response = requests.post(
                    api_endpoint, headers=headers, json=payload, timeout=30
                )

                if response.text.strip().startswith(
                    "<!doctype html>"
                ) or response.text.strip().startswith("<html"):
                    if attempt < self.MAX_RETRIES - 1:

                        if "/v1/chat/completions" in api_endpoint:
                            api_endpoint = f"{self.base_url}/api/chat"
                        else:
                            api_endpoint = f"{self.base_url}/v1/chat/completions"
                        time.sleep(self.RETRY_DELAY)
                        continue
                    else:

                        return f"APIAPIHTMLAPI"

                if response.status_code == 200:
                    try:
                        return response.json()["choices"][0]["message"]["content"]
                    except (KeyError, json.JSONDecodeError) as e:

                        if response.text and len(response.text) > 0:

                            if response.text.strip().startswith(
                                "<!doctype html>"
                            ) or response.text.strip().startswith("<html"):
                                return "APIHTMLJSONAPI"
                            return response.text
                        return "API"
                else:
                    print(
                        f"API ( {attempt+1}/{self.MAX_RETRIES}): {response.status_code}, {response.text}"
                    )
                    if attempt < self.MAX_RETRIES - 1:
                        time.sleep(self.RETRY_DELAY)
                        continue
                    else:

                        return f"APIAPI: {response.status_code}"
            except Exception as e:
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.RETRY_DELAY)
                    continue
                else:

                    return f"API: {str(e)}"

    def call_llm_json_api(
        self,
        prompt: str,
        model: Optional[str] = None,
        json_schema: Optional[Dict] = None,
    ) -> Union[Dict, List, str]:

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        messages = [
            {"role": "system", "content": "AIJSON"},
            {"role": "user", "content": prompt},
        ]

        payload = {
            "model": model if model else self.OPENAI_MODEL,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }

        if json_schema:
            payload["response_format"]["schema"] = json_schema

        for attempt in range(self.MAX_RETRIES):
            try:
                api_endpoint = f"{self.base_url}/v1/chat/completions"

                response = requests.post(
                    api_endpoint, headers=headers, json=payload, timeout=30
                )

                if response.text.strip().startswith(
                    "<!doctype html>"
                ) or response.text.strip().startswith("<html"):
                    if attempt < self.MAX_RETRIES - 1:
                        if "/v1/chat/completions" in api_endpoint:
                            api_endpoint = f"{self.base_url}/api/chat"
                        else:
                            api_endpoint = f"{self.base_url}/v1/chat/completions"
                        time.sleep(self.RETRY_DELAY)
                        continue
                    else:

                        return {"error": "APIHTMLAPI"}

                if response.status_code == 200:
                    try:
                        content = response.json()["choices"][0]["message"]["content"]

                        try:
                            return json.loads(content)
                        except json.JSONDecodeError:

                            json_match = re.search(r"\{.*\}", content, re.DOTALL)
                            if json_match:
                                try:
                                    return json.loads(json_match.group(0))
                                except:
                                    pass

                            return content
                    except (KeyError, json.JSONDecodeError) as e:
                        if response.text and len(response.text) > 0:
                            return response.text
                        return {"error": "API"}
                else:
                    print(
                        f"JSON API ( {attempt+1}/{self.MAX_RETRIES}): {response.status_code}, {response.text}"
                    )
                    if attempt < self.MAX_RETRIES - 1:
                        time.sleep(self.RETRY_DELAY)
                        continue
                    else:

                        return {"error": f"API: {response.status_code}"}
            except Exception as e:
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.RETRY_DELAY)
                    continue
                else:

                    return {"error": f": {str(e)}"}

    def get_embedding(self, text: str) -> List[float]:

        headers = {"Content-Type": "application/json"}

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {"input": text, "model": self.EMBEDDING_MODEL}

        for attempt in range(self.MAX_RETRIES):
            try:
                response = requests.post(
                    f"{self.embedding_url}/embeddings",
                    headers=headers,
                    json=payload,
                    timeout=30,
                )

                if response.status_code == 200:
                    try:
                        return response.json()["data"][0]["embedding"]
                    except (KeyError, json.JSONDecodeError) as e:

                        return [0.1, 0.2, 0.3, 0.4, 0.5] * 20
                else:
                    print(
                        f"Embedding API ( {attempt+1}/{self.MAX_RETRIES}): {response.status_code}, {response.text}"
                    )
                    if attempt < self.MAX_RETRIES - 1:
                        time.sleep(self.RETRY_DELAY)
                        continue
                    else:

                        return [0.1, 0.2, 0.3, 0.4, 0.5] * 20
            except Exception as e:
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.RETRY_DELAY)
                    continue
                else:

                    return [0.1, 0.2, 0.3, 0.4, 0.5] * 20

    def rerank_documents(
        self, query: str, documents: List[str]
    ) -> List[Dict[str, Any]]:

        headers = {"Content-Type": "application/json"}

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "query": query,
            "documents": documents,
            "model": self.RERANKER_MODEL,
        }

        for attempt in range(self.MAX_RETRIES):
            try:
                response = requests.post(
                    f"{self.reranker_url}/rerank",
                    headers=headers,
                    json=payload,
                    timeout=30,
                )

                if response.status_code == 200:
                    try:

                        results = response.json()["results"]

                        return [
                            {
                                "document": documents[item["index"]],
                                "score": item["relevance_score"],
                                "index": item["index"],
                            }
                            for item in results
                        ]
                    except (KeyError, json.JSONDecodeError) as e:

                        return [
                            {"document": doc, "score": 0.9 - i * 0.1, "index": i}
                            for i, doc in enumerate(documents[:10])
                        ]
                else:
                    print(
                        f"Reranker API ( {attempt+1}/{self.MAX_RETRIES}): {response.status_code}, {response.text}"
                    )
                    if attempt < self.MAX_RETRIES - 1:
                        time.sleep(self.RETRY_DELAY)
                        continue
                    else:

                        return [
                            {"document": doc, "score": 0.9 - i * 0.1, "index": i}
                            for i, doc in enumerate(documents[:10])
                        ]
            except Exception as e:
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.RETRY_DELAY)
                    continue
                else:

                    return [
                        {"document": doc, "score": 0.9 - i * 0.1, "index": i}
                        for i, doc in enumerate(documents[:10])
                    ]

    def get_core_proposition(self, content: str) -> str:

        prompt = f",\\n\\n{content}"
        return self.call_llm_api(prompt)

    def analyze_emotional_impact(self, content: str) -> Dict[str, float]:

        prompt = f"JSON...\\n\\n{content},jsonjoysadnessangerfearsurprisetrustdisgustanticipation"

        try:

            result = self.call_llm_json_api(prompt)

            if isinstance(result, dict):

                emotion_dimensions = ["joy", "sadness", "anger", "fear", "surprise", "trust", "disgust", "anticipation"]
                validated_result = {}

                for dimension in emotion_dimensions:
                    value = result.get(dimension, 0.5)
                    try:

                        if isinstance(value, str):
                            value = float(value)
                        elif not isinstance(value, (int, float)):
                            value = 0.5

                        validated_result[dimension] = max(0.0, min(1.0, float(value)))
                    except (ValueError, TypeError):
                        validated_result[dimension] = 0.5

                return validated_result
            else:

                return {
                    "joy": 0.5, "sadness": 0.5, "anger": 0.5, "fear": 0.5,
                    "surprise": 0.5, "trust": 0.5, "disgust": 0.5, "anticipation": 0.5
                }
        except Exception as e:
            return {
                "joy": 0.5, "sadness": 0.5, "anger": 0.5, "fear": 0.5,
                "surprise": 0.5, "trust": 0.5, "disgust": 0.5, "anticipation": 0.5
            }

    def determine_belief_relationship(self, p1: str, p2: str) -> Dict[str, Any]:
        prompt = f"Json\\n1{p1}\\n2{p2},jsonrelationconfidenceexplanation,confidencefloat,0-1"
        return self.call_llm_json_api(
            prompt,
            json_schema={
                "type": "object",
                "properties": {
                    "relation": {"type": "string", "enum": ["", "", ""]},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "explanation": {"type": "string"},
                },
                "required": ["relation", "confidence"],
            },
        )

    def determine_detailed_belief_relationship(self, proposition1: str, proposition2: str) -> Dict[str, Any]:

        prompt = f
        json_schema = {
            "type": "object",
            "properties": {
                "relation_category": {"type": "string", "enum": ["", "", ""]},
                "relation_type": {"type": ["string", "null"], "enum": ["imply", "causes", "is_evidence_for", "is_example_of", "correlates_with", "excludes", "is_counter_evidence_to", "diminishes", "is_exception_to", None]},
                "weight": {"type": "number", "minimum": 0, "maximum": 1},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "explanation": {"type": "string"},
            },
            "required": ["relation_category", "relation_type", "weight", "confidence", "explanation"],
        }
        result = self.call_llm_json_api(prompt, json_schema=json_schema)
        if isinstance(result, str):

            pass
        return result

    def generate_search_query_for_verification(self, belief_summary: str) -> str:

        prompt = f"\\n\\n{belief_summary}"
        return self.call_llm_api(prompt)

    def generate_comprehensive_proposition(self, propositions: List[str]) -> str:

        if not propositions: return ""
        if len(propositions) == 1: return propositions[0]
        propositions_text = "\n".join([f"- {prop}" for prop in propositions])
        prompt = f
        return self.call_llm_api(prompt).strip()

    def _get_belief_by_id(self, belief_id: str) -> Optional[Dict[str, Any]]:

        try:
            response = ES_CLIENT.get(index="beliefs", id=belief_id)
            belief = response['_source']
            belief['node_id'] = belief_id
            return belief
        except NotFoundError:

            print(f"Warning: Belief '{belief_id}' not found.")
            return None
        except Exception as e:
            print(f"Error getting belief '{belief_id}': {e}")
            return None

    def _build_prompt_with_strategy(self, user_id: str, topic: str, start_belief_id: str, primitive: str, arguments: List[str], length_desc: str) -> str:

        belief_obj = self._get_belief_by_id(start_belief_id)
        stance = belief_obj.get("belief_summary", "") if belief_obj else ""

        instruction_templates = {
            'FindStrongestSupport': "",
            'FindEvidenceCluster': "",
            'IdentifyContradiction': "",
            'DismantleSupport': "",
            'TraceNegativeCascade': "",
            'SeekCommonGround': "",
            'StateSimpleFacts': ""
        }
        instruction = instruction_templates.get(primitive, "")

        arguments_text = ""
        if arguments:
            formatted_args = "\n".join(f"- {arg}" for arg in arguments)
            arguments_text = f"\n{formatted_args}"


        if start_belief_id == "use_recent_memories":
            return self._generate_content_from_memories(user_id, Config.TOPIC_NAME, "100-300", user_traits)

        primitive, arguments = "default", []
        if user_traits and "ocean_personality" in user_traits:
            ocean_scores = user_traits["ocean_personality"]
            if ocean_scores and isinstance(ocean_scores, dict):
                generator = self._get_content_generator()
                primitive, arguments = generator.get_strategy_and_arguments(ocean_scores, start_belief_id)

        topic = Config.TOPIC_NAME
        length_desc = "100-300"

        prompt = self._build_prompt_with_strategy(user_id, topic, start_belief_id, primitive, arguments, length_desc)
        return self.call_llm_api(prompt).strip()

    def generate_comment_content(self, user_id: str, start_belief_id: str, post_content: str, user_traits: Dict[str, Any] = None) -> str:

        if start_belief_id == "use_recent_memories":
            topic = f"{post_content[:50]}..."
            return self._generate_content_from_memories(user_id, topic, "30-100", user_traits, reference_content=post_content)

        primitive, arguments = "default", []
        if user_traits and "ocean_personality" in user_traits:
            ocean_scores = user_traits["ocean_personality"]
            if ocean_scores and isinstance(ocean_scores, dict):

                generator = self._get_content_generator()
                primitive, arguments = generator.get_strategy_and_arguments(ocean_scores, start_belief_id)

        topic = f"{post_content[:50]}..."
        length_desc = "30-100"

        prompt = self._build_prompt_with_strategy(user_id, topic, start_belief_id, primitive, arguments, length_desc)
        return self.call_llm_api(prompt).strip()

    def generate_reply_content(self, user_id: str, start_belief_id: str, comment_content: str, user_traits: Dict[str, Any] = None) -> str:

        if start_belief_id == "use_recent_memories":
            topic = f"{comment_content[:50]}..."
            return self._generate_content_from_memories(user_id, topic, "20-80", user_traits, reference_content=comment_content)

        primitive, arguments = "default", []
        if user_traits and "ocean_personality" in user_traits:
            ocean_scores = user_traits["ocean_personality"]
            if ocean_scores and isinstance(ocean_scores, dict):
                generator = self._get_content_generator()
                primitive, arguments = generator.get_strategy_and_arguments(ocean_scores, start_belief_id)

        topic = f"{comment_content[:50]}..."
        length_desc = "20-80"

        prompt = self._build_prompt_with_strategy(user_id, topic, start_belief_id, primitive, arguments, length_desc)
        return self.call_llm_api(prompt).strip()

    def _generate_content_from_memories(self, user_id: str, topic: str, length_desc: str, user_traits: Dict[str, Any] = None, reference_content: str = None, max_memories: int = 5) -> str:

        try:

            memory_module = None
            if hasattr(self, '_memory_module_ref'):
                memory_module = self._memory_module_ref
            else:

                from src.database import ES_CLIENT

                recent_memories = self._get_recent_memories_direct(user_id, max_memories)

            if memory_module:
                recent_memories = memory_module.get_recent_memories(user_id, limit=max_memories)
            else:
                recent_memories = self._get_recent_memories_direct(user_id, max_memories)

            if not recent_memories:

                return self._generate_default_content(topic, length_desc, user_traits)

            memory_context = ""
            for i, memory in enumerate(recent_memories[:max_memories], 1):
                content = memory.get("content", "")
                core_proposition = memory.get("core_proposition", "")
                if core_proposition:
                    memory_context += f"{i}. {core_proposition}\n"
                elif content:
                    memory_context += f"{i}. {content[:100]}...\n"

            traits_desc = ""
            if user_traits:
                ocean = user_traits.get("ocean_personality", {})
                if ocean:
                    traits_desc = f"{ocean.get('O', 0.5):.1f}{ocean.get('C', 0.5):.1f}{ocean.get('E', 0.5):.1f}{ocean.get('A', 0.5):.1f}{ocean.get('N', 0.5):.1f}"

            reference_context = ""
            if reference_content:
                reference_context = f"\n\n{reference_content}"

            prompt = f

            return self.call_llm_api(prompt.strip()).strip()

        except Exception as e:
            logger.error(f"")
            return self._generate_default_content(topic, length_desc, user_traits)

    def _generate_default_content(self, topic: str, length_desc: str, user_traits: Dict[str, Any] = None) -> str:

        traits_desc = ""
        if user_traits:
            ocean = user_traits.get("ocean_personality", {})
            if ocean:
                traits_desc = f"{ocean.get('O', 0.5):.1f}{ocean.get('C', 0.5):.1f}{ocean.get('E', 0.5):.1f}{ocean.get('A', 0.5):.1f}{ocean.get('N', 0.5):.1f}"

        prompt = f

        try:
            return self.call_llm_api(prompt.strip()).strip()
        except Exception as e:
            logger.error(f"")
            return f"{topic}"

    def _get_recent_memories_direct(self, user_id: str, limit: int = 5) -> List[Dict[str, Any]]:

        try:
            from src.database import ES_CLIENT

            recent_memories = []

            historical_query = {"term": {"user_id": user_id}}
            historical_response = ES_CLIENT.search(
                index="historical_memories",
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
                    index="memories",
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

            return valid_memories

        except Exception as e:
            logger.error(f"")
            return []

    def judge_belief_veracity(self, belief_summary: str) -> Dict[str, Any]:


        json_schema = {
            "type": "object",
            "properties": {
                "is_rumor": {"type": "boolean"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "reasoning": {"type": "string"},
                "category": {"type": "string"}
            },
            "required": ["is_rumor", "confidence", "reasoning", "category"]
        }

        return self.call_llm_json_api(prompt, json_schema=json_schema)

    def generate_imply_content(self, belief_summary: str) -> str:

    api_key = os.environ.get("AI_API_KEY", "test_key")
    base_url = os.environ.get("AI_BASE_URL", "http://localhost:8000")
    embedding_url = os.environ.get("AI_EMBEDDING_URL", "http://localhost:8001")
    reranker_url = os.environ.get("AI_RERANKER_URL", "http://localhost:8002")
    service = AIService(api_key, base_url, embedding_url, reranker_url)
    return service.get_embedding(text)
