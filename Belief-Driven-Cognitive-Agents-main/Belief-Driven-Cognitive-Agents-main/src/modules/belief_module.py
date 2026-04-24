
from typing import Dict, Any, List, Tuple, Optional
import datetime
import uuid
import math
import logging
import json
import random
import os
import concurrent.futures
import threading
from functools import partial

from src.database import ES_CLIENT
from config.config import Config
from .agent_module import AgentModule
from .memory_module import MemoryModule
from .ai_service import AIService
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

BELIEFS_INDEX = "beliefs"
logger = logging.getLogger(__name__)

class BeliefModule:

    def __init__(self, agent_module: AgentModule, memory_module: MemoryModule, ai_service: AIService):

        self.agent_module = agent_module
        self.memory_module = memory_module
        self.ai_service = ai_service
        self._engine_instance = None

        self.multithreading_config = Config.get_multithreading_config()
        self._thread_lock = threading.Lock()

        self.belief_config = Config.get_belief_config()

        logger.info("BeliefModule initialized with dependencies.")
        logger.info(f"")

    def set_engine_instance(self, engine_instance):

        self._engine_instance = engine_instance

    def process_agent_cognition(self, user_id: str, conflict_threshold: float = 0.02) -> Dict[str, Any]:

        logger.info(f" '{user_id}' ...")

        experiment_config = Config.get_experiment_config()
        experiment_mode = experiment_config["experiment_mode"]

        if experiment_mode == "full_ablation":
            return self.process_agent_cognition_full_ablation(user_id)
        elif experiment_mode == "partial_ablation":
            return self.process_agent_cognition_partial_ablation(user_id)

        elif experiment_mode == "ablation":
            return self.process_agent_cognition_full_ablation(user_id)

        try:

            stm_queue = self.memory_module.get_stm_queue(user_id)

            if not stm_queue:
                logger.info(f" '{user_id}' ")
                return {"status": "no_stm", "user_id": user_id}

            significant_clusters = self.find_significant_clusters(stm_queue, conflict_threshold)
            if not significant_clusters:
                logger.info(f" '{user_id}' ")
                return {"status": "no_clusters", "user_id": user_id}

            updated_beliefs = []
            actions_taken = []
            for i, cluster in enumerate(significant_clusters):

                updated_belief, deltaV = self.update_or_create_belief_from_cluster(user_id, cluster)

                if not updated_belief:
                    continue

                agent_traits = self.agent_module.get_agent_traits(user_id)
                if not agent_traits:
                    logger.error(f" '{user_id}' ")
                    continue

                action_detail = {"belief_id": updated_belief["node_id"], "action_taken": "none"}

                if updated_belief["confidence"] < agent_traits["verification_threshold"]:
                    logger.info(f" '{updated_belief['node_id']}'  ({updated_belief['confidence']:.4f})  ({agent_traits['verification_threshold']:.4f})")
                    action = self.trigger_verification_action(user_id, updated_belief)
                    action_detail["action_taken"] = "trigger_verification"
                    action_detail["action_details"] = {"query": action["source"]["search_query"]}
                    logger.info(f", : '{action['source']['search_query']}'")

                if deltaV > agent_traits["skepticism_score"]:
                    logger.info(f" ({deltaV:.4f})  ({agent_traits['skepticism_score']:.4f})")

                    content_emotional_intensity = self._calculate_cluster_emotional_intensity(cluster)

                    self.agent_module.evolve_agent_traits(user_id, deltaV, content_emotional_intensity)

                    self.propagate_belief_changes(updated_belief, deltaV,user_id)
                    action_detail["action_taken"] = "evolve_and_propagate"
                    action_detail["action_details"] = {"delta_V": deltaV, "emotional_intensity": content_emotional_intensity}
                    logger.info(f"")

                logger.info(f" {cluster['cluster_id']}  {len(cluster['memories'])} ...")
                moved_count = 0
                for memory in cluster['memories']:
                    memory_id = memory.get("memory_id", memory.get("_id"))
                    if memory_id:

                        success = self.memory_module.move_memory_to_history(memory_id)
                        if success:
                            moved_count += 1
                            logger.debug(f"")
                        else:
                            logger.debug(f"")
                logger.info(f" {moved_count}/{len(cluster['memories'])} ")

                updated_beliefs.append(updated_belief)
                actions_taken.append(action_detail)

            return {
                "status": "success",
                "user_id": user_id,
                "processed_clusters": len(significant_clusters),
                "updated_beliefs": [b["node_id"] for b in updated_beliefs],
                "details": actions_taken
            }

        except Exception as e:
            logger.error(f" '{user_id}' : {e}", exc_info=True)
            return {"status": "error", "user_id": user_id, "error": str(e)}

    def process_agent_cognition_full_ablation(self, user_id: str) -> Dict[str, Any]:

        logger.info(f" '{user_id}' ...")

        try:

            stm_queue = self.memory_module.get_stm_queue(user_id)

            if not stm_queue:
                logger.info(f" '{user_id}' ")
                return {"status": "no_stm", "user_id": user_id, "mode": "full_ablation"}

            logger.info(f" '{user_id}'  {len(stm_queue)} ")

            processed_memories = []
            for memory in stm_queue:
                memory_info = {
                    "memory_id": memory.get("memory_id", memory.get("_id")),
                    "content": memory.get("content", ""),
                    "core_proposition": memory.get("core_proposition", ""),
                    "emotional_impact": memory.get("emotional_impact", {}),
                    "source": memory.get("source", {}),
                    "timestamp": memory.get("timestamp")
                }
                processed_memories.append(memory_info)

            moved_count = 0
            for memory in stm_queue:
                memory_id = memory.get("memory_id", memory.get("_id"))
                if memory_id:
                    success = self.memory_module.move_memory_to_history(memory_id)
                    if success:
                        moved_count += 1
                        logger.debug(f"")
                    else:
                        logger.debug(f"")

            logger.info(f"")

            return {
                "status": "success_full_ablation",
                "user_id": user_id,
                "mode": "full_ablation",
                "processed_memories_count": len(processed_memories),
                "moved_memories_count": moved_count,
                "processed_memories": processed_memories,
                "details": ""
            }

        except Exception as e:
            logger.error(f" '{user_id}' : {e}", exc_info=True)
            return {"status": "error", "user_id": user_id, "mode": "full_ablation", "error": str(e)}

    def process_agent_cognition_partial_ablation(self, user_id: str) -> Dict[str, Any]:

        logger.info(f" '{user_id}' ...")

        try:

            stm_queue = self.memory_module.get_stm_queue(user_id)

            if not stm_queue:
                logger.info(f" '{user_id}' ")
                return {"status": "no_stm", "user_id": user_id, "mode": "partial_ablation"}

            significant_clusters = self.find_significant_clusters(stm_queue)
            if not significant_clusters:
                logger.info(f" '{user_id}' ")
                return {"status": "no_clusters", "user_id": user_id, "mode": "partial_ablation"}

            created_beliefs = []
            for i, cluster in enumerate(significant_clusters):

                belief_info = self.create_simplified_belief_from_cluster(user_id, cluster)

                if belief_info:
                    created_beliefs.append(belief_info)
                else:

                moved_count = 0
                for memory in cluster['memories']:
                    memory_id = memory.get("memory_id", memory.get("_id"))
                    if memory_id:
                        success = self.memory_module.move_memory_to_history(memory_id)
                        if success:
                            moved_count += 1
                            logger.debug(f"")
                        else:
                            logger.debug(f"")

            return {
                "status": "success_partial_ablation",
                "user_id": user_id,
                "mode": "partial_ablation",
                "processed_clusters": len(significant_clusters),
                "created_beliefs": [b["belief_id"] for b in created_beliefs],
                "belief_details": created_beliefs,
                "details": ""
            }

        except Exception as e:
            logger.error(f" '{user_id}' : {e}", exc_info=True)
            return {"status": "error", "user_id": user_id, "mode": "partial_ablation", "error": str(e)}

    def create_simplified_belief_from_cluster(self, user_id: str, cluster: Dict[str, Any]) -> Dict[str, Any]:

        logger.info(f" '{cluster['cluster_id']}' ...")

        try:

            representative_proposition = None
            for memory in cluster["memories"]:
                proposition = memory.get("core_proposition", "")
                if proposition:
                    representative_proposition = proposition
                    break

            if not representative_proposition:
                logger.error("")
                return None

            belief_id = f"simple_belief_{user_id}_{uuid.uuid4().hex[:8]}"

            initial_veracity = 0.5
            initial_confidence = 0.5

            evidence_memory_ids = [memory.get("memory_id", memory.get("_id", "unknown")) for memory in cluster["memories"]]
            evidence_memory_ids = [mem_id for mem_id in evidence_memory_ids if mem_id != "unknown"]

            emotions = {}
            emotion_count = 0
            for memory in cluster["memories"]:
                emotional_impact = memory.get("emotional_impact", {})
                if isinstance(emotional_impact, dict):
                    for emotion, value in emotional_impact.items():
                        if isinstance(value, (int, float)):
                            if emotion not in emotions:
                                emotions[emotion] = 0
                            emotions[emotion] += value
                            emotion_count += 1

            if emotion_count > 0:
                for emotion in emotions:
                    emotions[emotion] = emotions[emotion] / len(cluster["memories"])

            belief_embedding = self.ai_service.get_embedding(representative_proposition)

            simplified_belief_doc = {
                "owner_user_id": user_id,
                "belief_summary": representative_proposition,
                "embedding": belief_embedding,
                "veracity_score": initial_veracity,
                "confidence": initial_confidence,
                "emotional_disposition": emotions,
                "evidence_memory_ids": evidence_memory_ids,
                "relation_edges": [],
                "simplified_mode": True,
                "creation_mode": "partial_ablation"
            }

            ES_CLIENT.index(index=BELIEFS_INDEX, id=belief_id, document=simplified_belief_doc, refresh=True)

            belief_info = {
                "belief_id": belief_id,
                "belief_summary": representative_proposition,
                "veracity_score": initial_veracity,
                "confidence": initial_confidence,
                "evidence_count": len(evidence_memory_ids),
                "emotion_dimensions": list(emotions.keys())
            }

            logger.info(f" '{belief_id}': '{representative_proposition[:30]}...'")
            return belief_info

        except Exception as e:
            logger.error(f"", exc_info=True)
            return None

    def _calculate_cluster_emotional_intensity(self, cluster: Dict[str, Any]) -> float:

        memories = cluster.get("memories", [])
        if not memories:
            return 0.5

        total_intensity = 0.0
        valid_memories = 0

        for memory in memories:
            emotional_impact = memory.get("emotional_impact", {})
            if not emotional_impact:
                continue

            intensity = 0.0
            emotion_count = 0

            for emotion_name, emotion_value in emotional_impact.items():
                if isinstance(emotion_value, (int, float)):

                    deviation = abs(emotion_value - 0.5)
                    intensity += deviation
                    emotion_count += 1

            if emotion_count > 0:

                memory_intensity = (intensity / emotion_count) * 2
                total_intensity += memory_intensity
                valid_memories += 1

        if valid_memories == 0:
            return 0.5

        average_intensity = total_intensity / valid_memories

        return max(0.0, min(1.0, average_intensity))

    def find_significant_clusters(self, stm_queue: List[Dict[str, Any]], conflict_threshold: float = 0.05) -> List[Dict[str, Any]]:

        logger.info(f"")

        memory_embeddings = []
        valid_memories = []

        for memory in stm_queue:
            embedding = memory.get("embedding")
            if embedding and isinstance(embedding, list):
                memory_embeddings.append(embedding)
                valid_memories.append(memory)

        if not valid_memories:
            return []

        if len(valid_memories) < 2:
            logger.info(f"")
            return []
        elif len(valid_memories) == 2:
            logger.info("")

            cluster = {
                "cluster_id": f"cluster_{uuid.uuid4().hex[:8]}",
                "size": 2,
                "memories": valid_memories,
                "conflict_score": self.calculate_cluster_conflict(valid_memories),
                "centroid": np.mean(memory_embeddings, axis=0).tolist()
            }

            if cluster["conflict_score"] >= conflict_threshold:
                logger.info("")
                return [cluster]
            else:
                logger.info(f" {cluster['conflict_score']:.4f}  ( {conflict_threshold})")
                logger.info("")
                return []

        embeddings_array = np.array(memory_embeddings)

        max_clusters = min(10, len(valid_memories) - 1)
        if max_clusters < 2:
            max_clusters = 2

        best_k = 2
        best_score = -1

        for k in range(2, max_clusters + 1):
            try:

                if k >= len(valid_memories):
                    continue

                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                cluster_labels = kmeans.fit_predict(embeddings_array)

                if len(np.unique(cluster_labels)) < k:
                    continue

                score = silhouette_score(embeddings_array, cluster_labels)

                if score > best_score:
                    best_score = score
                    best_k = k
            except Exception as e:
                logger.warning(f"")
                continue

        kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings_array)

        clusters = {}
        for i, label in enumerate(cluster_labels):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(valid_memories[i])

        significant_clusters = []
        for label, memories in clusters.items():
            if len(memories) >= 2:

                conflict_score = self.calculate_cluster_conflict(memories)

                if conflict_score >= conflict_threshold:
                    cluster = {
                        "cluster_id": f"cluster_{uuid.uuid4().hex[:8]}",
                        "size": len(memories),
                        "memories": memories,
                        "conflict_score": conflict_score,
                        "centroid": kmeans.cluster_centers_[label].tolist()
                    }
                    significant_clusters.append(cluster)
                    logger.info(f"")
                else:
                    logger.info(f"")

        logger.info(f"")
        return significant_clusters

    def calculate_cluster_conflict(self, memories: List[Dict[str, Any]]) -> float:

        if len(memories) <= 1:
            return 0.0

        emotion_vectors = []
        for memory in memories:
            emotional_impact = memory.get("emotional_impact", {})
            if isinstance(emotional_impact, dict) and len(emotional_impact) > 0:

                emotion_vector = {}
                for dimension, value in emotional_impact.items():
                    if isinstance(value, (int, float)):
                        emotion_vector[dimension] = value

                if emotion_vector:
                    emotion_vectors.append(emotion_vector)

        if len(emotion_vectors) <= 1:
            return 0.0

        all_dimensions = set()
        for vector in emotion_vectors:
            all_dimensions.update(vector.keys())

        complete_vectors = []
        for vector in emotion_vectors:
            complete_vector = [vector.get(dim, 0.0) for dim in all_dimensions]
            complete_vectors.append(complete_vector)

        total_distance = 0.0
        pair_count = 0

        for i in range(len(complete_vectors)):
            for j in range(i+1, len(complete_vectors)):

                squared_diff_sum = sum((complete_vectors[i][k] - complete_vectors[j][k])**2
                                      for k in range(len(complete_vectors[i])))
                distance = math.sqrt(squared_diff_sum)

                total_distance += distance
                pair_count += 1

        if pair_count > 0:
            avg_distance = total_distance / pair_count

            max_possible_distance = math.sqrt(len(all_dimensions) * 4) if all_dimensions else 1.0
            normalized_distance = min(avg_distance / max_possible_distance, 1.0) if max_possible_distance > 0 else 0.0

            return normalized_distance
        else:
            return 0.0

    def calculate_cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:

        try:
            if not vec1 or not vec2 or len(vec1) != len(vec2):
                return 0.0

            v1 = np.array(vec1).reshape(1, -1)
            v2 = np.array(vec2).reshape(1, -1)

            similarity = cosine_similarity(v1, v2)[0][0]

            return max(0.0, min(1.0, similarity))
        except Exception as e:
            logger.warning(f"")
            return 0.0

    def find_most_similar_memory_to_beliefs(self, user_id: str, memory_propositions: List[str], memory_embeddings: List[List[float]]) -> Tuple[str, int, Optional[Dict[str, Any]], float]:

        if not memory_propositions or not memory_embeddings:
            return memory_propositions[0] if memory_propositions else "", 0, None, 0.0

        try:

            query = {"term": {"owner_user_id": user_id}}
            response = ES_CLIENT.search(
                index=BELIEFS_INDEX,
                query=query,
                size=5000
            )

            if response["hits"]["total"]["value"] == 0:

                logger.info(f" '{user_id}' ")
                return memory_propositions[0], 0, None, 0.0

            belief_embeddings = []
            belief_objects = []
            for hit in response["hits"]["hits"]:
                belief = hit["_source"]
                belief["node_id"] = hit["_id"]
                embedding = belief.get("embedding")
                if embedding and isinstance(embedding, list):
                    belief_embeddings.append(embedding)
                    belief_objects.append(belief)

            if not belief_embeddings:
                logger.info(f" '{user_id}' embedding")
                return memory_propositions[0], 0, None, 0.0

            max_similarity = -1.0
            best_memory_index = 0
            best_belief_object = None

            for i, memory_embedding in enumerate(memory_embeddings):

                for j, belief_embedding in enumerate(belief_embeddings):
                    similarity = self.calculate_cosine_similarity(memory_embedding, belief_embedding)

                    if similarity > max_similarity:
                        max_similarity = similarity
                        best_memory_index = i
                        best_belief_object = belief_objects[j]

            logger.info(f"")
            if best_belief_object:
                logger.info(f": '{best_belief_object['node_id']}'")

            return memory_propositions[best_memory_index], best_memory_index, best_belief_object, max_similarity

        except Exception as e:
            logger.error(f"", exc_info=True)
            return memory_propositions[0], 0, None, 0.0

    def update_or_create_belief_from_cluster(self, user_id: str, cluster: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:

        logger.info(f" '{cluster['cluster_id']}' ...")

        memory_propositions = []
        memory_embeddings = []

        for memory in cluster["memories"]:
            proposition = memory.get("core_proposition", "")
            embedding = memory.get("embedding")

            if proposition and embedding and isinstance(embedding, list):
                memory_propositions.append(proposition)
                memory_embeddings.append(embedding)

        if not memory_propositions:
            logger.error("")
            return {}, 0.0

        representative_proposition, selected_index, most_similar_belief, max_similarity = self.find_most_similar_memory_to_beliefs(
            user_id, memory_propositions, memory_embeddings
        )
        logger.info(f": '{representative_proposition}'")

        embedding_threshold = 0.9
        existing_belief = None

        if most_similar_belief and max_similarity >= embedding_threshold:

            existing_belief = most_similar_belief
            logger.info(f"embedding '{existing_belief['node_id']}', : {max_similarity:.4f}")
        else:

            logger.info(f"")

        if self.multithreading_config["enabled"]:
            logger.info("")
            s_w, c_w, avg_emotion = self.aggregate_evidence_from_cluster_multithreaded(cluster, representative_proposition)
        else:
            logger.info("")
            s_w, c_w, avg_emotion = self.aggregate_evidence_from_cluster(cluster, representative_proposition)

        if existing_belief:

            relation = self.ai_service.determine_detailed_belief_relationship(
                representative_proposition,
                existing_belief["belief_summary"]
            )

            relation_category = relation.get("relation_category", "")
            if relation_category == "":
                logger.info("''")
                updated_belief, deltaV = self.update_existing_belief(existing_belief, s_w, c_w, avg_emotion, relation, cluster["memories"])
                return updated_belief, deltaV
            else:
                logger.info(f"'{relation_category}'")
                new_belief, deltaV = self.create_new_belief(user_id, representative_proposition, cluster["memories"], s_w, c_w, avg_emotion)
                return new_belief, deltaV
        else:

            new_belief, deltaV = self.create_new_belief(user_id, representative_proposition, cluster["memories"], s_w, c_w, avg_emotion)
            return new_belief, deltaV

    def find_similar_belief(self, user_id: str, proposition: str, proposition_embedding: List[float] = None) -> Optional[Dict[str, Any]]:

        logger.info(f" '{user_id}'  '{proposition[:20]}...' ...")

        try:

            query = {
                "term": {"owner_user_id": user_id}
            }

            response = ES_CLIENT.search(
                index=BELIEFS_INDEX,
                query=query,
                size=5000
            )

            if response["hits"]["total"]["value"] == 0:
                logger.info(f" '{user_id}' ")
                return None

            belief_summaries = []
            belief_objects = []
            belief_embeddings = []

            for hit in response["hits"]["hits"]:
                belief = hit["_source"]
                belief["node_id"] = hit["_id"]
                belief_summary = belief.get("belief_summary", "")
                belief_embedding = belief.get("embedding")

                if belief_summary:
                    belief_summaries.append(belief_summary)
                    belief_objects.append(belief)
                    belief_embeddings.append(belief_embedding if belief_embedding else [])

            if not belief_summaries:
                logger.info(f" '{user_id}' ")
                return None

            if proposition_embedding and all(emb for emb in belief_embeddings):

                logger.info("")
                max_similarity = -1.0
                best_belief_index = 0

                for i, belief_embedding in enumerate(belief_embeddings):
                    if belief_embedding:
                        similarity = self.calculate_cosine_similarity(proposition_embedding, belief_embedding)
                        if similarity > max_similarity:
                            max_similarity = similarity
                            best_belief_index = i

                embedding_threshold = 0.7
                if max_similarity >= embedding_threshold:
                    most_similar_belief = belief_objects[best_belief_index]
                    logger.info(f"embedding '{most_similar_belief['node_id']}', : {max_similarity:.4f}")
                    return most_similar_belief
                else:
                    logger.info(f"")

            logger.info("")
            reranked_results = self.ai_service.rerank_documents(proposition, belief_summaries)

            if not reranked_results:
                logger.info("")
                return None

            top_result = reranked_results[0]
            top_score = top_result["score"]
            top_index = top_result["index"]

            rerank_threshold = 0.2
            if top_score >= rerank_threshold:
                most_similar_belief = belief_objects[top_index]
                logger.info(f" '{most_similar_belief['node_id']}', : {top_score:.4f}")
                return most_similar_belief
            else:
                logger.info(f"")
                return None

        except Exception as e:
            logger.error(f"", exc_info=True)
            return None

    def aggregate_evidence_from_cluster(self, cluster: Dict[str, Any], reference_proposition: str = None) -> Tuple[float, float, Dict[str, float]]:

        logger.info(f" '{cluster['cluster_id']}' ...")

        support_weight = 0.0
        contradict_weight = 0.0

        emotions_with_weights = []
        total_credibility = 0.0

        if reference_proposition is None:

            memory_propositions = [memory.get("core_proposition", "") for memory in cluster["memories"]]
            memory_propositions = [p for p in memory_propositions if p]

            if not memory_propositions:
                logger.warning(f"")
                return 0.0, 0.0, {}

            reference_proposition = memory_propositions[0]

        for memory in cluster["memories"]:

            source = memory.get("source", {})
            credibility = source.get("credibility_score", 0.5)
            total_credibility += credibility

            memory_proposition = memory.get("core_proposition", "")

            if memory_proposition and memory_proposition != reference_proposition:

                relation = self.ai_service.determine_detailed_belief_relationship(memory_proposition, reference_proposition)
                relation_category = relation.get("relation_category", "")
                relation_weight = relation.get("weight", 0.5)
                relation_confidence = relation.get("confidence", 0.5)

                if not isinstance(relation_weight, (int, float)):
                    logger.warning(f"AI returned non-numeric weight: {relation_weight}. Defaulting to 0.5.")
                    relation_weight = 0.5
                if not isinstance(relation_confidence, (int, float)):
                    logger.warning(f"AI returned non-numeric confidence: {relation_confidence}. Defaulting to 0.5.")
                    relation_confidence = 0.5

                if relation_category == "":

                    support_weight += credibility * relation_weight * relation_confidence
                elif relation_category == "":

                    contradict_weight += credibility * relation_weight * relation_confidence
                else:

                    support_weight += credibility * 0.1
            else:

                support_weight += credibility

            emotional_impact = memory.get("emotional_impact", {})

            if isinstance(emotional_impact, dict) and emotional_impact:

                valid_emotion = {}
                for key, value in emotional_impact.items():
                    try:

                        if isinstance(value, (int, float)):
                            valid_emotion[key] = float(value)
                        elif isinstance(value, str):

                            valid_emotion[key] = float(value)
                        else:
                            logger.warning(f" '{key}' : {type(value)},  0.5")
                            valid_emotion[key] = 0.5
                    except (ValueError, TypeError):
                        logger.warning(f" '{key}'  '{value}'  0.5")
                        valid_emotion[key] = 0.5

                if valid_emotion:
                    emotions_with_weights.append((valid_emotion, credibility))
            elif isinstance(emotional_impact, str):
                logger.warning(f" {memory.get('memory_id', 'unknown')} emotional_impact")
            elif emotional_impact:
                logger.warning(f" {memory.get('memory_id', 'unknown')} emotional_impact: {type(emotional_impact)}")

        weighted_emotion = {}
        if emotions_with_weights and total_credibility > 0:

            all_dimensions = set()
            for emotion, _ in emotions_with_weights:
                all_dimensions.update(emotion.keys())

            for dimension in all_dimensions:
                try:
                    weighted_sum = 0.0
                    for emotion, weight in emotions_with_weights:
                        if isinstance(emotion, dict):
                            emotion_value = emotion.get(dimension, 0.0)

                            if isinstance(emotion_value, (int, float)):
                                weighted_sum += float(emotion_value) * float(weight)
                            elif isinstance(emotion_value, str):
                                try:
                                    weighted_sum += float(emotion_value) * float(weight)
                                except ValueError:
                                    logger.warning(f" '{emotion_value}' ")
                            else:
                                logger.warning(f" '{dimension}' : {type(emotion_value)}")
                        else:
                            logger.warning(f"")

                    weighted_emotion[dimension] = weighted_sum / total_credibility if total_credibility > 0 else 0.0
                except Exception as e:
                    logger.error(f" '{dimension}' : {str(e)}")
                    weighted_emotion[dimension] = 0.0

        logger.info(f"")
        return support_weight, contradict_weight, weighted_emotion

    def _process_single_memory_relationship(self, memory_data: Dict[str, Any], reference_proposition: str) -> Dict[str, Any]:

        result = {
            "credibility": 0.0,
            "support_weight": 0.0,
            "contradict_weight": 0.0,
            "emotional_impact": {},
            "error": None
        }

        try:

            source = memory_data.get("source", {})
            credibility = source.get("credibility_score", 0.5)
            result["credibility"] = credibility

            memory_proposition = memory_data.get("core_proposition", "")

            if memory_proposition and memory_proposition != reference_proposition:

                relation = self.ai_service.determine_detailed_belief_relationship(memory_proposition, reference_proposition)
                relation_category = relation.get("relation_category", "")
                relation_weight = relation.get("weight", 0.5)
                relation_confidence = relation.get("confidence", 0.5)

                if not isinstance(relation_weight, (int, float)):
                    logger.warning(f"AI returned non-numeric weight: {relation_weight}. Defaulting to 0.5.")
                    relation_weight = 0.5
                if not isinstance(relation_confidence, (int, float)):
                    logger.warning(f"AI returned non-numeric confidence: {relation_confidence}. Defaulting to 0.5.")
                    relation_confidence = 0.5

                if relation_category == "":
                    result["support_weight"] = credibility * relation_weight * relation_confidence
                elif relation_category == "":
                    result["contradict_weight"] = credibility * relation_weight * relation_confidence
                else:
                    result["support_weight"] = credibility * 0.1
            else:

                result["support_weight"] = credibility

            emotional_impact = memory_data.get("emotional_impact", {})
            if isinstance(emotional_impact, dict) and emotional_impact:

                valid_emotion = {}
                for key, value in emotional_impact.items():
                    try:
                        if isinstance(value, (int, float)):
                            valid_emotion[key] = float(value)
                        elif isinstance(value, str):
                            valid_emotion[key] = float(value)
                        else:
                            logger.warning(f" '{key}' : {type(value)},  0.5")
                            valid_emotion[key] = 0.5
                    except (ValueError, TypeError):
                        logger.warning(f" '{key}'  '{value}'  0.5")
                        valid_emotion[key] = 0.5

                result["emotional_impact"] = valid_emotion

        except Exception as e:
            result["error"] = str(e)
            logger.error(f"")

        return result

    def aggregate_evidence_from_cluster_multithreaded(self, cluster: Dict[str, Any], reference_proposition: str = None) -> Tuple[float, float, Dict[str, float]]:

        logger.info(f" '{cluster['cluster_id']}' ...")

        if reference_proposition is None:
            memory_propositions = [memory.get("core_proposition", "") for memory in cluster["memories"]]
            memory_propositions = [p for p in memory_propositions if p]

            if not memory_propositions:
                logger.warning("")
                return 0.0, 0.0, {}

            reference_proposition = memory_propositions[0]

        total_support_weight = 0.0
        total_contradict_weight = 0.0
        emotions_with_weights = []
        total_credibility = 0.0

        max_workers = self.multithreading_config["max_workers"]
        timeout = self.multithreading_config["timeout"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:

            process_func = partial(self._process_single_memory_relationship, reference_proposition=reference_proposition)

            future_to_memory = {
                executor.submit(process_func, memory): memory
                for memory in cluster["memories"]
            }

            for future in concurrent.futures.as_completed(future_to_memory, timeout=timeout):
                memory = future_to_memory[future]
                try:
                    result = future.result()

                    if result["error"]:
                        logger.error(f": {result['error']}")
                        continue

                    total_support_weight += result["support_weight"]
                    total_contradict_weight += result["contradict_weight"]
                    total_credibility += result["credibility"]

                    if result["emotional_impact"]:
                        emotions_with_weights.append((result["emotional_impact"], result["credibility"]))

                except concurrent.futures.TimeoutError:
                    logger.error(f"")
                except Exception as e:
                    logger.error(f"")

        weighted_emotion = {}
        if emotions_with_weights and total_credibility > 0:

            all_dimensions = set()
            for emotion, _ in emotions_with_weights:
                all_dimensions.update(emotion.keys())

            for dimension in all_dimensions:
                try:
                    weighted_sum = 0.0
                    for emotion, weight in emotions_with_weights:
                        if isinstance(emotion, dict):
                            emotion_value = emotion.get(dimension, 0.0)
                            if isinstance(emotion_value, (int, float)):
                                weighted_sum += float(emotion_value) * float(weight)
                            elif isinstance(emotion_value, str):
                                try:
                                    weighted_sum += float(emotion_value) * float(weight)
                                except ValueError:
                                    logger.warning(f" '{emotion_value}' ")
                            else:
                                logger.warning(f" '{dimension}' : {type(emotion_value)}")
                        else:
                            logger.warning(f"")

                    weighted_emotion[dimension] = weighted_sum / total_credibility if total_credibility > 0 else 0.0
                except Exception as e:
                    logger.error(f" '{dimension}' : {str(e)}")
                    weighted_emotion[dimension] = 0.0

        logger.info(f"")
        return total_support_weight, total_contradict_weight, weighted_emotion

    def update_existing_belief(self, belief: Dict[str, Any], s_w: float, c_w: float, avg_emotion: Dict[str, float], relation: Dict[str, Any], evidence_memories: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], float]:

        logger.info(f" '{belief['node_id']}'...")

        current_veracity = belief.get("veracity_score", 0.0)
        current_confidence = belief.get("confidence", 0.5)
        current_emotion = belief.get("emotional_disposition", {})

        relation_category = relation.get("relation_category", "")
        relation_weight = relation.get("weight", 0.5)

        try:
            agent_traits = self.agent_module.get_agent_traits(belief["owner_user_id"])
            user_trait_score = (agent_traits["skepticism_score"] * 0.5 +
                               agent_traits["verification_threshold"] * 0.3 +
                               (1 - agent_traits["emotional_volatility"]) * 0.2)
        except Exception as e:
            logger.warning(f"")
            user_trait_score = 0.5

        delta_v_raw = s_w - c_w

        if relation_category == "":
            new_veracity = current_veracity + delta_v_raw * relation_weight*10
        elif relation_category == "":

            refutation_sensitivity = 1.0 + 2.0 * (1 - user_trait_score)
            new_veracity = current_veracity - delta_v_raw * relation_weight * 10 * refutation_sensitivity
        else:
            new_veracity = current_veracity + delta_v_raw * 0.1

        new_veracity = max(0.0, min(1.0, new_veracity))

        evidence_strength = s_w + c_w
        relation_confidence = relation.get("confidence", 0.5)

        effective_strength = evidence_strength * relation_confidence

        if relation_category == "":

            confidence_gain = (1 - current_confidence) * effective_strength * relation_weight
            new_confidence = min(current_confidence + confidence_gain,1)
        elif relation_category == "":

            confidence_loss = current_confidence * effective_strength * relation_weight*3
            new_confidence = max(0,current_confidence - confidence_loss)
        else:

            weak_change = effective_strength * relation_weight * 0.02
            if current_confidence > 0.5:
                new_confidence = current_confidence - weak_change * 0.5
            else:
                new_confidence = current_confidence + weak_change * 0.5

        new_confidence = max(0.05, min(0.95, new_confidence))

        try:
            agent_traits = self.agent_module.get_agent_traits(belief["owner_user_id"])
            emotional_volatility = agent_traits.get("emotional_volatility", 0.5) if agent_traits else 0.5
        except Exception as e:
            logger.warning(f" '{belief['owner_user_id']}' : {e} 0.5")
            emotional_volatility = 0.5

        new_emotion = {}
        for dimension in set(list(current_emotion.keys()) + list(avg_emotion.keys())):
            current_value = current_emotion.get(dimension, 0.0)
            new_value = avg_emotion.get(dimension, 0.0)

            weight_current = current_confidence
            weight_new = emotional_volatility
            total_weight = weight_current + weight_new

            if total_weight > 0:
                new_emotion[dimension] = (current_value * weight_current + new_value * weight_new) / total_weight
            else:
                new_emotion[dimension] = new_value

        new_memory_ids = [memory.get("memory_id", memory.get("_id", "unknown")) for memory in evidence_memories]
        new_memory_ids = [mem_id for mem_id in new_memory_ids if mem_id != "unknown"]
        existing_memory_ids = belief.get("evidence_memory_ids", [])
        updated_memory_ids = list(set(existing_memory_ids + new_memory_ids))

        update_doc = {
            "veracity_score": new_veracity,
            "confidence": new_confidence,
            "emotional_disposition": new_emotion,
            "evidence_memory_ids": updated_memory_ids
        }

        ES_CLIENT.update(
            index=BELIEFS_INDEX,
            id=belief["node_id"],
            doc=update_doc,
            refresh=True
        )

        updated_belief = belief.copy()
        updated_belief.update(update_doc)

        relation_type = relation.get("relation_type", "")
        logger.info(f" '{belief['node_id']}'  (: {relation_category}/{relation_type}, : {relation_weight:.2f}):")
        logger.info(f"")
        logger.info(f"")

        return updated_belief, new_veracity - current_veracity

    def create_new_belief(self, user_id: str, belief_summary: str, evidence_memories: List[Dict[str, Any]], s_w: float, c_w: float, emotion: Dict[str, float]) -> Tuple[Dict[str, Any], float]:

        logger.info(f" '{user_id}' : '{belief_summary[:30]}...'")

        node_id = f"belief_{user_id}_{uuid.uuid4().hex[:8]}"

        evidence_strength = s_w + c_w
        if evidence_strength > 0:

            support_ratio = s_w / evidence_strength
            initial_veracity = support_ratio
        else:

            initial_veracity = 0.5

        initial_veracity = max(0.05, min(0.95, initial_veracity))

        if evidence_strength > 0:

            evidence_difference = abs(s_w - c_w)

            difference_ratio = evidence_difference / evidence_strength

            import math
            strength_factor = math.tanh(evidence_strength / 2.0)

            base_confidence = 0.5 + (difference_ratio * strength_factor * 0.4)

            initial_confidence = max(0.1, min(0.9, base_confidence))
        else:

            initial_confidence = 0.5

        try:
            agent_traits = self.agent_module.get_agent_traits(user_id)
            emotional_volatility = agent_traits.get("emotional_volatility", 0.5) if agent_traits else 0.5
        except Exception as e:
            logger.warning(f" '{user_id}' : {e} 0.5")
            emotional_volatility = 0.5

        adjusted_emotion = {}
        for dimension, value in emotion.items():
            adjusted_emotion[dimension] = value * emotional_volatility

        evidence_memory_ids = [memory.get("memory_id", memory.get("_id", "unknown")) for memory in evidence_memories]
        evidence_memory_ids = [mem_id for mem_id in evidence_memory_ids if mem_id != "unknown"]

        belief_embedding = self.ai_service.get_embedding(belief_summary)

        belief_doc = {
            "owner_user_id": user_id,
            "belief_summary": belief_summary,
            "embedding": belief_embedding,
            "veracity_score": initial_veracity,
            "confidence": initial_confidence,
            "emotional_disposition": adjusted_emotion,
            "evidence_memory_ids": evidence_memory_ids,
            "relation_edges": []
        }

        ES_CLIENT.index(index=BELIEFS_INDEX, id=node_id, document=belief_doc, refresh=True)

        if self.multithreading_config["enabled"]:
            logger.info("")
            self.establish_belief_relationships_multithreaded(user_id, node_id, belief_summary)
        else:
            logger.info("")
            self.establish_belief_relationships(user_id, node_id, belief_summary)

        belief_doc["node_id"] = node_id

        logger.info(f" '{node_id}':")
        logger.info(f"")
        logger.info(f"")

        return belief_doc, initial_veracity

    def _process_single_belief_relationship(self, belief_summary: str, existing_belief_data: Dict[str, Any]) -> Dict[str, Any]:

        existing_belief_id = existing_belief_data["id"]
        existing_belief_summary = existing_belief_data["summary"]

        result = {
            "existing_belief_id": existing_belief_id,
            "relation_a_to_b": None,
            "relation_b_to_a": None,
            "error": None
        }

        try:

            try:
                relation_a_to_b = self.ai_service.determine_detailed_belief_relationship(belief_summary, existing_belief_summary)

                if isinstance(relation_a_to_b, str):
                    logger.warning(f"")
                    relation_a_to_b = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}
                elif not isinstance(relation_a_to_b, dict):
                    logger.warning(f"")
                    relation_a_to_b = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}

                result["relation_a_to_b"] = relation_a_to_b
            except Exception as e:
                logger.error(f"")
                result["relation_a_to_b"] = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}

            try:
                relation_b_to_a = self.ai_service.determine_detailed_belief_relationship(existing_belief_summary, belief_summary)

                if isinstance(relation_b_to_a, str):
                    logger.warning(f"")
                    relation_b_to_a = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}
                elif not isinstance(relation_b_to_a, dict):
                    logger.warning(f"")
                    relation_b_to_a = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}

                result["relation_b_to_a"] = relation_b_to_a
            except Exception as e:
                logger.error(f"")
                result["relation_b_to_a"] = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}

        except Exception as e:
            result["error"] = str(e)
            logger.error(f"")

        return result

    def establish_belief_relationships_multithreaded(self, user_id: str, new_belief_id: str, belief_summary: str) -> None:

        logger.info(f" '{new_belief_id}' ...")

        try:
            query = {
                "bool": {
                    "must": [
                        {"term": {"owner_user_id": user_id}},
                        {"bool": {"must_not": {"term": {"_id": new_belief_id}}}}
                    ]
                }
            }

            response = ES_CLIENT.search(
                index=BELIEFS_INDEX,
                query=query,
                size=10000,
                _source=["belief_summary"]
            )

            if response["hits"]["total"]["value"] == 0:
                logger.info(f" '{user_id}' ")
                return

            existing_beliefs_data = []
            for hit in response["hits"]["hits"]:
                existing_beliefs_data.append({
                    "id": hit["_id"],
                    "summary": hit["_source"]["belief_summary"]
                })

            logger.info(f"")

            relation_edges = []
            max_workers = self.multithreading_config["max_workers"]
            timeout = self.multithreading_config["timeout"]

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:

                process_func = partial(self._process_single_belief_relationship, belief_summary)

                future_to_belief = {
                    executor.submit(process_func, belief_data): belief_data
                    for belief_data in existing_beliefs_data
                }

                for future in concurrent.futures.as_completed(future_to_belief, timeout=timeout):
                    belief_data = future_to_belief[future]
                    try:
                        result = future.result()

                        if result["error"]:
                            logger.error(f" {belief_data['id']} : {result['error']}")
                            continue

                        relation_a_to_b = result["relation_a_to_b"]
                        if relation_a_to_b and relation_a_to_b.get("relation_category") != "":
                            edge_out = {
                                "target_node_id": belief_data["id"],
                                "relation_category": relation_a_to_b.get("relation_category", ""),
                                "relation_type": relation_a_to_b.get("relation_type"),
                                "weight": float(relation_a_to_b.get("weight", 0.0)),
                                "confidence": float(relation_a_to_b.get("confidence", 0.0))
                            }
                            relation_edges.append(edge_out)
                            logger.info(f" '{new_belief_id}' -{edge_out['relation_category']}/{edge_out['relation_type']}-> '{belief_data['id']}' (: {edge_out['weight']:.2f}, : {edge_out['confidence']:.2f})")

                        relation_b_to_a = result["relation_b_to_a"]
                        if relation_b_to_a and relation_b_to_a.get("relation_category") != "":
                            edge_in = {
                                "target_node_id": new_belief_id,
                                "relation_category": relation_b_to_a.get("relation_category", ""),
                                "relation_type": relation_b_to_a.get("relation_type"),
                                "weight": float(relation_b_to_a.get("weight", 0.0)),
                                "confidence": float(relation_b_to_a.get("confidence", 0.0))
                            }

                            with self._thread_lock:
                                existing_belief_res = ES_CLIENT.get(index=BELIEFS_INDEX, id=belief_data["id"])
                                existing_edges = existing_belief_res["_source"].get("relation_edges", [])
                                existing_edges.append(edge_in)

                                ES_CLIENT.update(
                                    index=BELIEFS_INDEX,
                                    id=belief_data["id"],
                                    doc={"relation_edges": existing_edges},
                                    refresh=True
                                )

                            logger.info(f" '{belief_data['id']}' -{edge_in['relation_category']}/{edge_in['relation_type']}-> '{new_belief_id}' (: {edge_in['weight']:.2f}, : {edge_in['confidence']:.2f})")

                    except concurrent.futures.TimeoutError:
                        logger.error(f" {belief_data['id']} ")
                    except Exception as e:
                        logger.error(f" {belief_data['id']} : {e}")

            if relation_edges:
                ES_CLIENT.update(
                    index=BELIEFS_INDEX,
                    id=new_belief_id,
                    doc={"relation_edges": relation_edges},
                    refresh=True
                )

                logger.info(f" '{new_belief_id}'  {len(relation_edges)} ")
            else:
                logger.info(f" '{new_belief_id}' ")

        except Exception as e:
            logger.error(f"", exc_info=True)

    def establish_belief_relationships(self, user_id: str, new_belief_id: str, belief_summary: str) -> None:

        logger.info(f" '{new_belief_id}' ...")

        try:
            query = {
                "bool": {
                    "must": [
                        {"term": {"owner_user_id": user_id}},
                        {"bool": {"must_not": {"term": {"_id": new_belief_id}}}}
                    ]
                }
            }

            response = ES_CLIENT.search(
                index=BELIEFS_INDEX,
                query=query,
                size=10000,
                _source=["belief_summary"]
            )

            if response["hits"]["total"]["value"] == 0:
                logger.info(f" '{user_id}' ")
                return

            relation_edges = []
            for hit in response["hits"]["hits"]:
                existing_belief_id = hit["_id"]
                existing_belief_summary = hit["_source"]["belief_summary"]

                try:
                    relation_a_to_b = self.ai_service.determine_detailed_belief_relationship(belief_summary, existing_belief_summary)

                    if isinstance(relation_a_to_b, str):
                        logger.warning(f"")
                        relation_a_to_b = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}
                    elif not isinstance(relation_a_to_b, dict):
                        logger.warning(f"")
                        relation_a_to_b = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}

                    relation_category_a_to_b = relation_a_to_b.get("relation_category", "")
                    relation_type_a_to_b = relation_a_to_b.get("relation_type")
                    weight_a_to_b = float(relation_a_to_b.get("weight", 0.0))
                    confidence_a_to_b = float(relation_a_to_b.get("confidence", 0.0))
                except Exception as e:
                    logger.error(f"")
                    relation_category_a_to_b = ""
                    relation_type_a_to_b = None
                    weight_a_to_b = 0.0
                    confidence_a_to_b = 0.0

                try:
                    relation_b_to_a = self.ai_service.determine_detailed_belief_relationship(existing_belief_summary, belief_summary)

                    if isinstance(relation_b_to_a, str):
                        logger.warning(f"")
                        relation_b_to_a = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}
                    elif not isinstance(relation_b_to_a, dict):
                        logger.warning(f"")
                        relation_b_to_a = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}
                except Exception as e:
                    logger.error(f"")
                    relation_b_to_a = {"relation_category": "", "relation_type": None, "weight": 0.0, "confidence": 0.0}

                relation_category_b_to_a = relation_b_to_a.get("relation_category", "")
                relation_type_b_to_a = relation_b_to_a.get("relation_type")
                try:
                    weight_b_to_a = float(relation_b_to_a.get("weight", 0.0))
                    confidence_b_to_a = float(relation_b_to_a.get("confidence", 0.0))
                except (ValueError, TypeError):
                    logger.warning(f"")
                    weight_b_to_a = 0.0
                    confidence_b_to_a = 0.0

                if relation_category_a_to_b != "" :

                    edge_out = {
                        "target_node_id": existing_belief_id,
                        "relation_category": relation_category_a_to_b,
                        "relation_type": relation_type_a_to_b,
                        "weight": weight_a_to_b,
                        "confidence": confidence_a_to_b
                    }
                    relation_edges.append(edge_out)
                    logger.info(f" '{new_belief_id}' -{relation_category_a_to_b}/{relation_type_a_to_b}-> '{existing_belief_id}' (: {weight_a_to_b:.2f}, : {confidence_a_to_b:.2f})")

                if relation_category_b_to_a != "" :

                    edge_in = {
                        "target_node_id": new_belief_id,
                        "relation_category": relation_category_b_to_a,
                        "relation_type": relation_type_b_to_a,
                        "weight": weight_b_to_a,
                        "confidence": confidence_b_to_a
                    }

                    existing_belief_res = ES_CLIENT.get(index=BELIEFS_INDEX, id=existing_belief_id)
                    existing_edges = existing_belief_res["_source"].get("relation_edges", [])
                    existing_edges.append(edge_in)

                    ES_CLIENT.update(
                        index=BELIEFS_INDEX,
                        id=existing_belief_id,
                        doc={"relation_edges": existing_edges},
                        refresh=True
                    )

                    logger.info(f" '{existing_belief_id}' -{relation_category_b_to_a}/{relation_type_b_to_a}-> '{new_belief_id}' (: {weight_b_to_a:.2f}, : {confidence_b_to_a:.2f})")

            if relation_edges:
                ES_CLIENT.update(
                    index=BELIEFS_INDEX,
                    id=new_belief_id,
                    doc={"relation_edges": relation_edges},
                    refresh=True
                )

                logger.info(f" '{new_belief_id}'  {len(relation_edges)} ")
            else:
                logger.info(f" '{new_belief_id}' ")

        except Exception as e:
            logger.error(f"", exc_info=True)

    def trigger_verification_action(self, user_id: str, belief_to_verify: Dict[str, Any]) -> Dict[str, Any]:

        logger.info(f" '{user_id}'  '{belief_to_verify['node_id']}' ...")

        try:

            topic_paths = Config.get_topic_data_paths()
            search_json_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), topic_paths['search_file'])
            with open(search_json_path, 'r', encoding='utf-8') as file:
                data = json.load(file)

            total_entries = len(data)
            selected_indices = random.sample(range(total_entries), 2)

            selected_items = [data[i] for i in selected_indices]
            selected_statements = [item["content"] for item in selected_items]

            search_query = selected_items[0]["title"]

            logger.info(f"")
            logger.info("")
            for i, statement in enumerate(selected_statements, 1):
                logger.info(f"{i}. {statement}")

            content = f"Search results for: {search_query}\n" + "\n".join(selected_statements)
        except Exception as e:
            logger.warning(f"")

            search_query = ""
            content = f"Searching for: {search_query}\n1\n2"

        search_action = {
            "user_id": user_id,
            "type": "READ_POST",
            "content": content,
            "source": {
                "credibility_score": 0.9,
                "search_query": search_query,
                "verification_for": belief_to_verify["node_id"]
            },
            "timestamp": datetime.datetime.now(datetime.timezone.utc)
        }

        logger.info(f": '{search_query}'")

        try:
            if self._engine_instance is not None:
                logger.info("")
                self._engine_instance.add_verification_action_to_queue(search_action)
                logger.info("")
            else:
                logger.warning("")
        except Exception as e:
            logger.error(f"")

        return search_action

    def propagate_belief_changes(self, updated_belief: Dict[str, Any], deltaV: float,user_id) -> List[Dict[str, Any]]:

        logger.info(f" '{updated_belief['node_id']}'  {deltaV}...")

        affected_beliefs = []
        current_traits = self.agent_module.get_agent_traits(user_id)

        skepticism_score = current_traits["skepticism_score"]
        verification_threshold =  current_traits["verification_threshold"]
        emotional_volatility= current_traits["emotional_volatility"]

        trait_score = (skepticism_score * 0.5 + verification_threshold * 0.3 +
                          (1 - emotional_volatility) * 0.2)

        relation_edges = updated_belief.get("relation_edges", [])
        if not relation_edges:
            logger.info(f" '{updated_belief['node_id']}' ")
            return affected_beliefs

        for edge in relation_edges:
            target_node_id = edge.get("target_node_id")
            relation_category = edge.get("relation_category")
            relation_type = edge.get("relation_type")
            edge_weight = edge.get("weight", 0.5)

            if not target_node_id or not relation_category:
                continue

            try:

                target_belief_response = ES_CLIENT.get(index=BELIEFS_INDEX, id=target_node_id)
                target_belief = target_belief_response["_source"]
                target_belief["node_id"] = target_node_id

                propagation_factor = 0.0

                if relation_category == "":

                    if relation_type in ["imply", "is_prerequisite_for"]:
                        propagation_factor = self.belief_config["propagation_factor_imply"]
                    elif relation_type in ["causes", "is_reason_for"]:
                        propagation_factor = self.belief_config["propagation_factor_causes"]
                    elif relation_type == "is_evidence_for":
                        propagation_factor = self.belief_config["propagation_factor_evidence"]
                    elif relation_type == "is_example_of":
                        propagation_factor = self.belief_config["propagation_factor_example"]
                    else:
                        propagation_factor = self.belief_config["propagation_factor_correlates"]

                elif relation_category == "":

                    if relation_type in ["excludes", "is_incompatible_with"]:
                        propagation_factor = self.belief_config["propagation_factor_excludes"]
                    elif relation_type == "is_counter_evidence_to":
                        propagation_factor = self.belief_config["propagation_factor_counter_evidence"]
                    elif relation_type in ["diminishes", "weakens"]:
                        propagation_factor = self.belief_config["propagation_factor_diminishes"]
                    else:
                        propagation_factor = self.belief_config["propagation_factor_exception"]

                if propagation_factor < 0:

                    trait_multiplier = (1 - trait_score) * 4
                else:

                    trait_multiplier = (1 - trait_score) * 3

                propagated_deltaV = deltaV * propagation_factor * edge_weight * trait_multiplier

                if abs(propagated_deltaV) > self.belief_config["propagation_threshold"]:

                    current_veracity = target_belief.get("veracity_score", 0.0)
                    current_confidence = target_belief.get("confidence", 0.5)

                    edge_confidence = edge.get("confidence", 0.5)
                    weighted_deltaV = propagated_deltaV * edge_confidence

                    resistance_factor = current_veracity*current_veracity*current_confidence * (1 - self.belief_config["resistance_factor"])
                    adjusted_deltaV = weighted_deltaV * resistance_factor

                    new_veracity = current_veracity + adjusted_deltaV

                    new_veracity = max(0.0, min(1.0, new_veracity))

                    current_veracity_centered = current_veracity - 0.5
                    if (current_veracity_centered * adjusted_deltaV) >= 0:

                        confidence_gain = (1 - current_confidence) * 0.08 * abs(adjusted_deltaV) * edge_confidence
                        confidence_change = confidence_gain
                    else:

                        confidence_loss = current_confidence * 0.12 * abs(adjusted_deltaV) * edge_confidence
                        confidence_change = -confidence_loss

                    new_confidence = current_confidence + confidence_change

                    new_confidence = max(0.05, min(0.95, new_confidence))

                    update_doc = {
                        "veracity_score": new_veracity,
                        "confidence": new_confidence
                    }

                    ES_CLIENT.update(
                        index=BELIEFS_INDEX,
                        id=target_node_id,
                        doc=update_doc,
                        refresh=True
                    )

                    target_belief.update(update_doc)
                    affected_beliefs.append(target_belief)

                    logger.info(f" '{target_node_id}'  (: {relation_category}/{relation_type}, : {edge_weight:.2f}):")
                    logger.info(f"")
                    logger.info(f"")

            except Exception as e:
                logger.error(f" '{target_node_id}' : {e}", exc_info=True)

        return affected_beliefs

    def get_agent_beliefs(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:

        try:
            query = {
                "term": {"owner_user_id": user_id}
            }

            response = ES_CLIENT.search(
                index=BELIEFS_INDEX,
                query=query,
                size=limit
            )

            beliefs = []
            for hit in response['hits']['hits']:
                belief = hit['_source']
                belief['node_id'] = hit['_id']
                beliefs.append(belief)

            return beliefs

        except Exception as e:
            logger.error(f" '{user_id}' : {e}", exc_info=True)
            return []

    def get_belief_by_id(self, belief_id: str) -> Optional[Dict[str, Any]]:

        try:
            response = ES_CLIENT.get(index=BELIEFS_INDEX, id=belief_id)
            belief = response['_source']
            belief['node_id'] = belief_id
            return belief
        except Exception as e:
            logger.error(f" '{belief_id}' : {e}", exc_info=True)
            return None
