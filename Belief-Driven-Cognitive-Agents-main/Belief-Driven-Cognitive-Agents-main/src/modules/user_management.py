
import logging
import os
import json
import random
import time
from typing import Dict, List, Any
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.database import ES_CLIENT
from config.config import Config

logger = logging.getLogger("UserManagement")

class UserManagementModule:

    def __init__(self, engine):

        self.engine = engine
        logger.info("UserManagementModule initialized.")

    def _load_beliefs_data(self) -> List[Dict[str, Any]]:

        try:
            topic_paths = Config.get_topic_data_paths()
            beliefs_file_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                topic_paths['belief_file']
            )
            with open(beliefs_file_path, 'r', encoding='utf-8') as file:
                return json.load(file)
        except Exception as e:
            logger.error(f"")
            return []

    def _add_followers_for_intellectuals(self, intellectual_ids: List[str]):

        logger.info(f"")

        try:
            all_user_ids = self.engine.agent_module.get_all_agent_ids()
            potential_followers = [uid for uid in all_user_ids if uid not in intellectual_ids]

            if not potential_followers:
                logger.warning("")
                return

            logger.info(f"")

        except Exception as e:
            logger.error(f"")
            return

        for intellectual_id in intellectual_ids:
            try:

                target_followers = len(potential_followers) // 2

                num_followers = min(max(target_followers, 5), len(potential_followers))

                selected_followers = random.sample(potential_followers, num_followers)

                logger.info(f"")

                successful_follows = 0
                for follower_id in selected_followers:
                    try:

                        self.engine.agent_module.update_user_follow(follower_id, intellectual_id, follow=True)
                        successful_follows += 1

                    except Exception as e:
                        logger.warning(f"")
                        continue

                logger.info(f"")

            except Exception as e:
                logger.error(f"")

        logger.info("")

    def _build_belief_relations_for_user(self, user_id: str, belief_ids: List[str]):

        logger.info(f"")

        beliefs = {}
        for belief_id in belief_ids:
            try:
                belief_doc = ES_CLIENT.get(index="beliefs", id=belief_id)["_source"]
                beliefs[belief_id] = belief_doc
            except Exception as e:
                logger.error(f"")
                continue

        for i, belief1_id in enumerate(belief_ids):
            if belief1_id not in beliefs:
                continue

            belief1 = beliefs[belief1_id]

            for j, belief2_id in enumerate(belief_ids):
                if i == j or belief2_id not in beliefs:
                    continue

                belief2 = beliefs[belief2_id]

                try:
                    relation_info = None
                    try:

                        relation_info = self.engine.ai_service.determine_detailed_belief_relationship(
                            belief1["belief_summary"], belief2["belief_summary"])
                        logger.debug(f"")
                    except Exception as e:
                        logger.warning(f"")

                        relation_category = random.choice(["", "", ""])
                        if relation_category == "":
                            relation_type = random.choice(["/", "", "", ""])
                            weight = round(random.uniform(0.5, 1.0), 2)
                        elif relation_category == "":
                            relation_type = random.choice(["", "", ""])
                            weight = round(random.uniform(0.5, 1.0), 2)
                        else:
                            relation_type = None
                            weight = 0.0

                        relation_info = {
                            "relation_category": relation_category,
                            "relation_type": relation_type,
                            "weight": weight,
                            "confidence": round(random.uniform(0.5, 1.0), 2),
                            "explanation": ""
                        }

                    if relation_info.get("relation_category") == "" or not relation_info.get("relation_type"):
                        logger.debug(f"")
                        continue

                    relation_type = relation_info["relation_type"]
                    relation_strength = relation_info["weight"]

                    new_edge = {
                        "target_node_id": belief2_id,
                        "relation_type": relation_type,
                        "relation_category": relation_info["relation_category"],
                        "weight": relation_strength,
                        "confidence": relation_info["confidence"],
                        "explanation": relation_info["explanation"]
                    }

                    current_edges = belief1.get("relation_edges", [])
                    current_edges.append(new_edge)

                    ES_CLIENT.update(
                        index="beliefs",
                        id=belief1_id,
                        doc={"relation_edges": current_edges}
                    )

                    logger.debug(f"")

                except Exception as e:
                    logger.error(f"")

        logger.info(f"")

    def _add_beliefs_for_user(self, user_id: str, beliefs_data: List[Dict[str, Any]], is_intellectual: bool = True):

        logger.info(f"")

        base_timestamp = int(time.time() * 1000)

        num_beliefs = random.randint(8, 10)

        if len(beliefs_data) < num_beliefs:
            chosen_beliefs = random.sample(range(1, len(beliefs_data) + 1), len(beliefs_data))
        else:
            chosen_beliefs = random.sample(range(1, len(beliefs_data) + 1), num_beliefs)

        user_belief_ids = []

        for i, belief_idx in enumerate(chosen_beliefs):
            belief = next((b for b in beliefs_data if b["id"] == belief_idx), None)
            if not belief:
                continue

            belief_id = f"belief_{user_id}_{base_timestamp}_{i}"

            if is_intellectual:

                source_weights = {"proposition": 0.7, "oppositional_view": 0.2, "vernacular_saying": 0.1}
            else:

                source_weights = {"proposition": 0.1, "oppositional_view": 0.2, "vernacular_saying": 0.7}

            sources = list(source_weights.keys())
            weights = list(source_weights.values())
            belief_source = random.choices(sources, weights=weights, k=1)[0]

            belief_summary = belief[belief_source]

            if is_intellectual:

                if belief_source == "proposition":
                    veracity_score = random.uniform(0.6, 1.0)
                    confidence = random.uniform(0.6, 0.9)
                else:
                    veracity_score = random.uniform(0.4, 0.9)
                    confidence = random.uniform(0.5, 0.8)
            else:

                if belief_source == "proposition":
                    veracity_score = random.uniform(0.4, 0.8)
                    confidence = random.uniform(0.4, 0.7)
                else:
                    veracity_score = random.uniform(0.2, 0.7)
                    confidence = random.uniform(0.3, 0.6)

            try:
                emotional_disposition = self.engine.ai_service.analyze_emotional_impact(belief_summary)
                logger.debug(f"'{belief_summary[:30]}...'")

                required_emotions = ["joy", "sadness", "anger", "fear", "surprise", "trust", "disgust", "anticipation"]
                for emotion in required_emotions:
                    if emotion not in emotional_disposition:
                        emotional_disposition[emotion] = 0.5

                    emotional_disposition[emotion] = max(0.0, min(1.0, float(emotional_disposition[emotion])))
                    emotional_disposition[emotion] = round(emotional_disposition[emotion], 2)

            except Exception as e:
                logger.warning(f"")

                emotional_disposition = {
                    "joy": round(random.uniform(0, 1), 2),
                    "sadness": round(random.uniform(0, 1), 2),
                    "anger": round(random.uniform(0, 1), 2),
                    "fear": round(random.uniform(0, 1), 2),
                    "surprise": round(random.uniform(0, 1), 2),
                    "trust": round(random.uniform(0, 1), 2),
                    "disgust": round(random.uniform(0, 1), 2),
                    "anticipation": round(random.uniform(0, 1), 2)
                }

            try:
                embedding = self.engine.ai_service.get_embedding(belief_summary)
                logger.debug(f"'{belief_summary[:30]}...'")
            except Exception as e:
                logger.warning(f"")
                embedding = [random.uniform(-1, 1) for _ in range(4096)]

            belief_doc = {
                "node_id": belief_id,
                "owner_user_id": user_id,
                "belief_summary": belief_summary,
                "embedding": embedding,
                "veracity_score": veracity_score,
                "confidence": confidence,
                "emotional_disposition": emotional_disposition,
                "evidence_memory_ids": [],
                "relation_edges": []
            }

            try:

                ES_CLIENT.index(index="beliefs", id=belief_id, document=belief_doc)
                user_belief_ids.append(belief_id)
                logger.debug(f"")
            except Exception as e:
                logger.error(f"")

        logger.info(f"")

        if len(user_belief_ids) > 1:
            self._build_belief_relations_for_user(user_id, user_belief_ids)

        return user_belief_ids

    def add_intellectual_users(self, num_intellectuals: int, start_user_id: int = None) -> List[str]:

        logger.info(f"")

        beliefs_data = self._load_beliefs_data()
        if not beliefs_data:
            logger.error("")

        if start_user_id is None:
            try:
                all_user_ids = self.engine.agent_module.get_all_agent_ids()

                max_id = 0
                for user_id in all_user_ids:
                    if user_id.startswith("user_"):
                        try:
                            num = int(user_id.split("_")[1])
                            max_id = max(max_id, num)
                        except (IndexError, ValueError):
                            continue
                start_user_id = max_id + 1
            except Exception as e:
                logger.warning(f"")
                start_user_id = 1000

        new_user_ids = []

        for i in range(num_intellectuals):
            user_id = f"user_{start_user_id + i}"

            ocean_personality = {
                "O": round(random.uniform(0.6, 0.9), 2),
                "C": round(random.uniform(0.5, 0.9), 2),
                "E": round(random.uniform(0.2, 0.8), 2),
                "A": round(random.uniform(0.3, 0.8), 2),
                "N": round(random.uniform(0.2, 0.7), 2)
            }

            cognitive_traits = {
                "skepticism_score": round(random.uniform(0.6, 0.9), 2),
                "verification_threshold": round(random.uniform(0.6, 0.9), 2),
                "emotional_volatility": round(random.uniform(0.2, 0.7), 2),
                "is_intellectual": True
            }

            user_data = {
                "user_id": user_id,
                "user_group": "intellectual",
                "ocean_personality": ocean_personality,
                "cognitive_traits": cognitive_traits,
                "followed_posts": [],
                "followed_users": [],
                "followers": [],
                "posts": [],
                "comments": []
            }

            try:

                ES_CLIENT.index(index="agents", id=user_id, document=user_data)
                new_user_ids.append(user_id)
                logger.info(f"")

                if beliefs_data:
                    self._add_beliefs_for_user(user_id, beliefs_data, is_intellectual=True)

            except Exception as e:
                logger.error(f"")

        if new_user_ids:
            self._add_followers_for_intellectuals(new_user_ids)

        try:
            ES_CLIENT.indices.refresh(index="beliefs")
            ES_CLIENT.indices.refresh(index="agents")
            logger.info("")
        except Exception as e:
            logger.warning(f"")

        logger.info(f"")
        return new_user_ids
