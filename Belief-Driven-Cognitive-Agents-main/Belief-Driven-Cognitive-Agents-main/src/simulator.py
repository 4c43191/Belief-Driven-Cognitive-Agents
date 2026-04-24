import logging
import random
import datetime
import uuid
from typing import Dict, List, Any, Optional
from queue import Queue
from .modules.agent_module import AgentModule
from .modules.content_module import ContentModule
from .engine import Engine
from config.config import Config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Simulator")

class Simulator:
    def __init__(self, engine: Engine, agent_module: AgentModule, content_module: ContentModule):
        self.engine = engine
        self.agent_module = agent_module
        self.content_module = content_module
        self.event_queue = Queue()
        self.current_round = 1
        self.total_rounds = 1
        sim_config = Config.get_simulation_config()
        self.initial_bias_strength = sim_config.get('initial_bias_strength', 1.0)
        logger.info(f"Simulator initialized with initial_bias_strength={self.initial_bias_strength}.")

    def generate_random_action(self, user_id: str) -> Dict[str, Any]:
        agent_traits = self.agent_module.get_agent_traits(user_id)
        action_prob_config = Config.get_action_probability_config()
        action_probabilities = {
            "READ_POST": action_prob_config["read_post"],
            "CREATE_COMMENT": action_prob_config["create_comment"],
            "CREATE_REPLY": action_prob_config["create_reply"],
            "CREATE_POST": action_prob_config["create_post"]
        }
        if agent_traits and "ocean_personality" in agent_traits:
            extraversion = agent_traits["ocean_personality"].get("extraversion", 0.5)
            action_probabilities["CREATE_POST"] += (extraversion - 0.5) * 0.1
            action_probabilities["CREATE_COMMENT"] += (extraversion - 0.5) * 0.1
            action_probabilities["READ_POST"] -= (extraversion - 0.5) * 0.2
            total = sum(action_probabilities.values())
            for key in action_probabilities:
                action_probabilities[key] /= total
        action_type = random.choices(
            list(action_probabilities.keys()),
            weights=list(action_probabilities.values()),
            k=1
        )[0]

        action_payload = {
            "type": action_type,
            "user_id": user_id,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

        if action_type == "CREATE_POST":

            belief_id = self.get_random_belief_id(user_id)
            post_content = self.engine.ai_service.generate_post_content(user_id, belief_id, agent_traits)
            action_payload.update({
                "content": post_content,
                "target_id": f"post_{uuid.uuid4().hex[:8]}",
                "source": {
                    "credibility_score": self.content_module.calculate_content_credibility_score(author_id=user_id)
                }
            })
        elif action_type == "READ_POST":
            posts = self.content_module.get_random_posts(1)
            if not posts:
                logger.warning("")
                return self.generate_random_action(user_id)
            post = posts[0]
            action_payload.update({
                "content": post.get("content", ""),
                "target_id": post.get("post_id"),
                "target_author_id": post.get("author_id"),
                "source": {
                    "credibility_score": self.content_module.calculate_content_credibility_score(post_id=post.get("post_id"))
                }
            })
        elif action_type == "CREATE_COMMENT":
            posts = self.content_module.get_random_posts(1)
            if not posts:
                logger.warning("")
                return self.generate_random_action(user_id)
            post = posts[0]
            post_content = post.get("content", "")

            belief_id = self.get_random_belief_id(user_id, reference_content=post_content)
            comment_content = self.engine.ai_service.generate_comment_content(user_id, belief_id, post_content, agent_traits)
            action_payload.update({
                "content": comment_content,
                "target_id": post.get("post_id"),
                "target_author_id": post.get("author_id"),
                "source": {
                    "credibility_score": self.content_module.calculate_content_credibility_score(post_id=post.get("post_id"))
                }
            })
        elif action_type == "CREATE_REPLY":
            comments = self.content_module.get_random_comments(1)
            if not comments:
                logger.warning("")

                action_payload['type'] = "CREATE_COMMENT"
                return self.generate_random_action(user_id)

            comment = comments[0]
            comment_content = comment.get("content", "")

            belief_id = self.get_random_belief_id(user_id, reference_content=comment_content)
            reply_content = self.engine.ai_service.generate_reply_content(user_id, belief_id, comment_content, agent_traits)
            action_payload.update({
                "content": reply_content,
                "target_id": comment.get("comment_id"),
                "target_author_id": comment.get("author_id"),
                "source": {
                    "credibility_score": self.content_module.calculate_content_credibility_score(post_id=comment.get("post_id"))
                }
            })
        return action_payload

    def add_event_to_queue(self, event: Dict[str, Any]) -> None:
        self.event_queue.put(event)
        logger.info(f"Added {event['type']} event for user {event['user_id']} to queue. Queue size: {self.event_queue.qsize()}")

    def process_event_queue(self) -> None:
        while not self.event_queue.empty():
            event = self.event_queue.get()
            logger.info(f"Processing event from queue: {event['type']} for user {event['user_id']}")

            success = self.engine.process_user_action(event)

            if not success:
                logger.error(f"Failed to process event: {event}")

            self.event_queue.task_done()

    def run_simulation_step(self, current_step: int = 0, total_steps: int = 10) -> None:
        users = self.agent_module.get_all_agent_ids()

        if not users:
            logger.warning("No users available for simulation.")
            return

        user_id = self.select_user_dynamically(users, current_step, total_steps)

        action_payload = self.generate_random_action(user_id)

        self.add_event_to_queue(action_payload)

        self.process_event_queue()

        logger.info(f"Simulation step completed for user {user_id}.")

    def select_user_dynamically(self, users: List[str], current_step: int = 0, total_steps: int = 10) -> str:
        if self.total_rounds <= 1 and total_steps <= 1:
            return random.choice(users)

        total_completed_steps = (self.current_round - 1) * total_steps + current_step
        total_simulation_steps = self.total_rounds * total_steps
        progress = total_completed_steps / (total_simulation_steps - 1) if total_simulation_steps > 1 else 0

        user_weights = {}

        for user_id in users:
            try:
                cognitive_traits = self.agent_module.get_agent_traits(user_id)
                if not cognitive_traits:
                    user_weights[user_id] = 1.0
                    continue

                emotional_volatility = cognitive_traits.get("emotional_volatility", 0.5)
                skepticism_score = cognitive_traits.get("skepticism_score", 0.5)
                verification_threshold = cognitive_traits.get("verification_threshold", 0.5)

                bias_score = (
                    emotional_volatility +
                    (1.0 - skepticism_score) +
                    (1.0 - verification_threshold)
                ) / 3.0

                if self.initial_bias_strength <= 0.0:
                    bias_strength = 0.0
                elif progress >= 0.5:
                    bias_strength = 0.0
                else:
                    bias_strength = self.initial_bias_strength * (1.0 - progress / 0.5)

                import math
                if bias_strength <= 0.0:
                    weight = 1.0
                else:
                    weight = 1.0 + bias_strength * (math.exp(bias_score * 10) - 1)

                user_weights[user_id] = weight

            except Exception as e:
                logger.warning(f"Failed to get user {user_id} traits, using default weight: {e}")
                user_weights[user_id] = 1.0

        users_list = list(user_weights.keys())
        weights_list = list(user_weights.values())

        selected_user = random.choices(users_list, weights=weights_list, k=1)[0]

        if logger.isEnabledFor(logging.DEBUG):
            selected_weight = user_weights[selected_user]
            max_weight = max(weights_list)
            min_weight = min(weights_list)

            if self.initial_bias_strength <= 0.0:
                current_bias_strength = 0.0
            elif progress >= 0.5:
                current_bias_strength = 0.0
            else:
                current_bias_strength = self.initial_bias_strength * (1.0 - progress / 0.5)
            logger.debug(f"Round {self.current_round}/{self.total_rounds}, step {current_step+1}/{total_steps} "
                        f"(progress: {progress:.3f}, bias: {current_bias_strength:.3f}), "
                        f"selected user {selected_user} (weight: {selected_weight:.2f}), "
                        f"weight range: [{min_weight:.2f}, {max_weight:.2f}]")

        return selected_user

    def set_round_info(self, current_round: int, total_rounds: int) -> None:

        self.current_round = current_round
        self.total_rounds = total_rounds
        logger.info(f"")

    def run_simulation(self, steps: int = 10) -> None:

        logger.info(f"Starting simulation with {steps} steps...")

        for i in range(steps):
            logger.info(f"Simulation step {i+1}/{steps}")
            self.run_simulation_step(current_step=i, total_steps=steps)

        logger.info(f"Simulation completed with {steps} steps.")

    def get_random_belief_id(self, user_id: str, reference_content: str = None) -> str:

        from config.config import Config
        experiment_config = Config.get_experiment_config()
        experiment_mode = experiment_config["experiment_mode"]

        if experiment_mode in ["full_ablation", "ablation"]:

            return "use_recent_memories"

        return self._get_weighted_belief_id(user_id, reference_content)

    def _get_weighted_belief_id(self, user_id: str, reference_content: str = None) -> str:

        try:

            beliefs = self.engine.belief_module.get_agent_beliefs(user_id)

            if beliefs and len(beliefs) > 0:

                similarities = []
                if reference_content:
                    try:

                        reference_embedding = self.engine.ai_service.get_embedding(reference_content)

                        for belief in beliefs:
                            belief_embedding = belief.get('embedding', [])
                            if belief_embedding and reference_embedding:
                                similarity = self.engine.belief_module.calculate_cosine_similarity(
                                    reference_embedding, belief_embedding
                                )
                                similarities.append(similarity)
                            else:
                                similarities.append(0.0)
                    except Exception as e:
                        logger.warning(f"")
                        similarities = [0.0] * len(beliefs)
                else:
                    similarities = [0.0] * len(beliefs)

                try:
                    agent_traits = self.agent_module.get_agent_traits(user_id)
                    user_trait_score = (agent_traits["skepticism_score"] * 0.5 +
                                       agent_traits["verification_threshold"] * 0.3 +
                                       (1 - agent_traits["emotional_volatility"]) * 0.2)
                except Exception as e:
                    logger.warning(f"")
                    user_trait_score = 0.5

                max_similarity = max(similarities) if similarities else 0.0
                high_similarity_threshold = 0.7
                has_high_similarity = max_similarity >= high_similarity_threshold

                weights = []
                for i, belief in enumerate(beliefs):
                    confidence = belief.get('confidence', 0.5)
                    veracity_score = belief.get('veracity_score', 0.0)
                    emotional_disposition = belief.get('emotional_disposition', {})
                    similarity = similarities[i] if i < len(similarities) else 0.0

                    preference_strength = user_trait_score

                    veracity_weight = preference_strength * veracity_score + (1 - preference_strength) * (1.0 - veracity_score)

                    confidence_weight = preference_strength * confidence + (1 - preference_strength) * (1.0 - confidence)

                    emotion_weight = 0.5
                    if emotional_disposition:

                        emotion_intensities = []
                        for emotion_value in emotional_disposition.values():

                            intensity = abs(emotion_value - 0.5) * 2
                            emotion_intensities.append(intensity)

                        if emotion_intensities:
                            emotion_weight = sum(emotion_intensities) / len(emotion_intensities)

                    similarity_weight = similarity

                    if has_high_similarity:

                        weight = (confidence_weight * 0.3 + veracity_weight * 0.3 +
                                emotion_weight * 0.2 + similarity_weight * 0.2)
                    else:

                        weight = (confidence_weight * 0.3 + veracity_weight * 0.3 +
                                emotion_weight * 0.3 + similarity_weight * 0.1)

                    weight = max(0.1, weight)
                    weights.append(weight)

                selected_belief = random.choices(beliefs, weights=weights, k=1)[0]
                return selected_belief.get('node_id', 'default_belief_id')
            else:
                logger.warning(f"")
                return 'default_belief_id'
        except Exception as e:
            logger.error(f"")
            return 'default_belief_id'

    def generate_notification_events(self, notification_data: Dict[str, Any]) -> None:

        recipient_id = notification_data.get("recipient_id")
        if not recipient_id:
            logger.error("No recipient_id in notification data.")
            return

        notification_type = notification_data.get('type', '')
        target_id = notification_data.get('target_id', '')
        content = notification_data.get('content', '')

        if notification_type == "NEW_COMMENT":
            comment_content = notification_data.get('comment_content', '')
        elif notification_type == "NEW_REPLY":
            reply_content = notification_data.get('reply_content', '')
        elif notification_type == "NEW_POST":
            post_id = notification_data.get('post_id', '')
        else:

        event_type = notification_data.get("type", "READ_POST")
        target_id = notification_data.get("target_id")
        content = notification_data.get("content", "")

        if not target_id:
            logger.error("No target_id in notification data.")
            return

        credibility_score = 0.5

        post_id = None

        try:

            if target_id and target_id.startswith("comment_"):

                try:
                    comment = self.content_module.get_comment_by_id(target_id)
                    if comment:
                        post_id = comment.get("post_id")
                        if post_id:
                            logger.info(f"Found post_id {post_id} from comment {target_id}")
                except Exception as e:
                    logger.warning(f"Failed to get post_id from comment {target_id}: {e}")
            else:

                post_id = target_id

            if post_id:
                credibility_score = self.content_module.calculate_content_credibility_score(
                    post_id=post_id
                )
            else:
                logger.warning(f"Could not determine post_id for target {target_id}, using default credibility")

        except Exception as e:
            logger.error(f"Error calculating credibility score for notification event: {e}")

        view_event = {
            "type": event_type,
            "user_id": recipient_id,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "content": content,
            "target_id": post_id or target_id,
            "original_target_id": target_id,
            "source": {"credibility_score": credibility_score}
        }

        if "commenter_id" in notification_data:
            view_event["target_author_id"] = notification_data.get("commenter_id")
        elif "replier_id" in notification_data:
            view_event["target_author_id"] = notification_data.get("replier_id")

        if event_type == "READ_POST" and post_id:
            post = self.content_module.get_post_by_id(post_id)
            post_content = post.get('content', '') if post else ''
        else:
        self.add_event_to_queue(view_event)
        logger.info(f"Generated {event_type} event for user {recipient_id} based on notification.")
