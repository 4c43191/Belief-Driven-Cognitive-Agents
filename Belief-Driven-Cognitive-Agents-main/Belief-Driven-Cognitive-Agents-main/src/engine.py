import logging
import os
import uuid
from .modules.memory_module import MemoryModule
from .modules.belief_module import BeliefModule
from .modules.notification_module import NotificationModule
from .modules.agent_module import AgentModule
from .modules.ai_service import AIService
from .modules.content_module import ContentModule
from .modules.user_management import UserManagementModule
from typing import Optional, Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Engine")

class Engine:

    def __init__(self):

        logger.info("Initializing Engine and its modules...")

        ai_config = {
            "api_key": os.getenv("AI_SERVICE_API_KEY", "default_key"),
            "base_url": os.getenv("AI_SERVICE_BASE_URL", "http://default.url"),
            "embedding_url": os.getenv("AI_SERVICE_EMBEDDING_URL", "http://default.embedding.url"),
            "reranker_url": os.getenv("AI_SERVICE_RERANKER_URL", "http://default.reranker.url")
        }

        self.agent_module = AgentModule()
        self.ai_service = AIService(**ai_config)
        self.content_module = ContentModule()

        self.notification_module = NotificationModule(engine=self)

        self.memory_module = MemoryModule(ai_service=self.ai_service)
        self.belief_module = BeliefModule(
            agent_module=self.agent_module,
            memory_module=self.memory_module,
            ai_service=self.ai_service
        )
        self.user_management = UserManagementModule(engine=self)

        self.belief_module.set_engine_instance(self)

        self.verification_queue = []

        self.simulator = None

        logger.info("Engine and modules initialized successfully.")

    def setup_simulator(self):

        from .simulator import Simulator

        self.simulator = Simulator(
            engine=self,
            agent_module=self.agent_module,
            content_module=self.content_module
        )

        self.notification_module.set_simulator(self.simulator)

        logger.info("Simulator setup completed and linked with notification module.")

        return self.simulator

    def process_user_action(self, action_payload: dict) -> bool:

        action_type = action_payload.get("type")
        user_id = action_payload.get("user_id")
        target_id = action_payload.get("target_id")

        if not action_type or not user_id:
            logger.error(f"Action payload is invalid. Missing 'type' or 'user_id'. Payload: {action_payload}")
            return False

        logger.info(f"----- Processing action '{action_type}' for user '{user_id}' -----")

        if action_type in ["FOLLOW_USER", "UNFOLLOW_USER", "FOLLOW_POST", "UNFOLLOW_POST"]:
            return self._handle_social_action(action_type, user_id, action_payload)

        try:

            memory_doc = self.memory_module.create_memory(action_payload)
            if not memory_doc:
                logger.error("Step 1/4 FAILED: Memory creation returned None. Aborting.")
                return False
            logger.info(f"Step 1/4: Memory created successfully (ID: {memory_doc.get('memory_id')}).")

            self._update_content_state(action_payload)

            self._handle_notifications(action_type, user_id, action_payload)

            logger.info(f"Step 4/4: Starting cognitive processing for user '{user_id}'...")
            self.belief_module.process_agent_cognition(user_id)
            logger.info(f"Cognitive processing for user '{user_id}' finished.")

            if self.verification_queue:
                logger.info(f"Step 5/5: Processing verification queue with {len(self.verification_queue)} actions...")
                self.process_verification_queue()
                logger.info("Verification queue processing finished.")

            logger.info(f"----- Action '{action_type}' for user '{user_id}' processed successfully. -----")
            return True

        except Exception as e:
            logger.error(f"An unhandled error occurred in engine while processing action '{action_type}' for user '{user_id}'. Error: {e}", exc_info=True)
            return False

    def _handle_social_action(self, action_type: str, user_id: str, payload: dict) -> bool:

        target_id = payload.get("target_id")
        if not target_id:
            logger.error(f"Missing 'target_id' for social action '{action_type}'.")
            return False

        success = False
        if action_type == "FOLLOW_USER":
            success = self.agent_module.update_user_follow(user_id, target_id, follow=True)
        elif action_type == "UNFOLLOW_USER":
            success = self.agent_module.update_user_follow(user_id, target_id, follow=False)
        elif action_type == "FOLLOW_POST":
            success = self.agent_module.update_post_follow(user_id, target_id, follow=True)
            if success:
                self.content_module.add_follower_to_post(target_id, user_id)
        elif action_type == "UNFOLLOW_POST":
            success = self.agent_module.update_post_follow(user_id, target_id, follow=False)
            if success:
                self.content_module.remove_follower_from_post(target_id, user_id)

        if success:
            logger.info(f"Social action '{action_type}' from user '{user_id}' to target '{target_id}' was successful.")
        else:
            logger.error(f"Social action '{action_type}' from user '{user_id}' to target '{target_id}' failed.")

        return success

    def _update_content_state(self, action_payload: Dict[str, Any]):

        action_type = action_payload.get("type")
        target_id = action_payload.get("target_id")

        if not target_id and action_type not in ["CREATE_POST"]:
            logger.info("No target_id provided for a content update action that requires one.")
            return

        logger.info(f"Step 2/4: Updating content state for action '{action_type}'...")
        success = True

        try:
            if action_type == "CREATE_POST":

                post_doc = self.content_module.create_post(action_payload)
                if not post_doc:
                    success = False
                    logger.error(f"Failed to create post from payload: {action_payload}")
            elif action_type == "CREATE_COMMENT" or action_type == "CREATE_REPLY":

                user_id = action_payload.get("user_id")
                content = action_payload.get("content", "")

                if action_type == "CREATE_REPLY":

                    comment = self.content_module.get_comment_by_id(target_id)
                    if comment:
                        post_id = comment.get("post_id")
                        if post_id:
                            logger.info(f"For CREATE_REPLY action, using post_id {post_id} from comment {target_id}")

                            reply_id = f"comment_{uuid.uuid4().hex[:8]}"

                            success = self.content_module.add_reply_to_comment(
                                post_id=post_id,
                                parent_comment_id=target_id,
                                user_id=user_id,
                                content=content,
                                comment_id=reply_id
                            )
                            if success:

                                action_payload["comment_id"] = reply_id

                                self.agent_module.add_agent_activity(user_id, reply_id)
                        else:
                            logger.warning(f"Comment {target_id} does not have a valid post_id")
                            success = False
                    else:
                        logger.warning(f"Could not find comment with ID {target_id}")
                        success = False
                else:

                    comment_id = f"comment_{uuid.uuid4().hex[:8]}"

                    success = self.content_module.add_comment_to_post(
                        post_id=target_id,
                        user_id=user_id,
                        content=content,
                        comment_id=comment_id
                    )
                    if success:

                        action_payload["comment_id"] = comment_id

                        self.agent_module.add_agent_activity(user_id, comment_id)
            elif action_type == "READ_POST":

                if target_id.startswith("comment_"):

                    comment = self.content_module.get_comment_by_id(target_id)
                    if comment:
                        post_id = comment.get("post_id")
                        if post_id:
                            logger.info(f"For READ_POST action with comment ID, using post_id {post_id} from comment {target_id}")
                            success = self.content_module.increment_post_view_count(post_id)
                        else:
                            logger.warning(f"Comment {target_id} does not have a valid post_id")
                            success = False
                    else:
                        logger.warning(f"Could not find comment with ID {target_id}")
                        success = False
                else:

                    success = self.content_module.increment_post_view_count(target_id)
            else:
                logger.info("No content state update needed for this action type.")
                return
        except Exception as e:
            success = False
            logger.error(f"Error updating content state for action '{action_type}' and target '{target_id}': {e}", exc_info=True)

        if not success:

            logger.warning(f"Content state update failed for action '{action_type}' and target '{target_id}', but continuing with next steps.")

    def _handle_notifications(self, action_type: str, user_id: str, payload: dict):

        logger.info("Step 3/4: Checking for notifications...")

        target_id = payload.get("target_id")
        target_author_id = payload.get("target_author_id")
        content = payload.get("content", "")

        if action_type == "CREATE_POST":
            author_followers = self.agent_module.get_agent_profile(user_id).get("followers", [])
            for follower_id in author_followers:
                self.notification_module.send_new_post_notification(
                    recipient_id=follower_id,
                    author_id=user_id,
                    post_id=target_id,
                    post_content=content
                )
            logger.info(f"Sent new post notification to {len(author_followers)} followers.")

        elif action_type == "CREATE_COMMENT":

            if target_author_id and target_id:

                post_content = None
                try:
                    post = self.content_module.get_post_by_id(target_id)
                    if post:
                        post_content = post.get("content", "")
                except Exception as e:
                    logger.warning(f"Failed to get post content for notification: {e}")

                self.notification_module.send_comment_notification(
                    recipient_id=target_author_id,
                    commenter_id=user_id,
                    post_id=target_id,
                    comment_content=content,
                    post_content=post_content
                )
                logger.info("Comment notification sent to post author.")
            else:
                logger.warning("Could not send comment notification. Missing 'target_author_id' or 'target_id'.")

            if target_id:
                post_followers = self.content_module.get_post_followers(target_id)

                post_content = None
                try:
                    post = self.content_module.get_post_by_id(target_id)
                    if post:
                        post_content = post.get("content", "")
                except Exception as e:
                    logger.warning(f"Failed to get post content for notification: {e}")

                for follower_id in post_followers:

                    if follower_id != user_id and follower_id != target_author_id:
                        self.notification_module.send_new_comment_on_followed_post_notification(
                            recipient_id=follower_id,
                            commenter_id=user_id,
                            post_id=target_id,
                            comment_content=content,
                            post_content=post_content
                        )
                logger.info(f"Sent new comment notification to {len(post_followers)} post followers.")

        elif action_type == "CREATE_REPLY":
            if target_author_id and target_id:

                comment_content = None
                try:
                    comment = self.content_module.get_comment_by_id(target_id)
                    if comment:
                        comment_content = comment.get("content", "")

                        post_id = comment.get("post_id")
                        if post_id:
                            post = self.content_module.get_post_by_id(post_id)
                            if post:

                                comment_content += f"\n\n: {post.get('content', '')}"
                except Exception as e:
                    logger.warning(f"Failed to get comment content for notification: {e}")

                self.notification_module.send_reply_notification(
                    recipient_id=target_author_id,
                    replier_id=user_id,
                    comment_id=target_id,
                    reply_content=content,
                    comment_content=comment_content
                )
                logger.info("Reply notification sent.")
            else:
                logger.warning("Could not send reply notification. Missing 'target_author_id' or 'target_id'.")
        else:
            logger.info("No notification needed for this action type.")

    def add_verification_action_to_queue(self, action_payload: dict):

        self.verification_queue.append(action_payload)
        logger.info(f"Added verification action to queue. Queue size: {len(self.verification_queue)}")

    def process_verification_queue(self):

        if not self.verification_queue:
            return

        logger.info(f"Processing {len(self.verification_queue)} verification actions from queue...")

        while self.verification_queue:
            action = self.verification_queue.pop(0)
            try:
                logger.info(f"Processing queued verification action for user '{action.get('user_id')}'")
                self.process_user_action(action)
                logger.info("Queued verification action processed successfully")
            except Exception as e:
                logger.error(f"Error processing queued verification action: {e}")

        logger.info("All verification actions processed.")
