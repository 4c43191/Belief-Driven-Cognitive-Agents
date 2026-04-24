import logging
from typing import Dict, Any, Optional

logger = logging.getLogger("NotificationModule")

class NotificationModule:

    def __init__(self, simulator=None, engine=None):

        self.simulator = simulator
        self.engine = engine
        logger.info("NotificationModule initialized.")

    def set_simulator(self, simulator):

        self.simulator = simulator
        logger.info("Simulator set for NotificationModule.")

    def send_comment_notification(self, recipient_id: str, commenter_id: str, post_id: str, comment_content: str = None, post_content: str = None):

        logger.info(f"Would send notification to user '{recipient_id}': Your post '{post_id}' was commented on by user '{commenter_id}'.")

        if self.simulator:

            combined_content = ""
            if comment_content:
                combined_content += f": {comment_content}\n\n"
            if post_content:
                combined_content += f": {post_content}"
            else:
                combined_content += f" {commenter_id} "

            notification_data = {
                "type": "READ_POST",
                "recipient_id": recipient_id,
                "target_id": post_id,
                "commenter_id": commenter_id,
                "content": combined_content
            }
            self.simulator.generate_notification_events(notification_data)

    def send_reply_notification(self, recipient_id: str, replier_id: str, comment_id: str, reply_content: str = None, comment_content: str = None):

        logger.info(f"Would send notification to user '{recipient_id}': Your comment '{comment_id}' was replied to by user '{replier_id}'.")

        if self.simulator:

            combined_content = ""
            if reply_content:
                combined_content += f": {reply_content}\n\n"
            if comment_content:
                combined_content += f": {comment_content}"
            else:
                combined_content += f" {replier_id} "

            post_id = None
            try:

                comment = self.engine.content_module.get_comment_by_id(comment_id)
                if comment:
                    post_id = comment.get("post_id")
            except Exception as e:
                logger.warning(f"Failed to get post_id from comment {comment_id}: {e}")

            notification_data = {
                "type": "READ_POST",
                "recipient_id": recipient_id,
                "target_id": post_id if post_id else comment_id,
                "comment_id": comment_id,
                "replier_id": replier_id,
                "content": combined_content
            }
            self.simulator.generate_notification_events(notification_data)

    def send_new_post_notification(self, recipient_id: str, author_id: str, post_id: str, post_content: str = None):

        logger.info(f"Would send notification to user '{recipient_id}': User '{author_id}' you follow has published a new post '{post_id}'.")

        if self.simulator:

            combined_content = ""
            if post_content:
                combined_content = f" {author_id} :\n\n{post_content}"
            else:

                if self.engine and hasattr(self.engine, 'content_module'):
                    try:
                        post = self.engine.content_module.get_post_by_id(post_id)
                        if post:
                            post_content = post.get("content", "")
                            combined_content = f" {author_id} :\n\n{post_content}"
                        else:
                            combined_content = f" {author_id} "
                    except Exception as e:
                        logger.warning(f"Failed to get post content for notification: {e}")
                        combined_content = f" {author_id} "
                else:
                    combined_content = f" {author_id} "

            notification_data = {
                "type": "READ_POST",
                "recipient_id": recipient_id,
                "target_id": post_id,
                "author_id": author_id,
                "content": combined_content
            }
            self.simulator.generate_notification_events(notification_data)

    def send_new_comment_on_followed_post_notification(self, recipient_id: str, commenter_id: str, post_id: str, comment_content: str = None, post_content: str = None):

        logger.info(f"Would send notification to user '{recipient_id}': The post '{post_id}' you follow has a new comment from user '{commenter_id}'.")

        if self.simulator:

            combined_content = ""
            if comment_content:
                combined_content += f": {comment_content}\n\n"
            if post_content:
                combined_content += f": {post_content}"
            else:
                combined_content += f" {commenter_id}"

            notification_data = {
                "type": "READ_POST",
                "recipient_id": recipient_id,
                "target_id": post_id,
                "commenter_id": commenter_id,
                "content": combined_content
            }
            self.simulator.generate_notification_events(notification_data)
