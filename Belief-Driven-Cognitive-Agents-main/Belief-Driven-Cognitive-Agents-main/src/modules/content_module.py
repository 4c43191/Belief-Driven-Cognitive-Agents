
import logging
from src.database import ES_CLIENT
from elasticsearch import NotFoundError
from typing import Optional, Dict, Any, List
import time
import random
from src.modules.agent_module import AgentModule

logger = logging.getLogger(__name__)

POSTS_INDEX = "posts"
COMMENTS_INDEX = "comments"

class ContentModule:

    def __init__(self):

        logger.info("ContentModule initialized.")
        self.agent_module = AgentModule()

    def create_post(self, action_payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:

        user_id = action_payload.get("user_id")
        content = action_payload.get("content")
        post_id = action_payload.get("target_id")

        if not all([user_id, content, post_id]):
            logger.error(f"")
            return None

        post_doc = {
            "post_id": post_id,
            "author_id": user_id,
            "content": content,
            "created_at": int(time.time()),
            "updated_at": int(time.time()),
            "views_count": 0,
            "comments_count": 0,
            "followers": [user_id]
        }

        try:
            ES_CLIENT.index(
                index=POSTS_INDEX,
                id=post_id,
                document=post_doc,
                refresh=True
            )
            logger.info(f" '{post_id}'  '{user_id}' ")
            return post_doc
        except Exception as e:
            logger.error(f" '{post_id}'  Elasticsearch : {e}", exc_info=True)
            return None

    def increment_post_view_count(self, post_id: str) -> bool:

        try:

            exists = ES_CLIENT.exists(index=POSTS_INDEX, id=post_id)
            if not exists:
                logger.warning(f"Cannot increment view count: Post '{post_id}' does not exist.")
                return False

            ES_CLIENT.update(
                index=POSTS_INDEX,
                id=post_id,
                script={
                    "source": "ctx._source.views_count += 1",
                    "lang": "painless"
                },
                refresh=True
            )
            logger.info(f"Incremented view count for post '{post_id}'.")
            return True
        except Exception as e:
            logger.error(f"Error incrementing view count for post '{post_id}': {e}", exc_info=True)
            return False

    def increment_post_comment_count(self, post_id: str) -> bool:

        try:

            exists = ES_CLIENT.exists(index=POSTS_INDEX, id=post_id)
            if not exists:
                logger.warning(f"Cannot increment comment count: Post '{post_id}' does not exist.")
                return False

            ES_CLIENT.update(
                index=POSTS_INDEX,
                id=post_id,
                script={
                    "source": "ctx._source.comments_count += 1",
                    "lang": "painless"
                },
                refresh=True
            )
            logger.info(f"Incremented comment count for post '{post_id}'.")
            return True
        except Exception as e:
            logger.error(f"Error incrementing comment count for post '{post_id}': {e}", exc_info=True)
            return False

    def get_post_by_id(self, post_id: str) -> Optional[Dict[str, Any]]:

        try:
            response = ES_CLIENT.get(index=POSTS_INDEX, id=post_id)
            return response['_source']
        except NotFoundError:
            logger.warning(f"Post '{post_id}' not found in index '{POSTS_INDEX}'.")
            return None
        except Exception as e:
            logger.error(f"Error getting post '{post_id}' from '{POSTS_INDEX}': {e}", exc_info=True)
            return None

    def get_comment_by_id(self, comment_id: str) -> Optional[Dict[str, Any]]:

        try:
            response = ES_CLIENT.get(index=COMMENTS_INDEX, id=comment_id)
            return response['_source']
        except NotFoundError:
            logger.warning(f"Comment '{comment_id}' not found in index '{COMMENTS_INDEX}'.")
            return None
        except Exception as e:
            logger.error(f"Error getting comment '{comment_id}' from '{COMMENTS_INDEX}': {e}", exc_info=True)
            return None

    def get_post_followers(self, post_id: str) -> List[str]:

        post_data = self.get_post_by_id(post_id)
        if post_data:
            return post_data.get("followers", [])
        return []

    def add_follower_to_post(self, post_id: str, user_id: str) -> bool:

        try:

            script = {
                "source": "if (ctx._source.followers == null) { ctx._source.followers = [] } if (!ctx._source.followers.contains(params.user_id)) { ctx._source.followers.add(params.user_id) }",
                "lang": "painless",
                "params": {"user_id": user_id}
            }
            ES_CLIENT.update(index=POSTS_INDEX, id=post_id, script=script, refresh=True)

            self.agent_module.update_post_follow(user_id, post_id, True)

            logger.info(f"User '{user_id}' successfully followed post '{post_id}'.")
            return True
        except Exception as e:
            logger.error(f"Error adding follower to post '{post_id}': {e}", exc_info=True)
            return False

    def remove_follower_from_post(self, post_id: str, user_id: str) -> bool:

        try:

            script = {
                "source": "if (ctx._source.followers != null) { ctx._source.followers.removeIf(follower -> follower == params.user_id) }",
                "lang": "painless",
                "params": {"user_id": user_id}
            }
            ES_CLIENT.update(index=POSTS_INDEX, id=post_id, script=script, refresh=True)

            self.agent_module.update_post_follow(user_id, post_id, False)

            logger.info(f"User '{user_id}' successfully unfollowed post '{post_id}'.")
            return True
        except Exception as e:
            logger.error(f"Error removing follower from post '{post_id}': {e}", exc_info=True)
            return False

    def _get_comments_for_post(self, post_id: str) -> List[Dict[str, Any]]:

        try:
            query = {"term": {"post_id": post_id}}
            response = ES_CLIENT.search(index=COMMENTS_INDEX, query=query, size=1000)
            return [hit['_source'] for hit in response['hits']['hits']]
        except Exception as e:
            logger.error(f"Error getting comments for post '{post_id}': {e}", exc_info=True)
            return []

    def get_random_posts(self, count: int = 1) -> List[Dict[str, Any]]:

        try:

            query = {
                "function_score": {
                    "query": {"match_all": {}},
                    "random_score": {}
                }
            }
            response = ES_CLIENT.search(index=POSTS_INDEX, query=query, size=count)
            posts = [hit['_source'] for hit in response['hits']['hits']]

            if len(posts) < count:
                logger.debug(f"Not enough posts in the index. Found {len(posts)}, requested {count}.")

            return posts
        except Exception as e:
            logger.error(f"Error getting random posts: {e}", exc_info=True)
            return []

    def get_random_comments(self, count: int = 1) -> List[Dict[str, Any]]:

        try:

            query = {
                "function_score": {
                    "query": {"match_all": {}},
                    "random_score": {}
                }
            }
            response = ES_CLIENT.search(index=COMMENTS_INDEX, query=query, size=count)
            comments = [hit['_source'] for hit in response['hits']['hits']]

            if len(comments) < count:
                logger.debug(f"Not enough comments in the index. Found {len(comments)}, requested {count}.")

            return comments
        except Exception as e:
            logger.error(f"Error getting random comments: {e}", exc_info=True)
            return []

    def get_all_comments(self, max_size: int = 5000) -> List[Dict[str, Any]]:

        try:
            all_comments = []

            response = ES_CLIENT.search(
                index=COMMENTS_INDEX,
                body={
                    "query": {"match_all": {}},
                    "size": 1000
                },
                scroll='2m'
            )

            scroll_id = response['_scroll_id']

            batch_comments = [hit['_source'] for hit in response['hits']['hits']]
            all_comments.extend(batch_comments)

            while len(batch_comments) > 0 and len(all_comments) < max_size:
                response = ES_CLIENT.scroll(
                    scroll_id=scroll_id,
                    scroll='2m'
                )

                batch_comments = [hit['_source'] for hit in response['hits']['hits']]

                if len(all_comments) + len(batch_comments) > max_size:

                    remaining = max_size - len(all_comments)
                    all_comments.extend(batch_comments[:remaining])
                    break
                else:
                    all_comments.extend(batch_comments)

                if len(batch_comments) == 0:
                    break

            try:
                ES_CLIENT.clear_scroll(scroll_id=scroll_id)
            except Exception as clear_e:
                logger.warning(f"")

            logger.debug(f"Retrieved {len(all_comments)} comments and replies from index.")

            return all_comments
        except Exception as e:
            logger.error(f"Error getting all comments: {e}", exc_info=True)
            return []

    def get_post_with_comments(self, post_id: str) -> Optional[Dict[str, Any]]:

        post_data = self.get_post_by_id(post_id)
        if not post_data:
            return None

        all_comments = self._get_comments_for_post(post_id)

        comments_map = {comment['comment_id']: comment for comment in all_comments}

        comment_tree = []
        for comment in all_comments:
            comment['replies'] = []
            parent_id = comment.get('parent_comment_id')
            if parent_id:
                if parent_id in comments_map:
                    parent_comment = comments_map[parent_id]
                    if 'replies' not in parent_comment:
                        parent_comment['replies'] = []
                    parent_comment['replies'].append(comment)
            else:

                comment_tree.append(comment)

        post_data['comments_tree'] = comment_tree
        return post_data

    def add_comment_to_post(self, post_id: str, user_id: str, content: str, comment_id: str) -> bool:

        try:

            if not self.get_post_by_id(post_id):
                logger.error(f"Cannot add comment to non-existent post '{post_id}'")
                return False

            comment_doc = {
                "comment_id": comment_id,
                "post_id": post_id,
                "user_id": user_id,
                "content": content,
                "created_at": int(time.time()),
                "updated_at": int(time.time()),
                "likes_count": 0,
                "parent_comment_id": None
            }

            ES_CLIENT.index(
                index=COMMENTS_INDEX,
                id=comment_id,
                document=comment_doc,
                refresh=True
            )

            self.increment_post_comment_count(post_id)

            self.add_follower_to_post(post_id, user_id)

            logger.info(f"Added comment '{comment_id}' to post '{post_id}' by user '{user_id}'")
            return True

        except Exception as e:
            logger.error(f"Error adding comment to post '{post_id}': {e}", exc_info=True)
            return False

    def calculate_content_credibility_score(self, post_id: str = None, author_id: str = None) -> float:

        author_weight = 0.5
        engagement_weight = 0.3
        base_weight = 0.2

        author_score = 0.3
        engagement_score = 0.2
        base_score = 0.5

        try:

            post_data = None
            if post_id:
                post_data = self.get_post_by_id(post_id)

            if not author_id and post_data:
                author_id = post_data.get("author_id")

            author_profile = None
            if author_id:
                try:
                    author_profile = self.agent_module.get_agent_profile(author_id)
                except Exception as e:
                    logger.warning(f"")

            if author_profile:
                followers_count = len(author_profile.get("followers", []))

                import math
                if followers_count > 0:

                    author_score = min(0.9, 0.3 + 0.6 * math.log(1 + followers_count) / math.log(1001))

                cognitive_traits = author_profile.get("cognitive_traits", {})
                if cognitive_traits.get("is_intellectual", False):
                    author_score = min(0.95, author_score + 0.2)

            if post_data:
                views_count = post_data.get("views_count", 0)
                comments_count = post_data.get("comments_count", 0)

                import math
                views_score = min(0.5, math.sqrt(views_count) / 50)
                comments_score = min(0.5, math.sqrt(comments_count) / 10)

                engagement_score = views_score + comments_score

            final_score = (
                author_score * author_weight +
                engagement_score * engagement_weight +
                base_score * base_weight
            )

            return max(0.1, min(0.95, final_score))

        except Exception as e:
            logger.error(f"Error calculating content credibility score: {e}", exc_info=True)
            return 0.5

    def add_reply_to_comment(self, post_id: str, parent_comment_id: str, user_id: str, content: str, comment_id: str) -> bool:

        try:

            if not self.get_post_by_id(post_id):
                logger.error(f"Cannot add reply to comment in non-existent post '{post_id}'")
                return False

            try:
                ES_CLIENT.get(index=COMMENTS_INDEX, id=parent_comment_id)
            except NotFoundError:
                logger.error(f"Cannot add reply to non-existent comment '{parent_comment_id}'")
                return False

            reply_doc = {
                "comment_id": comment_id,
                "post_id": post_id,
                "user_id": user_id,
                "content": content,
                "created_at": int(time.time()),
                "updated_at": int(time.time()),
                "likes_count": 0,
                "parent_comment_id": parent_comment_id
            }

            ES_CLIENT.index(
                index=COMMENTS_INDEX,
                id=comment_id,
                document=reply_doc,
                refresh=True
            )

            self.increment_post_comment_count(post_id)

            self.add_follower_to_post(post_id, user_id)

            logger.info(f"Added reply '{comment_id}' to comment '{parent_comment_id}' in post '{post_id}' by user '{user_id}'")
            return True

        except Exception as e:
            logger.error(f"Error adding reply to comment '{parent_comment_id}' in post '{post_id}': {e}", exc_info=True)
            return False

    def update_post_rumor_status(self, post_id: str, is_rumor: bool, confidence: float, reasoning: str = "", category: str = "") -> bool:

        try:
            rumor_info = {
                "is_rumor": is_rumor,
                "confidence": confidence,
                "reasoning": reasoning,
                "category": category,
                "updated_at": int(time.time())
            }

            ES_CLIENT.update(
                index=POSTS_INDEX,
                id=post_id,
                doc={"rumor_info": rumor_info},
                refresh=True
            )

            logger.debug(f" '{post_id}' : is_rumor={is_rumor}, confidence={confidence}")
            return True

        except Exception as e:
            logger.error(f" '{post_id}' : {e}", exc_info=True)
            return False

    def update_comment_rumor_status(self, comment_id: str, is_rumor: bool, confidence: float, reasoning: str = "", category: str = "") -> bool:

        try:
            rumor_info = {
                "is_rumor": is_rumor,
                "confidence": confidence,
                "reasoning": reasoning,
                "category": category,
                "updated_at": int(time.time())
            }

            ES_CLIENT.update(
                index=COMMENTS_INDEX,
                id=comment_id,
                doc={"rumor_info": rumor_info},
                refresh=True
            )

            logger.debug(f" '{comment_id}' : is_rumor={is_rumor}, confidence={confidence}")
            return True

        except Exception as e:
            logger.error(f" '{comment_id}' : {e}", exc_info=True)
            return False
