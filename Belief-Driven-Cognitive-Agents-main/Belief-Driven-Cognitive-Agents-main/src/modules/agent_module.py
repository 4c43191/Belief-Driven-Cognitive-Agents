from typing import Dict, Any, List
from src.database import ES_CLIENT
from elasticsearch.exceptions import NotFoundError
import logging

AGENTS_INDEX = "agents"
POSTS_INDEX = "posts"
COMMENTS_INDEX = "comments"
BATCH_LIMIT = 5000
logger = logging.getLogger(__name__)

class AgentModule:

    def __init__(self):

        logger.info("AgentModule initialized.")

    def get_all_agent_ids(self):

        try:
            all_agent_ids = []

            response = ES_CLIENT.search(
                index=AGENTS_INDEX,
                body={
                    "_source": False,
                    "size": 1000,
                    "query": {"match_all": {}}
                },
                scroll='2m'
            )

            scroll_id = response['_scroll_id']

            batch_ids = [hit["_id"] for hit in response["hits"]["hits"]]
            all_agent_ids.extend(batch_ids)

            while len(batch_ids) > 0:
                response = ES_CLIENT.scroll(
                    scroll_id=scroll_id,
                    scroll='2m'
                )

                batch_ids = [hit["_id"] for hit in response["hits"]["hits"]]
                all_agent_ids.extend(batch_ids)

                if len(batch_ids) == 0:
                    break

                logger.debug(f"")

            try:
                ES_CLIENT.clear_scroll(scroll_id=scroll_id)
            except Exception as clear_e:
                logger.warning(f"")

            logger.debug(f"")
            return all_agent_ids

        except Exception as e:
            logger.error(f"", exc_info=True)
            return []

    def get_agent_traits(self, user_id: str) -> Dict[str, Any]:

        logger.debug(f" Elasticsearch  '{user_id}' ...")
        try:
            response = ES_CLIENT.get(index=AGENTS_INDEX, id=user_id)
            source = response['_source']

            traits = {
                'cognitive_traits': source.get('cognitive_traits', {}),
                'ocean_personality': source.get('ocean_personality', {})
            }

            traits.update(source.get('cognitive_traits', {}))

            return traits
        except NotFoundError:
            logger.error(f" Elasticsearch  '{user_id}'")
            raise ValueError(f"Agent with user_id '{user_id}' not found.")
        except Exception as e:
            logger.error(f" Elasticsearch  '{user_id}' : {e}", exc_info=True)
            raise

    def evolve_agent_traits(self, user_id: str, deltaV: float, content_emotional_intensity: float = None) -> Dict[str, Any]:

        logger.info(f" '{user_id}' : {deltaV}, : {content_emotional_intensity}")

        try:

            current_traits = self.get_agent_traits(user_id)

            current_trait_score = (current_traits["skepticism_score"] * 0.5 +
                                  current_traits["verification_threshold"] * 0.3 +
                                  (1 - current_traits["emotional_volatility"]) * 0.2)

            skepticism_evolution_rate = 0.15 + 0.8 * (1 - current_trait_score)
            threshold_evolution_rate = 0.1 + 0.4 * (1 - current_trait_score)

            new_skepticism = min(1.0, current_traits["skepticism_score"] + deltaV * skepticism_evolution_rate)
            new_threshold = min(1.0, current_traits["verification_threshold"] + deltaV * threshold_evolution_rate)

            volatility_evolution_rate = 0.1 + 0.3 * (1 - current_trait_score)

            if content_emotional_intensity is not None:

                emotional_factor = (content_emotional_intensity - 0.5) * 2
                volatility_change = deltaV * volatility_evolution_rate * emotional_factor
                new_volatility = max(0.1, min(1.0, current_traits["emotional_volatility"] + volatility_change))
                logger.info(f"")
            else:

                volatility_change = -deltaV * volatility_evolution_rate * 0.5
                new_volatility = max(0.1, min(1.0, current_traits["emotional_volatility"] + volatility_change))

            update_doc = {
                "doc": {
                    "cognitive_traits": {
                        "skepticism_score": new_skepticism,
                        "verification_threshold": new_threshold,
                        "emotional_volatility": new_volatility
                    }
                }
            }

            ES_CLIENT.update(
                index=AGENTS_INDEX,
                id=user_id,
                refresh=True,
                **update_doc
            )

            updated_traits = self.get_agent_traits(user_id)
            logger.info(f" '{user_id}' :")
            logger.info(f"  - : {updated_traits['skepticism_score']:.4f}")
            logger.info(f"  - : {updated_traits['verification_threshold']:.4f}")
            logger.info(f"  - : {updated_traits['emotional_volatility']:.4f}")
            return updated_traits

        except ValueError as ve:

            raise
        except Exception as e:
            logger.error(f" Elasticsearch  '{user_id}' : {e}", exc_info=True)
            raise

    def get_agent_profile(self, user_id: str) -> Dict[str, Any]:

        logger.debug(f" '{user_id}' ...")
        try:
            response = ES_CLIENT.get(index=AGENTS_INDEX, id=user_id)
            return response['_source']
        except NotFoundError:
            logger.error(f" '{user_id}' ")
            raise ValueError(f"Agent profile for '{user_id}' not found.")
        except Exception as e:
            logger.error(f" '{user_id}' : {e}", exc_info=True)
            raise

    def add_agent_activity(self, user_id: str, item_id: str):

        activity_type: str
        if item_id.startswith('post_'):
            activity_type = 'posts'
        elif item_id.startswith('comment_'):
            activity_type = 'comments'
        else:

            raise ValueError(f"ID '{item_id}' ID 'post_'  'comment_' ")

        logger.info(f"ID '{user_id}'  '{activity_type}'  ID '{item_id}'...")

        script = {
            "source": "if (!ctx._source[params.field].contains(params.item_id)) { ctx._source[params.field].add(params.item_id) }",
            "lang": "painless",
            "params": {
                "field": activity_type,
                "item_id": item_id
            }
        }

        try:
            ES_CLIENT.update(index=AGENTS_INDEX, id=user_id, script=script, refresh=True)
            logger.info(f" '{user_id}' ")
        except NotFoundError:
            logger.error(f" '{user_id}' ")
            raise ValueError(f"Agent with user_id '{user_id}' not found.")
        except Exception as e:
            logger.error(f" '{user_id}' : {e}", exc_info=True)
            raise

    def update_user_follow(self, follower_id: str, followed_id: str, follow: bool):

        action = "" if follow else ""
        logger.info(f" '{follower_id}'  {action}  '{followed_id}'...")

        def get_script(field_name: str, target_id: str, add: bool) -> Dict[str, Any]:
            if add:
                source = f"if (!ctx._source.{field_name}.contains(params.target_id)) {{ ctx._source.{field_name}.add(params.target_id) }}"
            else:
                source = f"ctx._source.{field_name}.removeIf(id -> id == params.target_id)"

            return {
                "source": source,
                "lang": "painless",
                "params": {"target_id": target_id}
            }

        if not ES_CLIENT.exists(index=AGENTS_INDEX, id=follower_id):
            msg = f"Follower with id '{follower_id}' not found"
            logger.error(f"")
            raise ValueError(f"Agent involved in follow action not found: {msg}")

        if not ES_CLIENT.exists(index=AGENTS_INDEX, id=followed_id):
            msg = f"Followed user with id '{followed_id}' not found"
            logger.error(f"")
            raise ValueError(f"Agent involved in follow action not found: {msg}")

        try:

            follower_script = get_script("followed_users", followed_id, follow)
            ES_CLIENT.update(index=AGENTS_INDEX, id=follower_id, script=follower_script, refresh=True)

            followed_script = get_script("followers", follower_id, follow)
            ES_CLIENT.update(index=AGENTS_INDEX, id=followed_id, script=followed_script, refresh=True)

            logger.info(f" '{follower_id}' {action}  '{followed_id}' ")

        except Exception as e:
            logger.error(f"", exc_info=True)
            raise

    def batch_update_user_follow(self, follow_relationships: list, follow: bool = True):

        action = "" if follow else ""
        total_relationships = len(follow_relationships)
        logger.info(f"")

        batch_limit = BATCH_LIMIT
        if total_relationships > batch_limit:
            logger.warning(f"")

            total_successful = 0
            total_failed = 0
            all_failed_relationships = []

            for i in range(0, total_relationships, batch_limit):
                batch_relationships = follow_relationships[i:i + batch_limit]
                batch_num = i // batch_limit + 1
                total_batches = (total_relationships + batch_limit - 1) // batch_limit

                logger.info(f"")

                batch_result = self.batch_update_user_follow(batch_relationships, follow)

                total_successful += batch_result["successful_count"]
                total_failed += batch_result["failed_count"]
                all_failed_relationships.extend(batch_result["failed_relationships"])

                if "error" in batch_result:
                    logger.error(f" {batch_num} : {batch_result['error']}")

            logger.info(f"")
            return {
                "successful_count": total_successful,
                "failed_count": total_failed,
                "failed_relationships": all_failed_relationships
            }

        successful_count = 0
        failed_count = 0
        failed_relationships = []

        all_user_ids = set()
        for follower_id, followed_id in follow_relationships:
            all_user_ids.add(follower_id)
            all_user_ids.add(followed_id)

        existing_users = set()
        user_ids_list = list(all_user_ids)
        mget_batch_size = BATCH_LIMIT

        try:
            for i in range(0, len(user_ids_list), mget_batch_size):
                batch_ids = user_ids_list[i:i + mget_batch_size]
                response = ES_CLIENT.mget(
                    index=AGENTS_INDEX,
                    body={"ids": batch_ids},
                    _source=False
                )
                for doc in response["docs"]:
                    if doc["found"]:
                        existing_users.add(doc["_id"])

                logger.debug(f"")

        except Exception as e:
            logger.error(f"")
            return {
                "successful_count": 0,
                "failed_count": len(follow_relationships),
                "failed_relationships": follow_relationships,
                "error": ""
            }

        bulk_operations = []

        for follower_id, followed_id in follow_relationships:

            if follower_id not in existing_users:
                failed_count += 1
                failed_relationships.append((follower_id, followed_id, f" {follower_id} "))
                continue

            if followed_id not in existing_users:
                failed_count += 1
                failed_relationships.append((follower_id, followed_id, f" {followed_id} "))
                continue

            if follow:
                follower_script = {
                    "source": "if (!ctx._source.followed_users.contains(params.target_id)) { ctx._source.followed_users.add(params.target_id) }",
                    "lang": "painless",
                    "params": {"target_id": followed_id}
                }
            else:
                follower_script = {
                    "source": "ctx._source.followed_users.removeIf(id -> id == params.target_id)",
                    "lang": "painless",
                    "params": {"target_id": followed_id}
                }

            bulk_operations.append({
                "update": {
                    "_index": AGENTS_INDEX,
                    "_id": follower_id
                }
            })
            bulk_operations.append({
                "script": follower_script
            })

            if follow:
                followed_script = {
                    "source": "if (!ctx._source.followers.contains(params.target_id)) { ctx._source.followers.add(params.target_id) }",
                    "lang": "painless",
                    "params": {"target_id": follower_id}
                }
            else:
                followed_script = {
                    "source": "ctx._source.followers.removeIf(id -> id == params.target_id)",
                    "lang": "painless",
                    "params": {"target_id": follower_id}
                }

            bulk_operations.append({
                "update": {
                    "_index": AGENTS_INDEX,
                    "_id": followed_id
                }
            })
            bulk_operations.append({
                "script": followed_script
            })

        if bulk_operations:
            try:

                response = ES_CLIENT.bulk(
                    body=bulk_operations,
                    timeout='300s',
                    request_timeout=300
                )

                for item in response["items"]:
                    if "update" in item:
                        if item["update"]["status"] in [200, 201]:
                            successful_count += 0.5
                        else:
                            failed_count += 0.5

                successful_count = int(successful_count)
                failed_count = len(follow_relationships) - successful_count

                logger.info(f"")

            except Exception as e:
                logger.error(f"")
                return {
                    "successful_count": 0,
                    "failed_count": len(follow_relationships),
                    "failed_relationships": follow_relationships,
                    "error": str(e)
                }

        return {
            "successful_count": successful_count,
            "failed_count": failed_count,
            "failed_relationships": failed_relationships
        }

    def update_post_follow(self, user_id: str, post_id: str, follow: bool):

        action = "" if follow else ""
        logger.info(f" '{user_id}'  {action}  '{post_id}'...")

        if follow:
            source = "if (!ctx._source.followed_posts.contains(params.post_id)) { ctx._source.followed_posts.add(params.post_id) }"
        else:
            source = "ctx._source.followed_posts.removeIf(id -> id == params.post_id)"

        script = {
            "source": source,
            "lang": "painless",
            "params": {"post_id": post_id}
        }

        try:
            ES_CLIENT.update(index=AGENTS_INDEX, id=user_id, script=script, refresh=True)
            logger.info(f" '{user_id}' {action}  '{post_id}' ")
        except NotFoundError:
            logger.error(f" '{user_id}' ")
            raise ValueError(f"Agent with user_id '{user_id}' not found for post follow action.")
        except Exception as e:
            logger.error(f"", exc_info=True)
            raise

    def get_user_all_content(self, user_id: str) -> List[Dict[str, Any]]:

        all_content = []
        batch_size = BATCH_LIMIT

        try:

            posts_query = {"term": {"author_id": user_id}}
            from_index = 0

            while True:
                posts_response = ES_CLIENT.search(
                    index=POSTS_INDEX,
                    query=posts_query,
                    size=batch_size,
                    from_=from_index,
                    _source=["content", "rumor_info", "post_id"]
                )

                batch_posts = posts_response['hits']['hits']
                if not batch_posts:
                    break

                for hit in batch_posts:
                    source = hit['_source']
                    content = source.get('content', '').strip()
                    if content:
                        all_content.append({
                            'content': content,
                            'content_type': 'post',
                            'content_id': source.get('post_id', hit['_id']),
                            'rumor_info': source.get('rumor_info', None)
                        })

                if len(batch_posts) < batch_size:
                    break

                from_index += batch_size
                logger.debug(f" '{user_id}'  {len(all_content)} ")

            comments_query = {"term": {"user_id": user_id}}
            from_index = 0

            while True:
                comments_response = ES_CLIENT.search(
                    index=COMMENTS_INDEX,
                    query=comments_query,
                    size=batch_size,
                    from_=from_index,
                    _source=["content", "rumor_info", "comment_id"]
                )

                batch_comments = comments_response['hits']['hits']
                if not batch_comments:
                    break

                for hit in batch_comments:
                    source = hit['_source']
                    content = source.get('content', '').strip()
                    if content:
                        all_content.append({
                            'content': content,
                            'content_type': 'comment',
                            'content_id': source.get('comment_id', hit['_id']),
                            'rumor_info': source.get('rumor_info', None)
                        })

                if len(batch_comments) < batch_size:
                    break

                from_index += batch_size
                logger.debug(f" '{user_id}'  {len(all_content)} ")

            logger.debug(f" '{user_id}' : {len(all_content)} ")
            return all_content

        except Exception as e:
            logger.error(f" '{user_id}' : {e}", exc_info=True)
            return []
