
from elasticsearch import Elasticsearch
import logging

logging.getLogger('elastic_transport.transport').setLevel(logging.WARNING)

ES_CLIENT = Elasticsearch(
    "http://localhost:9200",
    request_timeout=300,
    max_retries=3,
    retry_on_timeout=True
)

def setup_database():


    agents_index_name = "agents"
    if not ES_CLIENT.indices.exists(index=agents_index_name):

        agents_mapping = {
            "properties": {
                "user_id": {"type": "keyword"},
                "ocean_personality": {
                    "properties": {
                        "O": {"type": "float"},
                        "C": {"type": "float"},
                        "E": {"type": "float"},
                        "A": {"type": "float"},
                        "N": {"type": "float"}
                    }
                },
                "cognitive_traits": {
                    "properties": {
                        "skepticism_score": {"type": "float"},
                        "verification_threshold": {"type": "float"},
                        "emotional_volatility": {"type": "float"}
                    }
                },
                "followed_posts": {"type": "keyword"},
                "followed_users": {"type": "keyword"},
                "followers": {"type": "keyword"},
                "posts": {"type": "keyword"},
                "comments": {"type": "keyword"}
            }
        }

        ES_CLIENT.indices.create(index=agents_index_name, mappings=agents_mapping)
    else:

    memories_index_name = "memories"
    if not ES_CLIENT.indices.exists(index=memories_index_name):
        memories_mapping = {
            "properties": {
                "memory_id": {"type": "keyword"},
                "user_id": {"type": "keyword"},
                "type": {"type": "keyword"},
                "timestamp": {"type": "date"},
                "content": {"type": "text"},
                "core_proposition": {"type": "text"},
                "embedding": {"type": "dense_vector", "dims": 4096},
                "source": {
                    "properties": {
                        "credibility_score": {"type": "float"}
                    }
                },
                "emotional_impact": {
                    "properties": {
                        "joy": {"type": "float"},
                        "sadness": {"type": "float"},
                        "anger": {"type": "float"},
                        "fear": {"type": "float"},
                        "surprise": {"type": "float"},
                        "trust": {"type": "float"},
                        "disgust": {"type": "float"},
                        "anticipation": {"type": "float"}
                    }
                }
            }
        }
        ES_CLIENT.indices.create(index=memories_index_name, mappings=memories_mapping)
    else:

    historical_memories_index_name = "historical_memories"
    if not ES_CLIENT.indices.exists(index=historical_memories_index_name):

        historical_memories_mapping = {
            "properties": {
                "memory_id": {"type": "keyword"},
                "user_id": {"type": "keyword"},
                "type": {"type": "keyword"},
                "timestamp": {"type": "date"},
                "content": {"type": "text"},
                "core_proposition": {"type": "text"},
                "embedding": {"type": "dense_vector", "dims": 4096},
                "source": {
                    "properties": {
                        "credibility_score": {"type": "float"}
                    }
                },
                "emotional_impact": {
                    "properties": {
                        "joy": {"type": "float"},
                        "sadness": {"type": "float"},
                        "anger": {"type": "float"},
                        "fear": {"type": "float"},
                        "surprise": {"type": "float"},
                        "trust": {"type": "float"},
                        "disgust": {"type": "float"},
                        "anticipation": {"type": "float"}
                    }
                }
            }
        }
        ES_CLIENT.indices.create(index=historical_memories_index_name, mappings=historical_memories_mapping)
    else:

    beliefs_index_name = "beliefs"
    if not ES_CLIENT.indices.exists(index=beliefs_index_name):
        beliefs_mapping = {
            "properties": {
                "node_id": {"type": "keyword"},
                "owner_user_id": {"type": "keyword"},
                "belief_summary": {"type": "text"},
                "embedding": {"type": "dense_vector", "dims": 4096},
                "veracity_score": {"type": "float"},
                "confidence": {"type": "float"},
                "emotional_disposition": {
                    "properties": {
                        "joy": {"type": "float"},
                        "sadness": {"type": "float"},
                        "anger": {"type": "float"},
                        "fear": {"type": "float"},
                        "surprise": {"type": "float"},
                        "trust": {"type": "float"},
                        "disgust": {"type": "float"},
                        "anticipation": {"type": "float"}
                    }
                },
                "evidence_memory_ids": {"type": "keyword"},
                "relation_edges": {
                    "type": "nested",
                    "properties": {
                        "target_node_id": {"type": "keyword"},
                        "relation_category": {"type": "keyword"},
                        "relation_type": {"type": "keyword"},
                        "weight": {"type": "float"},
                        "confidence": {"type": "float"},
                        "explanation": {"type": "text"}
                    }
                }
            }
        }
        ES_CLIENT.indices.create(index=beliefs_index_name, mappings=beliefs_mapping)
    else:

    posts_index_name = "posts"
    if not ES_CLIENT.indices.exists(index=posts_index_name):
        posts_mapping = {
            "properties": {
                "post_id": {"type": "keyword"},
                "title": {"type": "text"},
                "author_id": {"type": "keyword"},
                "timestamp": {"type": "date"},
                "content": {"type": "text"},
                "comments": {"type": "keyword"},
                "followers": {"type": "keyword"},
                "views_count": {"type": "integer"},
                "comments_count": {"type": "integer"}
            }
        }
        ES_CLIENT.indices.create(index=posts_index_name, mappings=posts_mapping)
    else:

    comments_index_name = "comments"
    if not ES_CLIENT.indices.exists(index=comments_index_name):
        comments_mapping = {
            "properties": {
                "comment_id": {"type": "keyword"},
                "author_id": {"type": "keyword"},
                "post_id": {"type": "keyword"},
                "parent_comment_id": {"type": "keyword"},
                "timestamp": {"type": "date"},
                "content": {"type": "text"}
            }
        }
        ES_CLIENT.indices.create(index=comments_index_name, mappings=comments_mapping)
    else:

if __name__ == '__main__':

    try:
        if ES_CLIENT.ping():
            setup_database()
        else:
    except Exception as e:
