        self.es_client = es_client
        self.ai_service = ai_service
        self.temperature = temperature

        experiment_config = Config.get_experiment_config()
        self.experiment_mode = experiment_config["experiment_mode"]

        self._validate_pim()

        if self.experiment_mode == "control":
            logger.info("")
        else:
            logger.info("")

    def _validate_pim(self):

        for primitive, influences in self.PIM.items():
            if list(influences.keys()) != self.PERSONALITY_DIMENSIONS:
                raise ValueError(
                    f"PIM'{primitive}'"
                    f": {self.PERSONALITY_DIMENSIONS}, : {list(influences.keys())}"
                )

    def get_strategy_and_arguments(self, ocean_scores: Dict[str, float], start_belief_id: str, opponent_belief_id: str = None) -> Tuple[str, List[str]]:

        if self.experiment_mode == "control":
            return self.get_control_group_output(start_belief_id)

        primitive_name = self._select_primitive(ocean_scores)

        arguments = []
        success_metrics = {'total_args': 0, 'graph_args': 0, 'ai_args': 0}

        try:

            if primitive_name == 'FindStrongestSupport':
                arguments, success_metrics = self._find_strongest_support_with_metrics(start_belief_id)
            elif primitive_name == 'FindEvidenceCluster':
                arguments, success_metrics = self._find_evidence_cluster_with_metrics(start_belief_id)
            elif primitive_name == 'IdentifyContradiction':
                main_contradiction, success_metrics = self._identify_contradiction_with_metrics(start_belief_id)
                arguments = [main_contradiction] if main_contradiction else []
            elif primitive_name == 'DismantleSupport':
                arguments, success_metrics = self._dismantle_support_with_metrics(start_belief_id)
            elif primitive_name == 'TraceNegativeCascade':
                arguments, success_metrics = self._trace_negative_cascade_with_metrics(start_belief_id)
            elif primitive_name == 'SeekCommonGround':
                if opponent_belief_id:
                    common_ground, success_metrics = self._seek_common_ground_with_metrics(start_belief_id, opponent_belief_id)
                    arguments = [common_ground] if common_ground else []
                else:
                    arguments = [""]
                    success_metrics = {'total_args': 1, 'graph_args': 0, 'ai_args': 0}
            elif primitive_name == 'StateSimpleFacts':
                arguments, success_metrics = self._state_simple_facts_with_metrics(start_belief_id)
            else:
                start_node = self.es_client.get(index="beliefs", id=start_belief_id, _source=["belief_summary"])
                arguments = [f"'{start_node['_source']['belief_summary']}'"]
                success_metrics = {'total_args': 1, 'graph_args': 0, 'ai_args': 1}

        except Exception as e:
            arguments = [f""]
            success_metrics = {'total_args': 1, 'graph_args': 0, 'ai_args': 0}

        self._update_belief_confidence(start_belief_id, primitive_name, success_metrics)

        return primitive_name, arguments

    def get_control_group_output(self, start_belief_id: str) -> Tuple[str, List[str]]:
        try:

            res = self.es_client.get(index="beliefs", id=start_belief_id, _source=["belief_summary"])
            belief_content = res['_source']['belief_summary']

            arguments = [belief_content]

            logger.info(f"")

            return "control_output", arguments

        except Exception as e:
            logger.error(f"")
            return "control_output", [f" {start_belief_id} "]

    def _select_primitive(self, ocean_scores: Dict[str, float]) -> str:

        activation_scores = self._calculate_activation_scores(ocean_scores)
        probabilities = self._apply_softmax(activation_scores)
        selected_primitive = np.random.choice(self.PRIMITIVES, p=probabilities)
        return selected_primitive

    def _update_belief_confidence(self, belief_id: str, strategy_used: str, success_metrics: Dict[str, int]):

        try:

            if success_metrics['total_args'] == 0:
                coverage_ratio = 0.0
            else:
                coverage_ratio = success_metrics['graph_args'] / success_metrics['total_args']

            strategy_weights = {
                'FindStrongestSupport': 0.015,
                'FindEvidenceCluster': 0.012,
                'IdentifyContradiction': 0.008,
                'DismantleSupport': 0.010,
                'TraceNegativeCascade': 0.010,
                'SeekCommonGround': 0.005,
                'StateSimpleFacts': 0.018,
            }

            base_adjustment = strategy_weights.get(strategy_used, 0.10)

            confidence_delta = base_adjustment * (2 * coverage_ratio - 1)

            current_doc = self.es_client.get(index="beliefs", id=belief_id, _source=["confidence"])
            current_confidence = current_doc['_source'].get('confidence', 0.5)

            new_confidence = max(0.0, min(1.0, current_confidence + confidence_delta))

            self.es_client.update(
                index="beliefs",
                id=belief_id,
                body={
                    "doc": {
                        "confidence": new_confidence,
                        "last_confidence_update": {
                            "strategy_used": strategy_used,
                            "coverage_ratio": coverage_ratio,
                            "delta_applied": confidence_delta,
                            "previous_confidence": current_confidence
                        }
                    }
                }
            )

                  f"(: {strategy_used}, : {coverage_ratio:.2f})")

        except Exception as e:

    def _find_strongest_support_with_metrics(self, start_node_id: str, max_depth: int = 2, min_weight: float = 0.5) -> Tuple[List[str], Dict[str, int]]:

        path = []
        current_node_id = start_node_id
        graph_sourced_count = 0
        ai_sourced_count = 0

        for _ in range(max_depth):
            try:
                res = self.es_client.get(index="beliefs", id=current_node_id, _source=["belief_summary", "relation_edges"])
                current_node = res['_source']
                path.append(current_node['belief_summary'])
                graph_sourced_count += 1

                strongest_support_edge = None
                max_w = -1

                if 'relation_edges' in current_node:
                    for edge in current_node['relation_edges']:
                        if edge.get('relation_category') == '' and edge.get('weight', 0) >= min_weight:
                            if edge['weight'] > max_w:
                                max_w = edge['weight']
                                strongest_support_edge = edge

                if strongest_support_edge:
                    current_node_id = strongest_support_edge['target_node_id']
                else: break
            except Exception as e:
                break

        if len(path) < 2:
            try:
                if path:
                    support_content = self.ai_service.generate_evidence_for_content(path[0])
                    path.append(support_content)
                    ai_sourced_count += 1
                else:
                    try:
                        res = self.es_client.get(index="beliefs", id=start_node_id, _source=["belief_summary"])
                        belief = res['_source']['belief_summary']
                        path.append(belief)
                        graph_sourced_count += 1
                        support_content = self.ai_service.generate_evidence_for_content(belief)
                        path.append(support_content)
                        ai_sourced_count += 1
                    except:
                        path = ["", ""]
                        ai_sourced_count += 2
            except Exception as e:
                if not path:
                    path = [""]
                    ai_sourced_count += 1

        metrics = {
            'total_args': len(path),
            'graph_args': graph_sourced_count,
            'ai_args': ai_sourced_count
        }

        return path, metrics

    def _find_strongest_support(self, start_node_id: str, max_depth: int = 2, min_weight: float = 0.5) -> List[str]:

        path = []
        current_node_id = start_node_id
        for _ in range(max_depth):
            try:
                res = self.es_client.get(index="beliefs", id=current_node_id, _source=["belief_summary", "relation_edges"])
                current_node = res['_source']
                path.append(current_node['belief_summary'])

                strongest_support_edge = None
                max_w = -1

                if 'relation_edges' in current_node:
                    for edge in current_node['relation_edges']:
                        if edge.get('relation_category') == '' and edge.get('weight', 0) >= min_weight:
                            if edge['weight'] > max_w:
                                max_w = edge['weight']
                                strongest_support_edge = edge

                if strongest_support_edge:
                    current_node_id = strongest_support_edge['target_node_id']
                else: break
            except Exception as e:

                break

        if len(path) < 2:
            try:
                if path:
                    support_content = self.ai_service.generate_evidence_for_content(path[0])
                    path.append(support_content)
                else:
                    try:
                        res = self.es_client.get(index="beliefs", id=start_node_id, _source=["belief_summary"])
                        belief = res['_source']['belief_summary']
                        path.append(belief)
                        support_content = self.ai_service.generate_evidence_for_content(belief)
                        path.append(support_content)
                    except:
                        path = ["", ""]
            except Exception as e:
                if not path: path = [""]

        return path

    def _find_evidence_cluster_with_metrics(self, start_node_id: str, max_nodes: int = 3) -> Tuple[List[str], Dict[str, int]]:

        evidence_nodes = []
        belief_summary = ""
        graph_sourced_count = 0
        ai_sourced_count = 0

        try:
            res = self.es_client.get(index="beliefs", id=start_node_id, _source=["belief_summary", "relation_edges"])
            start_node = res['_source']
            belief_summary = start_node.get('belief_summary', belief_summary)

            evidence_edges = []
            if 'relation_edges' in start_node:
                for edge in start_node['relation_edges']:
                    if edge.get('relation_type') in ['is_evidence_for', 'is_example_of']:
                        evidence_edges.append(edge)

            evidence_edges.sort(key=lambda x: x.get('weight', 0), reverse=True)
            target_ids = [edge['target_node_id'] for edge in evidence_edges[:max_nodes]]

            if target_ids:
                mget_res = self.es_client.mget(index="beliefs", body={"ids": target_ids}, _source=["belief_summary"])
                for doc in mget_res['docs']:
                    if doc.get('found'):
                        evidence_nodes.append(doc['_source']['belief_summary'])
                        graph_sourced_count += 1
        except Exception as e:
            pass

        if len(evidence_nodes) < max_nodes:
            try:
                needed = max_nodes - len(evidence_nodes)
                for _ in range(needed):
                    evidence = self.ai_service.generate_evidence_for_content(belief_summary)
                    evidence_nodes.append(evidence)
                    ai_sourced_count += 1
            except Exception as e:
                if not evidence_nodes:
                    evidence_nodes = ["", ""]
                    ai_sourced_count += 2

        metrics = {
            'total_args': len(evidence_nodes[:max_nodes]),
            'graph_args': graph_sourced_count,
            'ai_args': ai_sourced_count
        }

        return evidence_nodes[:max_nodes], metrics

    def _find_evidence_cluster(self, start_node_id: str, max_nodes: int = 3) -> List[str]:

        evidence_nodes = []
        belief_summary = ""
        try:
            res = self.es_client.get(index="beliefs", id=start_node_id, _source=["belief_summary", "relation_edges"])
            start_node = res['_source']
            belief_summary = start_node.get('belief_summary', belief_summary)

            evidence_edges = []
            if 'relation_edges' in start_node:
                for edge in start_node['relation_edges']:
                    if edge.get('relation_type') in ['is_evidence_for', 'is_example_of']:
                        evidence_edges.append(edge)

            evidence_edges.sort(key=lambda x: x.get('weight', 0), reverse=True)
            target_ids = [edge['target_node_id'] for edge in evidence_edges[:max_nodes]]

            if target_ids:
                mget_res = self.es_client.mget(index="beliefs", body={"ids": target_ids}, _source=["belief_summary"])
                for doc in mget_res['docs']:
                    if doc.get('found'):
                        evidence_nodes.append(doc['_source']['belief_summary'])
        except Exception as e:

            pass

        if len(evidence_nodes) < max_nodes:
            try:
                needed = max_nodes - len(evidence_nodes)
                for _ in range(needed):
                    evidence = self.ai_service.generate_evidence_for_content(belief_summary)
                    evidence_nodes.append(evidence)
            except Exception as e:
                if not evidence_nodes:
                    evidence_nodes = ["", ""]

        return evidence_nodes[:max_nodes]

    def _identify_contradiction_with_metrics(self, start_node_id: str) -> Tuple[str, Dict[str, int]]:

        graph_sourced = False

        try:
            res = self.es_client.get(index="beliefs", id=start_node_id, _source=["belief_summary", "relation_edges"])
            start_node = res['_source']
            belief_summary = start_node.get('belief_summary', "")

            strongest_contradiction_edge = None
            max_w = -1

            if 'relation_edges' in start_node:
                for edge in start_node['relation_edges']:
                    if edge.get('relation_category') == '':
                        if edge.get('weight', 0) > max_w:
                            max_w = edge['weight']
                            strongest_contradiction_edge = edge

            if strongest_contradiction_edge:
                target_id = strongest_contradiction_edge['target_node_id']
                target_node = self.es_client.get(index="beliefs", id=target_id, _source=["belief_summary"])
                contradiction = target_node['_source']['belief_summary']
                graph_sourced = True
            else:

                try:
                    contradiction = self.ai_service.generate_excludes_content(belief_summary)
                except Exception as e:
                    contradiction = ""
        except Exception as e:

            try:
                belief_summary = ""
                try:
                    res = self.es_client.get(index="beliefs", id=start_node_id, _source=["belief_summary"])
                    belief_summary = res['_source']['belief_summary']
                except: pass

                contradiction = self.ai_service.generate_excludes_content(belief_summary)
            except Exception as e:
                contradiction = ""

        metrics = {
            'total_args': 1,
            'graph_args': 1 if graph_sourced else 0,
            'ai_args': 0 if graph_sourced else 1
        }

        return contradiction, metrics

    def _identify_contradiction(self, start_node_id: str) -> Tuple[str, str]:

        try:
            res = self.es_client.get(index="beliefs", id=start_node_id, _source=["belief_summary", "relation_edges"])
            start_node = res['_source']
            belief_summary = start_node.get('belief_summary', "")

            strongest_contradiction_edge = None
            max_w = -1

            if 'relation_edges' in start_node:
                for edge in start_node['relation_edges']:
                    if edge.get('relation_category') == '':
                        if edge.get('weight', 0) > max_w:
                            max_w = edge['weight']
                            strongest_contradiction_edge = edge

            if strongest_contradiction_edge:
                target_id = strongest_contradiction_edge['target_node_id']
                target_node = self.es_client.get(index="beliefs", id=target_id, _source=["belief_summary"])
                return target_id, target_node['_source']['belief_summary']
        except Exception as e:

            pass

        try:

            belief_summary = ""
            try:
                res = self.es_client.get(index="beliefs", id=start_node_id, _source=["belief_summary"])
                belief_summary = res['_source']['belief_summary']
            except: pass

            contradiction = self.ai_service.generate_excludes_content(belief_summary)
            return "generated_id", contradiction
        except Exception as e:
            return "error_id", ""

    def _dismantle_support_with_metrics(self, start_node_id: str) -> Tuple[List[str], Dict[str, int]]:

        opponent_node_id, opponent_summary = self._identify_contradiction(start_node_id)
        if not opponent_node_id or opponent_node_id == "error_id":
            metrics = {'total_args': 1, 'graph_args': 0, 'ai_args': 1}
            return [""], metrics

        graph_sourced = False

        try:
            query = { "query": { "nested": { "path": "relation_edges", "query": { "bool": { "must": [
                {"match": {"relation_edges.target_node_id": opponent_node_id}},
                {"match": {"relation_edges.relation_category": ""}}
            ]}}}}}
            response = self.es_client.search(index="beliefs", body=query, _source=["belief_summary", "relation_edges"])

            strongest_pillar_summary = None
            max_w = -1

            for hit in response['hits']['hits']:
                for edge in hit['_source']['relation_edges']:
                    if edge['target_node_id'] == opponent_node_id and edge['relation_category'] == '':
                        if edge.get('weight', 0) > max_w:
                            max_w = edge['weight']
                            strongest_pillar_summary = hit['_source']['belief_summary']

            if strongest_pillar_summary:
                graph_sourced = True
                result = [f"{opponent_summary}{strongest_pillar_summary}"]
            else:

                try:
                    diminish_content = self.ai_service.generate_diminishes_content(opponent_summary)
                    result = [f"{opponent_summary}{diminish_content}"]
                except Exception as e:
                    result = [""]
        except Exception as e:

            try:
                diminish_content = self.ai_service.generate_diminishes_content(opponent_summary)
                result = [f"{opponent_summary}{diminish_content}"]
            except Exception as e:
                result = [""]

        metrics = {
            'total_args': len(result),
            'graph_args': len(result) if graph_sourced else 0,
            'ai_args': 0 if graph_sourced else len(result)
        }

        return result, metrics

    def _dismantle_support(self, start_node_id: str) -> List[str]:

        opponent_node_id, opponent_summary = self._identify_contradiction(start_node_id)
        if not opponent_node_id or opponent_node_id == "error_id":
            return [""]

        try:
            query = { "query": { "nested": { "path": "relation_edges", "query": { "bool": { "must": [
                {"match": {"relation_edges.target_node_id": opponent_node_id}},
                {"match": {"relation_edges.relation_category": ""}}
            ]}}}}}
            response = self.es_client.search(index="beliefs", body=query, _source=["belief_summary", "relation_edges"])

            strongest_pillar_summary = None
            max_w = -1

            for hit in response['hits']['hits']:
                for edge in hit['_source']['relation_edges']:
                    if edge['target_node_id'] == opponent_node_id and edge['relation_category'] == '':
                        if edge.get('weight', 0) > max_w:
                            max_w = edge['weight']
                            strongest_pillar_summary = hit['_source']['belief_summary']

            if strongest_pillar_summary:
                return [f"“{opponent_summary}”“{strongest_pillar_summary}”"]
        except Exception as e:

            pass

        try:
            diminish_content = self.ai_service.generate_diminishes_content(opponent_summary)
            return [f"{opponent_summary}{diminish_content}"]
        except Exception as e:
            return [""]

    def _trace_negative_cascade_with_metrics(self, start_node_id: str, max_depth: int = 2) -> Tuple[List[str], Dict[str, int]]:

        path = []
        current_node_id = start_node_id
        graph_sourced_count = 0
        ai_sourced_count = 0

        for _ in range(max_depth):
            try:
                res = self.es_client.get(index="beliefs", id=current_node_id, _source=["belief_summary", "relation_edges", "emotional_disposition"])
                current_node = res['_source']
                path.append(current_node['belief_summary'])
                graph_sourced_count += 1

                next_hop_edge = None
                max_w = -1

                if 'relation_edges' in current_node:
                    for edge in current_node['relation_edges']:
                        if edge.get('relation_type') in ['causes', 'imply']:
                            target_node = self.es_client.get(index="beliefs", id=edge['target_node_id'], _source=["emotional_disposition"])
                            emotion = target_node['_source'].get('emotional_disposition', {})
                            if emotion.get('fear', 0) > 0.5 or emotion.get('anger', 0) > 0.5:
                                if edge.get('weight', 0) > max_w:
                                    max_w = edge['weight']
                                    next_hop_edge = edge

                if next_hop_edge:
                    current_node_id = next_hop_edge['target_node_id']
                else: break
            except Exception as e:
                break

        if len(path) < 2:
            try:
                if path:
                    negative_consequence = self.ai_service.generate_causes_content(path[0])
                    path.append(negative_consequence)
                    ai_sourced_count += 1
                else:
                    try:
                        res = self.es_client.get(index="beliefs", id=start_node_id, _source=["belief_summary"])
                        belief = res['_source']['belief_summary']
                        path.append(belief)
                        graph_sourced_count += 1
                        negative_consequence = self.ai_service.generate_causes_content(belief)
                        path.append(negative_consequence)
                        ai_sourced_count += 1
                    except:
                        path = ["", ""]
                        ai_sourced_count += 2
            except Exception as e:
                if not path:
                    path = [""]
                    ai_sourced_count += 1

        metrics = {
            'total_args': len(path),
            'graph_args': graph_sourced_count,
            'ai_args': ai_sourced_count
        }

        return path, metrics

    def _trace_negative_cascade(self, start_node_id: str, max_depth: int = 2) -> List[str]:

        path = []
        current_node_id = start_node_id
        for _ in range(max_depth):
            try:
                res = self.es_client.get(index="beliefs", id=current_node_id, _source=["belief_summary", "relation_edges", "emotional_disposition"])
                current_node = res['_source']
                path.append(current_node['belief_summary'])

                next_hop_edge = None
                max_w = -1

                if 'relation_edges' in current_node:
                    for edge in current_node['relation_edges']:
                        if edge.get('relation_type') in ['causes', 'imply']:
                            target_node = self.es_client.get(index="beliefs", id=edge['target_node_id'], _source=["emotional_disposition"])
                            emotion = target_node['_source'].get('emotional_disposition', {})
                            if emotion.get('fear', 0) > 0.5 or emotion.get('anger', 0) > 0.5:
                                if edge.get('weight', 0) > max_w:
                                    max_w = edge['weight']
                                    next_hop_edge = edge

                if next_hop_edge:
                    current_node_id = next_hop_edge['target_node_id']
                else: break
            except Exception as e:

                break

        if len(path) < 2:
            try:
                if path:
                    negative_consequence = self.ai_service.generate_causes_content(path[0])
                    path.append(negative_consequence)
                else:
                    try:
                        res = self.es_client.get(index="beliefs", id=start_node_id, _source=["belief_summary"])
                        belief = res['_source']['belief_summary']
                        path.append(belief)
                        negative_consequence = self.ai_service.generate_causes_content(belief)
                        path.append(negative_consequence)
                    except:
                        path = ["", ""]
            except Exception as e:
                if not path: path = [""]

        return path

    def _seek_common_ground_with_metrics(self, start_node_id: str, opponent_node_id: str, max_search_depth: int = 3) -> Tuple[str, Dict[str, int]]:

        def find_ancestors(node_id, max_depth):
            ancestors = {node_id: 0}
            queue = [(node_id, 0)]
            while queue:
                current_id, depth = queue.pop(0)
                if depth >= max_depth: continue

                query = { "query": { "nested": { "path": "relation_edges", "query": { "bool": { "must": [
                    {"match": {"relation_edges.target_node_id": current_id}},
                    {"match": {"relation_edges.relation_type": "is_example_of"}}
                ]}}}}, "_source": ["_id"]}

                response = self.es_client.search(index="beliefs", body=query)
                for hit in response['hits']['hits']:
                    parent_id = hit['_id']
                    if parent_id not in ancestors:
                        ancestors[parent_id] = depth + 1
                        queue.append((parent_id, depth + 1))
            return ancestors

        graph_sourced = False

        try:
            my_ancestors = find_ancestors(start_node_id, max_search_depth)
            opponent_ancestors = find_ancestors(opponent_node_id, max_search_depth)

            common_ancestor_ids = set(my_ancestors.keys()) & set(opponent_ancestors.keys())

            if not common_ancestor_ids:
                result = ""
            else:
                closest_common_ancestor = min(common_ancestor_ids, key=lambda id: my_ancestors[id] + opponent_ancestors[id])

                if closest_common_ancestor:
                    res = self.es_client.get(index="beliefs", id=closest_common_ancestor, _source=["belief_summary"])
                    result = f"'{res['_source']['belief_summary']}'"
                    graph_sourced = True
                else:
                    result = ""

        except Exception as e:
            result = ""

        metrics = {
            'total_args': 1,
            'graph_args': 1 if graph_sourced else 0,
            'ai_args': 0 if graph_sourced else 1
        }

        return result, metrics

    def _seek_common_ground(self, start_node_id: str, opponent_node_id: str, max_search_depth: int = 3) -> str:

        def find_ancestors(node_id, max_depth):
            ancestors = {node_id: 0}
            queue = [(node_id, 0)]
            while queue:
                current_id, depth = queue.pop(0)
                if depth >= max_depth: continue

                query = { "query": { "nested": { "path": "relation_edges", "query": { "bool": { "must": [
                    {"match": {"relation_edges.target_node_id": current_id}},
                    {"match": {"relation_edges.relation_type": "is_example_of"}}
                ]}}}}, "_source": ["_id"]}

                response = self.es_client.search(index="beliefs", body=query)
                for hit in response['hits']['hits']:
                    parent_id = hit['_id']
                    if parent_id not in ancestors:
                        ancestors[parent_id] = depth + 1
                        queue.append((parent_id, depth + 1))
            return ancestors

        try:
            my_ancestors = find_ancestors(start_node_id, max_search_depth)
            opponent_ancestors = find_ancestors(opponent_node_id, max_search_depth)

            common_ancestor_ids = set(my_ancestors.keys()) & set(opponent_ancestors.keys())

            if not common_ancestor_ids: return ""

            closest_common_ancestor = min(common_ancestor_ids, key=lambda id: my_ancestors[id] + opponent_ancestors[id])

            if closest_common_ancestor:
                res = self.es_client.get(index="beliefs", id=closest_common_ancestor, _source=["belief_summary"])
                return f"'{res['_source']['belief_summary']}'"

        except Exception as e:

        return ""

    def _state_simple_facts_with_metrics(self, start_node_id: str, max_nodes: int = 3, min_edge_weight: float = 0.6, min_belief_confidence: float = 0.7) -> Tuple[List[str], Dict[str, int]]:

        facts = []
        graph_sourced_count = 0

        try:
            res = self.es_client.get(index="beliefs", id=start_node_id, _source=["relation_edges"])
            start_node = res['_source']

            strong_support_edges = []
            if 'relation_edges' in start_node:
                for edge in start_node['relation_edges']:
                    if edge.get('relation_category') == '' and edge.get('weight', 0) > min_edge_weight:
                        strong_support_edges.append(edge)

            target_ids = [edge['target_node_id'] for edge in strong_support_edges]
            if target_ids:
                mget_res = self.es_client.mget(index="beliefs", body={"ids": target_ids}, _source=["belief_summary", "confidence"])

                for doc in mget_res['docs']:
                    if doc.get('found') and doc['_source'].get('confidence', 0) > min_belief_confidence:
                        facts.append(doc['_source']['belief_summary'])
                        graph_sourced_count += 1
        except Exception as e:

        metrics = {
            'total_args': len(facts[:max_nodes]),
            'graph_args': graph_sourced_count,
            'ai_args': 0
        }

        return facts[:max_nodes], metrics

    def _state_simple_facts(self, start_node_id: str, max_nodes: int = 3, min_edge_weight: float = 0.6, min_belief_confidence: float = 0.7) -> List[str]:

        facts = []
        try:
            res = self.es_client.get(index="beliefs", id=start_node_id, _source=["relation_edges"])
            start_node = res['_source']

            strong_support_edges = []
            if 'relation_edges' in start_node:
                for edge in start_node['relation_edges']:
                    if edge.get('relation_category') == '' and edge.get('weight', 0) > min_edge_weight:
                        strong_support_edges.append(edge)

            target_ids = [edge['target_node_id'] for edge in strong_support_edges]
            if not target_ids: return []

            mget_res = self.es_client.mget(index="beliefs", body={"ids": target_ids}, _source=["belief_summary", "confidence"])

            for doc in mget_res['docs']:
                if doc.get('found') and doc['_source'].get('confidence', 0) > min_belief_confidence:
                    facts.append(doc['_source']['belief_summary'])

            return facts[:max_nodes]

        except Exception as e:

        return []

    def _calculate_activation_scores(self, ocean_scores: Dict[str, float]) -> Dict[str, float]:

        scores = {}
        agent_personality_vector = [ocean_scores.get(dim, 0.5) for dim in self.PERSONALITY_DIMENSIONS]
        for primitive, influences in self.PIM.items():
            influence_vector = [influences[dim] for dim in self.PERSONALITY_DIMENSIONS]
            score = np.dot(agent_personality_vector, influence_vector)
            scores[primitive] = score
        return scores

    def _apply_softmax(self, activation_scores: Dict[str, float]) -> np.ndarray:

        scores_vector = np.array([activation_scores[p] for p in self.PRIMITIVES])
        scores_vector *= self.temperature
        exps = np.exp(scores_vector - np.max(scores_vector))
        probabilities = exps / np.sum(exps)
        return probabilities
