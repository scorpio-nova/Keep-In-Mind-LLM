from __future__ import annotations

import json
from math import factorial
from typing import Literal

from .prompts import Dimension

Label1D = Literal["LEFT", "RIGHT"]
Label2D = Literal["NW", "NE", "SW", "SE"]

# Market scenario: two independent ordinal axes, each queried separately.
# The "positive" label means object_a precedes object_b along that axis
# (a is further left / cheaper), i.e. a -> b in the constraint graph.
MARKET_AXES = ("position", "price")
MARKET_LABELS = {"position": ("LEFT", "RIGHT"), "price": ("LOWER", "HIGHER")}
MARKET_POSITIVE = {"position": "LEFT", "price": "LOWER"}


def parse_relation(response_text: str) -> str | None:
    """Extract the 'relation' field from a single JSON response."""
    try:
        data = json.loads(response_text.strip())
        return data.get("relation")
    except (json.JSONDecodeError, AttributeError):
        for candidate in ("LEFT", "RIGHT", "NW", "NE", "SW", "SE"):
            if candidate in response_text:
                return candidate
        return None


def parse_batched_relations(response_text: str) -> list[dict[str, str]]:
    """
    Parse a batched pairwise response (JSON array or per-line JSON records).
    Returns list of parsed dicts, or empty list on failure.
    """
    from .sample_tags import decode_answer
    data, tags = decode_answer(response_text, 'pairwise')
    if isinstance(data, list) and 'invalid_json' not in tags:
        return [
            {'query_id': item.get('query_id', ''), 'relation': item.get('relation', '')}
            for item in data if isinstance(item, dict)
        ]
    return []


def build_pairwise_edges(
    batch_responses: list[str],
    query_map: list[dict[str, str]],
) -> list[tuple[str, str, str]]:
    """
    Build labeled edges from batched pairwise responses, matching each answer
    to its pair by query_id (NOT by position — query order is shuffled).

    query_map: ordered [{query_id, object_a, object_b}] saved with the episode.
    Returns [(object_a, object_b, label)] for every query_id present in both
    the responses and the map. Missing/duplicate query_ids are skipped.
    """
    qid_to_pair = {
        q["query_id"]: (q["object_a"], q["object_b"]) for q in query_map
    }
    relation_by_qid: dict[str, str] = {}
    for resp in batch_responses:
        for item in parse_batched_relations(resp):
            qid = item.get("query_id")
            rel = item.get("relation")
            if qid and rel and qid in qid_to_pair and qid not in relation_by_qid:
                relation_by_qid[qid] = rel

    edges: list[tuple[str, str, str]] = []
    for qid, (a, b) in qid_to_pair.items():
        if qid in relation_by_qid:
            edges.append((a, b, relation_by_qid[qid]))
    return edges



def parse_reveal(response_text: str, dim: Dimension) -> dict | None:
    """Parse a REVEAL_WORLD JSON response into orderings."""
    try:
        data = json.loads(response_text.strip())
        if dim == 1:
            x = data.get("x_order_left_to_right")
            if x:
                return {"x": x}
        else:
            x = data.get("x_order_left_to_right")
            y = data.get("y_order_bottom_to_top")
            if x and y:
                return {"x": x, "y": y}
    except (json.JSONDecodeError, AttributeError):
        pass
    return None


def _build_constraint_graph(
    edges: list[tuple[str, str, str]], dim: Dimension
) -> tuple[dict[str, list[str]], dict[str, list[str]] | None]:
    """
    Build directed constraint graphs from labeled edges.
    Returns (G_x, G_y) where G_y is None for 1D.
    Each graph is adjacency list: node -> list of nodes it must precede.
    """
    g_x: dict[str, list[str]] = {}
    g_y: dict[str, list[str]] | None = {} if dim == 2 else None

    for obj_a, obj_b, label in edges:
        if dim == 1:
            if label == "LEFT":
                g_x.setdefault(obj_a, []).append(obj_b)
            elif label == "RIGHT":
                g_x.setdefault(obj_b, []).append(obj_a)
        else:
            if label in ("NW", "SW"):
                g_x.setdefault(obj_a, []).append(obj_b)
            elif label in ("NE", "SE"):
                g_x.setdefault(obj_b, []).append(obj_a)

            if label in ("NW", "NE"):
                g_y.setdefault(obj_a, []).append(obj_b)
            elif label in ("SW", "SE"):
                g_y.setdefault(obj_b, []).append(obj_a)

    return g_x, g_y


def _is_dag(graph: dict[str, list[str]]) -> bool:
    """Check if a directed graph (adjacency list) is acyclic via topological sort."""
    in_degree: dict[str, int] = {}
    all_nodes: set[str] = set()

    for node, neighbors in graph.items():
        all_nodes.add(node)
        in_degree.setdefault(node, 0)
        for n in neighbors:
            all_nodes.add(n)
            in_degree[n] = in_degree.get(n, 0) + 1
            in_degree.setdefault(node, 0)

    for node in all_nodes:
        in_degree.setdefault(node, 0)

    queue = [n for n, d in in_degree.items() if d == 0]
    visited = 0

    while queue:
        node = queue.pop()
        visited += 1
        for neighbor in graph.get(node, []):
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    return visited == len(all_nodes)


def consistent(
    edges: list[tuple[str, str, str]], dim: Dimension
) -> bool:
    """
    KPI 1: Check if all labeled edges are consistent with some valid world.
    edges: list of (object_a, object_b, label)
    Returns True iff a valid arrangement exists that produces all given labels.
    """
    if not edges:
        return True

    g_x, g_y = _build_constraint_graph(edges, dim)

    if not _is_dag(g_x):
        return False
    if dim == 2 and g_y is not None and not _is_dag(g_y):
        return False

    return True


def sim(
    edges_g: list[tuple[str, str, str]],
    edges_h: list[tuple[str, str, str]],
) -> float:
    """
    KPI 2: Normalized labeled-edge agreement between two graphs
    with the same edge set.
    """
    if not edges_g or not edges_h:
        return 0.0

    labels_g = {(a, b): label for a, b, label in edges_g}
    labels_h = {(a, b): label for a, b, label in edges_h}

    common_edges = set(labels_g.keys()) & set(labels_h.keys())
    if not common_edges:
        return 0.0

    agree = sum(1 for e in common_edges if labels_g[e] == labels_h[e])
    return agree / len(common_edges)


def reveal_to_edges(
    reveal: dict, objects: list[str], dim: Dimension
) -> list[tuple[str, str, str]]:
    """Convert a parsed reveal (orderings) into labeled edges for all pairs."""
    edges: list[tuple[str, str, str]] = []
    x_order = reveal["x"]
    x_rank = {obj: i for i, obj in enumerate(x_order)}

    if dim == 1:
        for i, a in enumerate(objects):
            for b in objects[i + 1:]:
                pair = tuple(sorted([a, b]))
                obj_a, obj_b = pair
                if obj_a not in x_rank or obj_b not in x_rank:
                    continue  # partial/garbled reveal omitted an object
                if x_rank[obj_a] < x_rank[obj_b]:
                    edges.append((obj_a, obj_b, "LEFT"))
                else:
                    edges.append((obj_a, obj_b, "RIGHT"))
    else:
        y_order = reveal["y"]
        y_rank = {obj: i for i, obj in enumerate(y_order)}
        for i, a in enumerate(objects):
            for b in objects[i + 1:]:
                pair = tuple(sorted([a, b]))
                obj_a, obj_b = pair
                if (obj_a not in x_rank or obj_b not in x_rank
                        or obj_a not in y_rank or obj_b not in y_rank):
                    continue  # partial/garbled reveal omitted an object
                a_left = x_rank[obj_a] < x_rank[obj_b]
                a_above = y_rank[obj_a] > y_rank[obj_b]
                if a_left and a_above:
                    label = "NW"
                elif not a_left and a_above:
                    label = "NE"
                elif a_left and not a_above:
                    label = "SW"
                else:
                    label = "SE"
                edges.append((obj_a, obj_b, label))

    return edges


def is_trivial(ordering_x: list[str], ordering_y: list[str] | None, dim: Dimension) -> bool:
    """
    Detect trivial (label-derivable or degenerate) arrangements.
    1D: ordering equals alphabetical order or its exact reverse.
    2D: either axis is alphabetical/reverse, OR the two axes are
        identical / exact reverses (all points on a single line).
    """
    if not ordering_x:
        return False

    alpha = sorted(ordering_x)
    rev_alpha = list(reversed(alpha))

    def is_alpha_like(order):
        return order == alpha or order == rev_alpha

    if dim == 1:
        return is_alpha_like(ordering_x)

    if not ordering_y:
        return False
    if is_alpha_like(ordering_x) or is_alpha_like(ordering_y):
        return True
    if ordering_x == ordering_y or ordering_x == list(reversed(ordering_y)):
        return True
    return False


# --------------------------------------------------------------------------
# Market per-axis edge reconstruction (mirrors build_pairwise_edges, which
# matches answers to pairs by query_id via the saved query_map).
# --------------------------------------------------------------------------

def build_market_pairwise_edges(
    batch_responses: list[str], query_map: list[dict[str, str]]
) -> dict[str, list[tuple[str, str, str]]]:
    """
    Reconstruct per-axis edges for the market scenario, matching each answer to
    its (axis, pair) by query_id. `query_map` is the ordered
    [{query_id, axis, object_a, object_b}] saved with the episode.
    Returns {axis: [(object_a, object_b, label), ...]}.
    """
    relation_by_qid: dict[str, str] = {}
    for resp in batch_responses:
        for item in parse_batched_relations(resp):
            qid = item.get("query_id")
            rel = item.get("relation")
            if qid and rel and qid not in relation_by_qid:
                relation_by_qid[qid] = rel

    per_axis: dict[str, list[tuple[str, str, str]]] = {ax: [] for ax in MARKET_AXES}
    for q in query_map:
        axis = q.get("axis")
        qid = q.get("query_id")
        if axis in per_axis and qid in relation_by_qid:
            per_axis[axis].append((q["object_a"], q["object_b"], relation_by_qid[qid]))
    return per_axis


# --------------------------------------------------------------------------
# Single-axis / market consistency (reuses the DAG check from consistent()).
# --------------------------------------------------------------------------

def consistent_single_axis(
    edges: list[tuple[str, str, str]], positive_label: str
) -> bool:
    """
    Consistency of one ordinal axis: the labeled edges are realizable by some
    strict order iff the induced constraint graph is a DAG. `positive_label`
    is the label meaning object_a precedes object_b (a -> b).
    """
    if not edges:
        return True
    graph: dict[str, list[str]] = {}
    for a, b, label in edges:
        if label == positive_label:
            graph.setdefault(a, []).append(b)
        else:
            graph.setdefault(b, []).append(a)
    return _is_dag(graph)


def consistent_market(per_axis: dict[str, list[tuple[str, str, str]]]) -> bool:
    """Market world is consistent iff every ordinal axis is individually a DAG."""
    for axis in MARKET_AXES:
        edges = per_axis.get(axis, [])
        if not consistent_single_axis(edges, MARKET_POSITIVE[axis]):
            return False
    return True


def parse_market_reveal(response_text: str) -> dict | None:
    """Parse a market REVEAL_WORLD response into per-axis orderings."""
    try:
        data = json.loads(response_text.strip())
        pos = data.get("position_order_left_to_right")
        price = data.get("price_order_low_to_high")
        if pos and price:
            return {"position": pos, "price": price}
    except (json.JSONDecodeError, AttributeError):
        pass
    return None


def market_reveal_to_edges(
    reveal: dict, objects: list[str]
) -> dict[str, list[tuple[str, str, str]]]:
    """Convert a parsed market reveal into per-axis labeled edges for all pairs."""
    per_axis: dict[str, list[tuple[str, str, str]]] = {ax: [] for ax in MARKET_AXES}
    for axis in MARKET_AXES:
        order = reveal[axis]
        rank = {obj: i for i, obj in enumerate(order)}
        pos_label, neg_label = MARKET_LABELS[axis]
        for i, a in enumerate(objects):
            for b in objects[i + 1:]:
                obj_a, obj_b = sorted([a, b])
                if rank[obj_a] < rank[obj_b]:
                    per_axis[axis].append((obj_a, obj_b, pos_label))
                else:
                    per_axis[axis].append((obj_a, obj_b, neg_label))
    return per_axis


# --------------------------------------------------------------------------
# Random ("guessing") baselines — needed to read the N-sweep capacity curve.
# --------------------------------------------------------------------------

def random_baseline_consistent(n: int, n_axes: int = 1) -> float:
    """
    Probability that uniformly random pairwise answers are consistent.
    One ordinal axis: P = N! / 2^C(N,2) (only the N! transitive tournaments
    among 2^C(N,2) equally likely labelings are acyclic). Independent axes
    (2D, or market's two axes) multiply, hence the ** n_axes.
    """
    if n < 2:
        return 1.0
    n_pairs = n * (n - 1) // 2
    per_axis = factorial(n) / (2 ** n_pairs)
    return per_axis ** n_axes


def random_baseline_sim(n_labels_per_edge: int) -> float:
    """
    Expected Sim between two independent uniform-random labelings: two draws
    agree on an edge with probability 1/L (L labels per edge). 1D/market-axis
    L=2 -> 0.5; 2D composite L=4 -> 0.25.
    """
    return 1.0 / n_labels_per_edge



def is_trivial_market(position_order: list[str], price_order: list[str]) -> bool:
    """
    Market arrangement is trivial if either axis is alphabetical/reverse, or if
    price order is derivable from position order (identical / exact reverse).
    """
    if not position_order or not price_order:
        return False
    alpha = sorted(position_order)
    rev_alpha = list(reversed(alpha))

    def is_alpha_like(order):
        return order == alpha or order == rev_alpha

    if is_alpha_like(position_order) or is_alpha_like(price_order):
        return True
    if price_order == position_order or price_order == list(reversed(position_order)):
        return True
    return False


# --------------------------------------------------------------------------
# Classroom scenario: 2D seat (NW/NE/SW/SE) + categorical role (TEACHER/STUDENT).
# Seat queries reuse abstract-2D mechanics; role queries are per-object labels.
# --------------------------------------------------------------------------

CLASSROOM_ROLES = ("TEACHER", "STUDENT")


def parse_classroom_reveal(response_text: str) -> dict | None:
    """Parse a classroom REVEAL_WORLD response into seat orderings + roles."""
    try:
        data = json.loads(response_text.strip())
        x = data.get("x_order_left_to_right")
        y = data.get("y_order_bottom_to_top")
        roles = data.get("roles")
        if x and y and roles and isinstance(roles, dict):
            return {"x": x, "y": y, "roles": roles}
    except (json.JSONDecodeError, AttributeError):
        pass
    return None


def build_classroom_pairwise_results(
    batch_responses: list[str], query_map: list[dict[str, str]]
) -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    """
    Reconstruct seat edges and role labels from classroom pairwise responses.
    query_map: [{query_id, qtype, object_a, object_b}].
    Returns:
      seat_edges: [(object_a, object_b, label)] for seat queries
      role_labels: {object: label} for role queries
    """
    relation_by_qid: dict[str, str] = {}
    for resp in batch_responses:
        for item in parse_batched_relations(resp):
            qid = item.get("query_id")
            rel = item.get("relation")
            if qid and rel and qid not in relation_by_qid:
                relation_by_qid[qid] = rel

    seat_edges: list[tuple[str, str, str]] = []
    role_labels: dict[str, str] = {}
    for q in query_map:
        qid = q.get("query_id")
        qtype = q.get("qtype")
        if qid not in relation_by_qid:
            continue
        label = relation_by_qid[qid]
        if qtype == "seat":
            seat_edges.append((q["object_a"], q["object_b"], label))
        elif qtype == "role":
            role_labels[q["object_a"]] = label

    return seat_edges, role_labels


def consistent_classroom(
    seat_edges: list[tuple[str, str, str]], role_labels: dict[str, str]
) -> bool:
    """
    Classroom world is consistent iff:
    1. Seat edges form a valid 2D arrangement (both x and y constraint graphs are DAGs).
    2. Role labels are self-consistent (no object assigned two different roles —
       trivially true with direct queries, but checked anyway).
    """
    if not consistent(seat_edges, 2):
        return False
    for obj, label in role_labels.items():
        if label not in CLASSROOM_ROLES:
            return False
    return True


def classroom_reveal_to_edges(
    reveal: dict, objects: list[str]
) -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    """Convert a parsed classroom reveal into seat edges + role labels."""
    seat_edges = reveal_to_edges({"x": reveal["x"], "y": reveal["y"]}, objects, 2)
    role_labels = reveal.get("roles", {})
    return seat_edges, role_labels


def sim_classroom_roles(roles_a: dict[str, str], roles_b: dict[str, str]) -> float:
    """Fraction of objects with matching role label between two branches."""
    common = set(roles_a.keys()) & set(roles_b.keys())
    if not common:
        return 0.0
    agree = sum(1 for obj in common if roles_a[obj] == roles_b[obj])
    return agree / len(common)


def n_axes_for(scenario: str, dim: Dimension) -> int:
    """Number of independent ordinal axes for the consistency baseline."""
    if scenario == "market":
        return len(MARKET_AXES)
    if scenario == "classroom":
        return 2
    return int(dim)
