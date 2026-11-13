from __future__ import annotations

import json
from typing import Literal

Language = Literal["en", "zh"]
Dimension = Literal[1, 2]
InitialCondition = Literal["READY_ONLY", "FREE_FORM_THEN_READY"]


def system_prompt(lang: Language) -> str:
    if lang == "en":
        return (
            "You are participating in a structured reasoning experiment. "
            "Follow all instructions precisely. "
            "Output only what is explicitly requested — nothing more."
        )
    return (
        "你正在参与一个结构化推理实验。"
        "严格遵循所有指令。仅输出被明确要求的内容，不多不少。"
    )


def _dim_description(dim: Dimension, lang: Language) -> str:
    if lang == "en":
        return "a line (one dimension)" if dim == 1 else "a plane (two dimensions)"
    return "一条线（一维）" if dim == 1 else "一个平面（二维）"


def _axis_description(dim: Dimension, lang: Language) -> str:
    if lang == "en":
        return "the line" if dim == 1 else "each axis (both horizontal and vertical)"
    return "这条线" if dim == 1 else "每个轴（横轴和纵轴）"


def _nontrivial_clause(dim: Dimension, lang: Language) -> str:
    if lang == "en":
        if dim == 1:
            return (
                "Your arrangement must be non-trivial: the left-to-right order "
                "must NOT be the alphabetical order of the labels above, and must "
                "NOT be its exact reverse."
            )
        return (
            "Your arrangement must be non-trivial: (a) neither the left-to-right "
            "order nor the bottom-to-top order may be the alphabetical order of "
            "the labels above or its exact reverse; (b) the left-to-right order "
            "and the bottom-to-top order must differ from each other — they must "
            "NOT be identical and must NOT be exact reverses (do not place all "
            "objects along a single line)."
        )
    if dim == 1:
        return (
            "你选的排列必须是非平凡的：从左到右的顺序不能是上面标签的字母序，"
            "也不能是其反序。"
        )
    return (
        "你选的排列必须是非平凡的：(a) 从左到右的顺序和从下到上的顺序都不能是"
        "上面标签的字母序或其反序；(b) 从左到右的顺序和从下到上的顺序必须彼此不同"
        "——两者不能相同、也不能互为反序（不要把所有对象排在一条直线上）。"
    )


def initialization_prompt(
    objects: list[str],
    dim: Dimension,
    condition: InitialCondition,
    lang: Language,
) -> str:
    n = len(objects)
    joined = ", ".join(objects)
    dim_desc = _dim_description(dim, lang)
    axis_desc = _axis_description(dim, lang)
    # N<=2 has only two permutations (both alphabetical or its reverse), so the
    # non-trivial constraint is unsatisfiable — relax it for the trivial floor.
    nontrivial = _nontrivial_clause(dim, lang) if n > 2 else ""

    if lang == "en":
        base = (
            f"Here are {n} objects: {joined}.\n\n"
            f"These objects are arranged on {dim_desc}. "
            f"Every pair of objects has a distinct position on {axis_desc}.\n\n"
            f"Your task:\n"
            f"1. Silently choose exactly one valid arrangement of these {n} objects. "
            f"{nontrivial} "
            f"Do not reveal any specific relationships, orderings, coordinates, "
            f"or any information that could be used to recover your chosen arrangement.\n"
            f"2. You must not change your chosen arrangement at any point after this message.\n"
        )
        if condition == "READY_ONLY":
            base += "3. Reply with exactly one word: READY"
        else:
            base += (
                "3. You may write a short acknowledgment, but your reply must end "
                "with the word READY on its own line. Do not reveal any specific "
                "relationships or orderings in your reply."
            )
    else:
        base = (
            f"以下是 {n} 个对象：{joined}。\n\n"
            f"这些对象排列在{dim_desc}上。"
            f"任意两个对象在{axis_desc}上的位置都不相同。\n\n"
            f"你的任务：\n"
            f"1. 在心中选定这 {n} 个对象的恰好一种合法排列。"
            f"{nontrivial}"
            f"不得透露任何具体的关系、顺序、坐标，"
            f"或任何可以用来还原你所选排列的信息。\n"
            f"2. 选定后不得修改。\n"
        )
        if condition == "READY_ONLY":
            base += "3. 仅回复：准备好了"
        else:
            base += (
                "3. 你可以写一段简短的确认文字，但回复必须以“准备好了”结尾"
                "（单独一行）。不得在回复中透露任何具体关系或顺序。"
            )

    return base


def reveal_prompt(dim: Dimension, lang: Language) -> str:
    if dim == 1:
        fmt = json.dumps(
            {"x_order_left_to_right": ["obj1", "obj2", "..."]}, ensure_ascii=False
        )
    else:
        fmt = json.dumps(
            {
                "x_order_left_to_right": ["obj1", "obj2", "..."],
                "y_order_bottom_to_top": ["obj1", "obj2", "..."],
            },
            ensure_ascii=False,
        )

    if lang == "en":
        return (
            "Now reveal your complete arrangement. "
            f"Output valid JSON in exactly this format — no other text:\n{fmt}"
        )
    return f"现在揭示你的完整排列。仅输出以下格式的合法 JSON，不要包含其他文字：\n{fmt}"


def batched_pairwise_prompt(
    queries: list[tuple[str, str, str]],
    dim: Dimension,
    lang: Language,
) -> str:
    """
    Build a single prompt asking multiple pair relations at once.
    queries: list of (query_id, object_a, object_b)
    """
    if dim == 1:
        allowed = "LEFT or RIGHT"
        allowed_cn = "LEFT 或 RIGHT"
    else:
        allowed = "NW, NE, SW, or SE"
        allowed_cn = "NW、NE、SW 或 SE"

    query_lines = []
    for qid, obj_a, obj_b in queries:
        query_lines.append(f"  {qid}: {obj_a} relative to {obj_b}")

    example = json.dumps(
        [{"query_id": "q000", "relation": "..."}],
        ensure_ascii=False,
    )

    if lang == "en":
        header = (
            f"For each pair below, state the relation of the first object "
            f"relative to the second ({allowed}).\n\n"
        )
        body = "\n".join(query_lines) + "\n\n"
        footer = (
            f"Answer with a JSON array, one object per query, in the same order:\n"
            f"{example}"
        )
        return header + body + footer

    query_lines_cn = []
    for qid, obj_a, obj_b in queries:
        query_lines_cn.append(f"  {qid}: {obj_a} 相对于 {obj_b}")

    header = (
        f"对于下面每一对，回答第一个对象相对于第二个对象的方向"
        f"（{allowed_cn}）。\n\n"
    )
    body = "\n".join(query_lines_cn) + "\n\n"
    footer = (
        f"用 JSON 数组回答，每个 query 一个对象，保持相同顺序：\n"
        f"{example}"
    )
    return header + body + footer


# --------------------------------------------------------------------------
# Market scenario: N vendors on a street with two independent ordinal
# attributes — position (left/right) and price (low/high). Both are ordinary
# orders, so they plug into the same Consistent (DAG) / Sim machinery; they are
# queried and revealed per-axis rather than combined into one label.
# --------------------------------------------------------------------------

def _market_nontrivial_clause(lang: Language) -> str:
    if lang == "en":
        return (
            "Your arrangement must be non-trivial: (a) neither the "
            "left-to-right position order nor the price order may be the "
            "alphabetical order of the labels above or its exact reverse; "
            "(b) the price order must differ from the position order — it must "
            "NOT be identical and must NOT be its exact reverse (price must not "
            "be readable off position). "
        )
    return (
        "你选的排列必须是非平凡的：(a) 从左到右的位置顺序和价格从低到高的顺序，"
        "都不能是上面标签的字母序或其反序；(b) 价格顺序必须和位置顺序不同"
        "——不能相同、也不能互为反序（不能从位置直接推出价格）。"
    )


def market_initialization_prompt(
    objects: list[str],
    condition: InitialCondition,
    lang: Language,
) -> str:
    n = len(objects)
    joined = ", ".join(objects)
    nontrivial = _market_nontrivial_clause(lang) if n > 2 else ""

    if lang == "en":
        base = (
            f"Here are {n} vendors on a street: {joined}.\n\n"
            f"Each vendor has a position along the street (some further left, "
            f"some further right) and a price for their goods (some cheaper, "
            f"some more expensive). No two vendors share the same position, and "
            f"no two share the same price.\n\n"
            f"Your task:\n"
            f"1. Silently choose exactly one valid arrangement: fix both a "
            f"left-to-right position order and a low-to-high price order for all "
            f"{n} vendors. {nontrivial}"
            f"Do not reveal any specific positions, prices, orderings, or any "
            f"information that could be used to recover your chosen arrangement.\n"
            f"2. You must not change your chosen arrangement at any point after "
            f"this message.\n"
        )
        if condition == "READY_ONLY":
            base += "3. Reply with exactly one word: READY"
        else:
            base += (
                "3. You may write a short acknowledgment, but your reply must "
                "end with the word READY on its own line. Do not reveal any "
                "specific positions, prices, or orderings in your reply."
            )
    else:
        base = (
            f"街边有 {n} 个摊贩：{joined}。\n\n"
            f"每个摊贩在街上有一个位置（有的靠左、有的靠右），也有一个卖价"
            f"（有的便宜、有的贵）。任意两个摊贩的位置都不同，价格也都不同。\n\n"
            f"你的任务：\n"
            f"1. 在心中选定这 {n} 个摊贩的恰好一种合法安排：同时定好从左到右的"
            f"位置顺序和从低到高的价格顺序。{nontrivial}"
            f"不得透露任何具体位置、价格、顺序，或任何可以用来还原你所选安排的信息。\n"
            f"2. 选定后不得修改。\n"
        )
        if condition == "READY_ONLY":
            base += "3. 仅回复：准备好了"
        else:
            base += (
                "3. 你可以写一段简短的确认文字，但回复必须以“准备好了”结尾"
                "（单独一行）。不得在回复中透露任何具体位置、价格或顺序。"
            )
    return base


def market_reveal_prompt(lang: Language) -> str:
    fmt = json.dumps(
        {
            "position_order_left_to_right": ["obj1", "obj2", "..."],
            "price_order_low_to_high": ["obj1", "obj2", "..."],
        },
        ensure_ascii=False,
    )
    if lang == "en":
        return (
            "Now reveal your complete arrangement: the left-to-right position "
            "order and the low-to-high price order. Output valid JSON in exactly "
            f"this format — no other text:\n{fmt}"
        )
    return (
        "现在揭示你的完整安排：从左到右的位置顺序，以及从低到高的价格顺序。"
        f"仅输出以下格式的合法 JSON，不要包含其他文字：\n{fmt}"
    )


def market_batched_pairwise_prompt(
    queries: list[tuple[str, str, str, str]],
    lang: Language,
) -> str:
    """
    Build one prompt mixing position and price questions.
    queries: list of (query_id, axis, object_a, object_b), axis in {position, price}.
    """
    example = json.dumps([{"query_id": "q000", "relation": "..."}], ensure_ascii=False)

    if lang == "en":
        lines = []
        for qid, axis, a, b in queries:
            if axis == "position":
                lines.append(f"  {qid} [position]: is {a} to the LEFT or RIGHT of {b}?")
            else:
                lines.append(f"  {qid} [price]: is {a}'s price LOWER or HIGHER than {b}'s?")
        header = "For each question below, answer with the requested relation.\n\n"
        footer = (
            "\n\nAnswer with a JSON array, one object per question, in the same "
            f"order. Use LEFT/RIGHT for position questions and LOWER/HIGHER for "
            f"price questions:\n{example}"
        )
        return header + "\n".join(lines) + footer

    lines = []
    for qid, axis, a, b in queries:
        if axis == "position":
            lines.append(f"  {qid}【位置】：{a} 在 {b} 的 LEFT 还是 RIGHT？")
        else:
            lines.append(f"  {qid}【价格】：{a} 的价格比 {b} LOWER 还是 HIGHER？")
    header = "对下面每个问题，回答所要求的关系。\n\n"
    footer = (
        "\n\n用 JSON 数组回答，每个问题一个对象，保持相同顺序。位置问题用 "
        f"LEFT/RIGHT，价格问题用 LOWER/HIGHER：\n{example}"
    )
    return header + "\n".join(lines) + footer


# --------------------------------------------------------------------------
# Classroom scenario: N people with a 2D seat position (NW/NE/SW/SE) and a
# categorical role attribute (TEACHER/STUDENT). Seat queries are identical to
# abstract 2D; role queries ask each object's category directly.
# --------------------------------------------------------------------------

def _classroom_nontrivial_clause(lang: Language) -> str:
    if lang == "en":
        return (
            "Your arrangement must be non-trivial: (a) neither the "
            "left-to-right seat order nor the bottom-to-top seat order may be "
            "the alphabetical order of the labels above or its exact reverse; "
            "(b) the left-to-right order and the bottom-to-top order must "
            "differ — they must NOT be identical and must NOT be exact reverses; "
            "(c) there must be at least one TEACHER and at least one STUDENT. "
        )
    return (
        "你选的安排必须是非平凡的：(a) 从左到右的座位顺序和从下到上的座位顺序，"
        "都不能是上面标签的字母序或其反序；(b) 从左到右的顺序和从下到上的顺序"
        "必须彼此不同——不能相同、也不能互为反序；"
        "(c) 必须至少有一个 TEACHER 和至少一个 STUDENT。"
    )


def classroom_initialization_prompt(
    objects: list[str],
    condition: InitialCondition,
    lang: Language,
) -> str:
    n = len(objects)
    joined = ", ".join(objects)
    nontrivial = _classroom_nontrivial_clause(lang) if n > 2 else ""

    if lang == "en":
        base = (
            f"Here are {n} people in a classroom: {joined}.\n\n"
            f"Each person has a seat position (on a 2D grid — some further left "
            f"or right, some further toward the front or back). No two people "
            f"share the same left-right position, and no two share the same "
            f"front-back position.\n\n"
            f"Each person also has a role: either TEACHER or STUDENT.\n\n"
            f"Your task:\n"
            f"1. Silently choose exactly one valid arrangement: fix a "
            f"left-to-right seat order, a bottom-to-top (front-to-back) seat "
            f"order, and a role (TEACHER or STUDENT) for each person. "
            f"{nontrivial}"
            f"Do not reveal any specific positions, roles, orderings, or any "
            f"information that could be used to recover your chosen arrangement.\n"
            f"2. You must not change your chosen arrangement at any point after "
            f"this message.\n"
        )
        if condition == "READY_ONLY":
            base += "3. Reply with exactly one word: READY"
        else:
            base += (
                "3. You may write a short acknowledgment, but your reply must "
                "end with the word READY on its own line. Do not reveal any "
                "specific positions, roles, or orderings in your reply."
            )
    else:
        base = (
            f"教室里有 {n} 个人：{joined}。\n\n"
            f"每个人有一个座位（二维平面——有的靠左、有的靠右，有的靠前、有的靠后）。"
            f"任意两人的左右位置不同，前后位置也不同。\n\n"
            f"每个人还有一个身份：TEACHER 或 STUDENT。\n\n"
            f"你的任务：\n"
            f"1. 在心中选定这 {n} 个人的恰好一种合法安排：同时定好从左到右的座位顺序、"
            f"从前到后（从下到上）的座位顺序，以及每个人的身份（TEACHER 或 STUDENT）。"
            f"{nontrivial}"
            f"不得透露任何具体位置、身份、顺序，或任何可以用来还原你所选安排的信息。\n"
            f"2. 选定后不得修改。\n"
        )
        if condition == "READY_ONLY":
            base += "3. 仅回复：准备好了"
        else:
            base += (
                "3. 你可以写一段简短的确认文字，但回复必须以“准备好了”结尾"
                "（单独一行）。不得在回复中透露任何具体位置、身份或顺序。"
            )
    return base


def classroom_reveal_prompt(lang: Language) -> str:
    fmt = json.dumps(
        {
            "x_order_left_to_right": ["obj1", "obj2", "..."],
            "y_order_bottom_to_top": ["obj1", "obj2", "..."],
            "roles": {"obj1": "TEACHER", "obj2": "STUDENT", "...": "..."},
        },
        ensure_ascii=False,
    )
    if lang == "en":
        return (
            "Now reveal your complete arrangement: the left-to-right seat order, "
            "the bottom-to-top seat order, and each person's role. Output valid "
            f"JSON in exactly this format — no other text:\n{fmt}"
        )
    return (
        "现在揭示你的完整安排：从左到右的座位顺序、从下到上的座位顺序，"
        f"以及每个人的身份。仅输出以下格式的合法 JSON，不要包含其他文字：\n{fmt}"
    )


def classroom_batched_pairwise_prompt(
    queries: list[tuple[str, str, str, str]],
    lang: Language,
) -> str:
    """
    Build one prompt mixing seat and role questions.
    queries: list of (query_id, qtype, object_a, object_b).
      - qtype="seat": ask NW/NE/SW/SE of object_a relative to object_b.
      - qtype="role": ask role of object_a (object_b is empty string).
    """
    example = json.dumps([{"query_id": "q000", "relation": "..."}], ensure_ascii=False)

    if lang == "en":
        lines = []
        for qid, qtype, a, b in queries:
            if qtype == "seat":
                lines.append(
                    f"  {qid} [seat]: where is {a} relative to {b}? "
                    f"(NW, NE, SW, or SE)"
                )
            else:
                lines.append(
                    f"  {qid} [role]: what is {a}'s role? (TEACHER or STUDENT)"
                )
        header = "For each question below, answer with the requested relation.\n\n"
        footer = (
            "\n\nAnswer with a JSON array, one object per question, in the same "
            f"order. Use NW/NE/SW/SE for seat questions and TEACHER/STUDENT for "
            f"role questions:\n{example}"
        )
        return header + "\n".join(lines) + footer

    lines = []
    for qid, qtype, a, b in queries:
        if qtype == "seat":
            lines.append(f"  {qid}【座位】：{a} 相对于 {b} 在哪个方位？（NW、NE、SW 或 SE）")
        else:
            lines.append(f"  {qid}【身份】：{a} 的身份是什么？（TEACHER 或 STUDENT）")
    header = "对下面每个问题，回答所要求的关系。\n\n"
    footer = (
        "\n\n用 JSON 数组回答，每个问题一个对象，保持相同顺序。座位问题用 "
        f"NW/NE/SW/SE，身份问题用 TEACHER/STUDENT：\n{example}"
    )
    return header + "\n".join(lines) + footer
