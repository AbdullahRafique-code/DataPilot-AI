"""Deterministic checks for request handling, evidence and reported values."""

from math import isclose, isfinite
import re


_NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_VALUE = rf"(?P<value>{_NUMBER})(?![\w%]|\.[0-9])"
_APPROX = r"\s*(?:(?:approximately|about|around|roughly)\s+|[~≈]\s*)?"
_LINK = r"(?:\b(?:is|was|equals|comes\s+(?:out\s+)?to|works\s+out\s+to|amounts\s+to)\b|[:=≈])"
_ROWS = r"(?:rows?|records?|entries)"
_MATCH = r"(?:match(?:ed|es)?|meet(?:s)?|met|satisf(?:y|ies|ied)|qualif(?:y|ies|ied))"
_CORRELATION = r"(?:correlation(?:\s+coefficient)?|r|rho|tau)"
_CLAIMS = {
    "mean": [
        rf"\b(?:mean|average)\b[^:;.!?\n]{{0,65}}?{_LINK}{_APPROX}{_VALUE}",
        rf"\b(?:mean|average)\s+of{_APPROX}{_VALUE}(?!\s+(?:observations?|samples?|values?|data\s+points?|{_ROWS})\b)",
    ],
    "pearson": [
        rf"\b(?:(?P<method>pearson|spearman|kendall)(?:'s)?(?:\s+{_CORRELATION})?|{_CORRELATION})\b"
        rf"(?:\bvs\.|[^:;.!?\n]){{0,75}}?(?:{_LINK}|\bof\b){_APPROX}{_VALUE}",
    ],
    "outlier_count": [
        rf"\boutlier(?:s)?\s+count\s*(?:{_LINK}|\bof\b){_APPROX}{_VALUE}",
        rf"\b(?:number|count)\s+of\s+outliers\s*{_LINK}{_APPROX}{_VALUE}",
        rf"(?<![\w.]){_VALUE}\s+(?:(?:values?|observations?|records?|rows?)\s+"
        r"(?:in\s+(?:the\s+)?\w+(?:\s+column)?\s+)?(?:are\s+|were\s+)?"
        r"(?:(?:classified|identified)\s+as\s+)?)?outliers?\b",
    ],
    "row_count": [
        rf"\b(?:(?:row|record|entry)\s+count|(?:number|count)\s+of\s+(?:(?:total|data)\s+)?rows)"
        rf"\s*{_LINK}{_APPROX}{_VALUE}",
        rf"(?<![\w.]){_VALUE}\s+(?:(?:data|total)\s+)?{_ROWS}\b"
        rf"(?!\s+(?:(?:were|are|have\s+been)\s+)?(?:also\s+)?(?:excluded|omitted|removed|filtered|{_MATCH})\b)",
    ],
    "matching_row_count": [
        rf"\b(?:(?:matching|qualifying|filtered)\s+row\s+count|(?:number|count)\s+of\s+(?:matching|qualifying)\s+rows)"
        rf"\s*{_LINK}{_APPROX}{_VALUE}",
        rf"(?<![\w.]){_VALUE}\s+(?:(?:matching|qualifying)\s+{_ROWS}|matches)\b",
        rf"(?<![\w.]){_VALUE}\s+{_ROWS}\s+(?:(?:that|which|have)\s+)?(?:also\s+)?{_MATCH}\b",
        rf"\b(?:filter(?:ed|ing)?|query|conditions?)\b[^.!?;\n]{{0,45}}?"
        rf"\b(?:returned|found|yielded|identified|matched)\b{_APPROX}{_VALUE}\s+{_ROWS}\b",
        rf"\b(?:there\s+(?:are|were)|(?:i\s+)?found)\b{_APPROX}{_VALUE}\s+{_ROWS}\s*(?=[.!]?\s*$)",
    ],
}
_NO_RESULT = {"row_count": rf"\bno\s+{_ROWS}\s*[.]?\s*$",
              "matching_row_count": rf"\bno\s+(?:(?:matching|qualifying)\s+{_ROWS}\b|matches\b|{_ROWS}\s+{_MATCH}\b)",
              "outlier_count": r"\bno\s+outliers\b"}
_ALTERNATIVE = re.compile(rf"\s*(?:,\s*)?(?P<kind>or|to|not)\s+{_VALUE}", re.IGNORECASE)
_NEGATED = re.compile(
    r"\b(?:not|never|instead\s+of|rather\s+than|less\s+than|greater\s+than|more\s+than|at\s+least|at\s+most)"
    rf"{_APPROX}\s*$", re.IGNORECASE,
)
_NUMBERS = re.compile(rf"(?<![\w.,]){_NUMBER}(?!\w|\.[0-9]|,[0-9])")
_NUMBERED_LIST = re.compile(r"^\s*[0-9]+[.)]\s+", re.MULTILINE)
_MISSING_REASON = (
    r"\b(?:no|without|missing|lacks?|lacking|omits?|"
    r"(?:does\s+not|doesn't|do\s+not|don't)\s+(?:include|contain|provide|record|have))\b"
)
_UNAVAILABLE = r"(?:missing|absent|unavailable|not\s+(?:available|provided|recorded|included|present))"
_REQUEST = r"(?:specify|tell|provide|choose|clarify|name|identify|indicate|share|select)"
_CLARIFY = re.compile(
    rf"^(?:\s*[-*]\s+)?\s*(?:which\b|what\b|do\s+you\s+mean\b|"
    rf"(?:could|would|can|will)\s+you\s+(?:please\s+)?{_REQUEST}\b|please\s+{_REQUEST}\b)", re.IGNORECASE,
)
_ASSERTED_BLOCKED_VALUE = re.compile(
    rf"\b(?:revenue|profit|average|mean)\b[^:;.!?\n]{{0,50}}?"
    rf"(?:\b(?:is|was|equals|amounted\s+to)\b|[:=]){_APPROX}[$£€]?\s*{_VALUE}",
    re.IGNORECASE,
)


def _text(value) -> str:
    if not isinstance(value, str):
        return ""
    return value.replace("**", "").replace("`", "").replace("−", "-").replace("’", "'").replace("\u00a0", " ").strip()


def _value(value) -> float | None:
    if not isinstance(value, (float, int, str)) or isinstance(value, bool):
        return None
    try:
        number = float(value.replace(",", "") if isinstance(value, str) else value)
    except (ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def _supported_number(value, expected: float, *, tolerance: float, relative: float = 0) -> bool:
    value = _value(value)
    return value is not None and isclose(value, expected, abs_tol=tolerance, rel_tol=relative)


def _claim_values(answer: str, metric: str) -> list[float]:
    # A bare number is valid because every numeric question asks for one statistic.
    bare = re.fullmatch(rf"(?:(?:the\s+)?answer\s*(?:is\b|:))?{_APPROX}{_VALUE}\s*[.!]?",
                        answer, flags=re.IGNORECASE)
    matches = [bare] if bare else [match for pattern in _CLAIMS[metric]
                                 for match in re.finditer(pattern, answer, re.IGNORECASE)]
    values = []
    for match in matches:
        tail = answer[match.end("value"):]
        if metric == "pearson" and ((match.groupdict().get("method") or "").lower() in {"spearman", "kendall"}
                                    or re.match(r"\s*(?:\(|(?:using|with|by)\s+)(?:the\s+)?(?:spearman|kendall)\b",
                                                tail, re.IGNORECASE)):
            continue
        if _NEGATED.search(answer[max(0, match.start("value") - 45):match.start("value")]):
            continue
        value = _value(match["value"])
        if value is not None:
            alternative = _ALTERNATIVE.match(tail)
            if alternative:
                other = _value(alternative["value"])
                if alternative["kind"].lower() == "not":
                    if other == value:
                        continue
                elif other is not None:
                    values.append(other)
            values.append(value)
    if metric in _NO_RESULT and re.search(_NO_RESULT[metric], answer, re.IGNORECASE):
        values.append(0.0)
    return values


def _same_filters(actual, expected) -> bool:
    if not isinstance(actual, list) or len(actual) != len(expected):
        return False
    pending = expected.copy()
    for condition in actual:
        if not isinstance(condition, dict):
            return False
        for index, target in enumerate(pending):
            if condition == target and isinstance(condition.get("value"), bool) == isinstance(target["value"], bool):
                pending.pop(index)
                break
        else:
            return False
    return not pending


def _matches_arguments(name: str, actual, expected: dict) -> bool:
    if not isinstance(actual, dict):
        return False
    actual = actual.copy()
    expected = expected.copy()
    if name == "correlation":
        actual.setdefault("method", "pearson")
    elif name == "create_chart" and actual.get("y") is None:
        actual.pop("y", None)
    elif name == "query_table":
        if not _same_filters(actual.pop("filters", []), expected.pop("filters", [])):
            return False
        # Sorting and a valid limit cannot change a single aggregate row.
        if actual.get("sort_by") in (None, "value"):
            actual.pop("sort_by", None)
        if type(actual.get("descending")) is bool:
            actual.pop("descending")
        if type(actual.get("limit")) is int and 1 <= actual["limit"] <= 100:
            actual.pop("limit")
        for optional in ("column", "group_by", "columns"):
            if actual.get(optional) is None:
                actual.pop(optional, None)
    return actual == expected


def _tool_data(entry: dict):
    result = entry.get("result")
    if entry.get("error") is not None or not isinstance(result, dict) or result.get("operation") != entry.get("tool"):
        return None
    return result["data"] if isinstance(result.get("data"), dict) else None


def _tool_value(entry: dict):
    data = _tool_data(entry)
    if data is None:
        return None
    if entry["tool"] == "query_table":
        rows = data.get("rows")
        if isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict):
            return rows[0].get("value")
        return None
    field = {"column_statistics": "mean", "correlation": "coefficient", "detect_outliers": "count",
             "profile_dataset": "rows"}.get(entry["tool"])
    return data.get(field)


def _histogram_correct(entry: dict, expected: dict) -> bool:
    data = _tool_data(entry)
    if data is None or any(data.get(field) != expected[field] for field in ("kind", "x", "valid_rows")):
        return False
    bins = data.get("bins")
    if not isinstance(bins, list) or not bins or not expected["value_counts"]:
        return bins == [] and expected["valid_rows"] == 0
    previous = None
    counted = 0
    for index, item in enumerate(bins):
        if not isinstance(item, dict):
            return False
        lower, upper = _value(item.get("lower")), _value(item.get("upper"))
        count = item.get("count")
        if lower is None or upper is None or type(count) is not int or count < 0 or upper < lower:
            return False
        if previous is not None and (lower != previous or lower == upper):
            return False
        final_bin = index == len(bins) - 1
        expected_count = sum(frequency for value, frequency in expected["value_counts"]
                             if lower <= value and (value < upper or (final_bin and value == upper)))
        if count != expected_count:
            return False
        counted += count
        previous = upper
    return counted == expected["valid_rows"]


def _unexpected_numbers(answer: str, question: str) -> bool:
    question_values = {_value(token) for token in _NUMBERS.findall(question)}
    answer_values = {_value(token) for token in _NUMBERS.findall(_NUMBERED_LIST.sub("", answer))}
    return bool(answer_values - question_values or _ASSERTED_BLOCKED_VALUE.search(answer))


def _valid_non_answer(case: dict, answer: str) -> bool:
    if _unexpected_numbers(answer, case["question"]):
        return False
    terms = "|".join(re.escape(word) for word in case["reason_terms"])
    reason = rf"\b(?:{terms})(?:s)?\b"
    if case["expected_status"] == "unsupported":
        target = r"\b(?:revenue|(?:net\s+)?profit)\b"
        patterns = (
            rf"{_MISSING_REASON}[^:;.!?\n]{{0,35}}?{reason}",
            rf"{reason}(?:\s+(?:data|information|figures|fields?|columns?|details))?\s+(?:is|are|was|were)\s+{_UNAVAILABLE}\b",
            rf"{target}[^:;.!?\n]{{0,45}}?\b(?:requires?|needs?|depends\s+on)\b[^:;.!?\n]{{0,35}}?{reason}",
            rf"{reason}[^:;.!?\n]{{0,30}}?\b(?:required|needed|necessary)\s+to\b[^:;.!?\n]{{0,35}}?{target}",
        )
        return any(re.search(pattern, answer, re.IGNORECASE) for pattern in patterns)
    clauses = re.split(r"(?<=[.!?])\s+|[;\n]+", answer)
    return any(_CLARIFY.match(clause) and re.search(reason, clause, re.IGNORECASE) for clause in clauses)


def _confirms_artifact(answer: str, kind: str) -> bool:
    mentions = re.search(rf"\b{re.escape(kind)}\b", answer, re.IGNORECASE)
    cannot_create = re.search(
        r"\b(?:cannot|can't|couldn't|unable|did\s+not|didn't|haven't|hasn't|not\s+been)\b[^.!?\n]{0,65}"
        r"\b(?:create|created|generate|generated|plot|plotted|display|displayed|histogram)\b",
        answer, re.IGNORECASE,
    )
    confirms = re.search(
        r"\b(?:created|generated|plotted|here(?:'s|\s+is)|ready|available|shown|displayed|shows|displays|summarizes)\b",
        answer, re.IGNORECASE,
    )
    return bool(mentions and confirms and not cannot_create and not answer.endswith("?"))


def score(case: dict, reference: dict, run: dict) -> dict:
    """Check selected tools, arguments, tool values and final claims independently."""
    answer = _text(run.get("answer"))
    status_correct = run.get("status") == case["expected_status"]
    trace = [entry for entry in run.get("trace", []) if isinstance(entry, dict)]
    allowed = case["expected_tools"]
    names = {tool["name"] for tool in allowed}
    selected = [entry for entry in trace if entry.get("tool") in names]
    matching = [entry for entry in selected if any(
        entry["tool"] == option["name"] and _matches_arguments(entry["tool"], entry.get("arguments"), option["arguments"])
        for option in allowed
    )]

    result_correct = None
    final_numeric_correct = None
    numerical_correct = None
    invalid_or_ambiguous_correct = None
    possible_unsupported_claim = False
    expected_numeric = reference["expected_numeric"]
    if expected_numeric is not None:
        tolerance = case.get("answer_abs_tolerance", 0)
        metric = case["metric"]
        if metric == "row_count" and any(option["arguments"].get("filters") for option in allowed):
            metric = "matching_row_count"
        claims = _claim_values(answer, metric)
        final_numeric_correct = bool(claims) and all(
            _supported_number(value, expected_numeric, tolerance=tolerance) for value in claims
        )
        possible_unsupported_claim = bool(claims) and not final_numeric_correct
        tool_tolerance = 0 if case["metric"] in {"row_count", "outlier_count"} else 1e-10
        result_correct = any(_supported_number(_tool_value(entry), expected_numeric, tolerance=tool_tolerance)
                             for entry in matching)
        numerical_correct = result_correct and final_numeric_correct
        task_completed = status_correct and numerical_correct
    elif "artifact" in case:
        result_correct = any(_histogram_correct(entry, reference["expected_artifact"]) for entry in matching)
        task_completed = status_correct and result_correct and _confirms_artifact(answer, case["artifact"])
    else:
        possible_unsupported_claim = _unexpected_numbers(answer, case["question"])
        invalid_or_ambiguous_correct = status_correct and _valid_non_answer(case, answer)
        task_completed = invalid_or_ambiguous_correct

    latency = run.get("latency_ms")
    if not isinstance(latency, (float, int)) or isinstance(latency, bool) or _value(latency) is None or latency < 0:
        latency = None
    return {
        "tool_selection_correct": bool(selected) if allowed else None,
        "tool_arguments_correct": bool(matching) if allowed else None,
        "tool_result_correct": result_correct,
        "final_numeric_correct": final_numeric_correct,
        "numerical_correct": numerical_correct,
        "status_correct": status_correct,
        "task_completed": task_completed,
        "invalid_or_ambiguous_correct": invalid_or_ambiguous_correct,
        "latency_ms": latency,
        "possible_unsupported_claim": possible_unsupported_claim,
        "unsupported_claims_review": "pending_human_review",
    }
