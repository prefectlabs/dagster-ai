"""Find the entry in a list that refers to the same thing as each input."""

from dataclasses import fields, replace

from .decisions import decision_jobs
from .operations import collection
from .plan import Step
from .types import ConfigurationError, Decision, Match, Unresolved

NONE = "None of these"
QUESTION = (
    "Which option refers to the same thing as the input? Names for the same thing can differ "
    "in spelling, abbreviation or extra details. Options that are only similar or related are "
    f"different things. Choose {NONE!r} when no option is the same."
)


def _positions(items, key):
    """Group candidates by the text the model reads, in input order."""
    if key is not None and not callable(key):
        raise ConfigurationError("match key= must be a function that selects text")
    positions: dict[str, list[int]] = {}
    for i, item in enumerate(items):
        text = key(item) if key is not None else item
        if not isinstance(text, str) or not text.strip():
            raise ConfigurationError(
                "match expects nonempty text candidates. Supply key= for other objects."
            )
        if text == NONE:
            raise ConfigurationError(f"{NONE!r} is reserved for inputs without a match")
        positions.setdefault(text, []).append(i)
    return positions


def _select(answer, items, positions):
    """Replace the chosen text with the original candidate."""
    values = {f.name: getattr(answer, f.name) for f in fields(Decision)}
    if answer.value is None:
        return Match(**values)
    if answer.value == NONE:
        return Match(**values | {"value": None})
    first, *others = positions[answer.value]
    if any(items[i] != items[first] for i in others):
        reason = "several candidates share the matching text"
        return Match(**values | {"value": None, "reason": reason})
    return Match(**values | {"value": items[first]}, index=first)


def match(
    ai,
    data,
    candidates,
    *,
    question,
    key,
    group_size,
    model,
    fallback,
    details,
    min_confidence,
    retry_uncertain,
    on_error,
):
    if type(group_size) is not int or group_size < 2:
        raise ConfigurationError("group_size must be an integer of at least 2")
    items = list(collection(candidates))
    positions = _positions(items, key)
    if not items:
        empty = Match(value=None, model="", cached=False)
        return [empty if details else None for _ in data]

    step = Step("match", "classify", "", (), question, fallback=fallback)
    jobs = list(decision_jobs(ai, data, step, retry_uncertain, model=model))
    options = dict(
        details=True,
        retry_uncertain=ai.retry_uncertain if retry_uncertain is None else retry_uncertain,
        record_errors=on_error == "record",
    )
    cutoff = ai.min_confidence if min_confidence is None else min_confidence

    def ask(requests, **kw):
        questions = [
            replace(jobs[row], step=replace(jobs[row].step, options=(*names, NONE)))
            for row, names in requests
        ]
        return ai.runtime.run(questions, **options, **kw)

    remaining = {row: list(positions) for row in range(len(jobs))}
    answers: dict[int, Decision] = {}
    # Every candidate takes part in one question. The picks advance to the next round.
    while long := [row for row, names in remaining.items() if len(names) > group_size]:
        requests = [
            (row, remaining[row][i : i + group_size])
            for row in long
            for i in range(0, len(remaining[row]), group_size)
        ]
        rounds: dict[int, list[Decision]] = {row: [] for row in long}
        # A pick here only narrows the list, so the cutoff waits for the final answer.
        for (row, _), answer in zip(
            requests, ask(requests, use_cutoff=False, more=True), strict=True
        ):
            rounds[row].append(answer)
        for row, group in rounds.items():
            picks = [a.value for a in group if a.value not in (None, NONE)]
            unanswered = next((a for a in group if a.value is None), None)
            if unanswered is not None:
                answers[row] = unanswered
            elif not picks:
                # No match is as certain as the least certain group.
                weakest = min(group, key=lambda a: -1 if a.confidence is None else a.confidence)
                if cutoff is not None and (
                    weakest.confidence is None or weakest.confidence < cutoff
                ):
                    missing = weakest.confidence is None
                    reason = "missing confidence" if missing else "low confidence"
                    weakest = replace(weakest, value=None, reason=reason)
                answers[row] = weakest
            else:
                remaining[row] = picks
                continue
            del remaining[row]

    final = list(remaining.items())
    answers |= zip(remaining, ask(final, min_confidence=min_confidence), strict=True)
    results = [_select(answers[row], items, positions) for row in range(len(jobs))]
    if details:
        return results
    for result in results:
        if not result.resolved:
            raise Unresolved(result.reason or "required answer unresolved")
    return [result.value for result in results]
