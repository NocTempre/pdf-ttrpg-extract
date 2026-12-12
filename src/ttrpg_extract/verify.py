"""Verify stage: re-execute every model claim against the page's blocks.

A model's response is a list of claims about one page. None of it is trusted.
Each claim is checked against the request the model was shown, and only what
holds is kept:

- an id is citable only if it is one of `request.blocks`; any other id,
  including one from `request.context_before`, is dropped and counted;
- a quote is kept only if it occurs, after folding, inside one cited block.

Nothing is repaired. An id is compared by exact string equality and a quote by
`textnorm.contains`; a claim that fails is dropped with a structural reason.
The only rewrite a kept claim receives is a definition's `block_ids`, which
are reduced to the citable ones, de-duplicated, and put in reading order.

Every function here is pure and deterministic: pages come out in request
order, and drops in request order, then definitions, instances, roles, each in
the order the model listed them.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TypeVar

from pydantic import ValidationError

from .models import (
    Block,
    ClaimType,
    Drop,
    DropReason,
    PageRequest,
    RawTagResult,
    TaggedDefinition,
    TaggedInstance,
    TaggedRole,
    VerifiedPage,
    VerifyReport,
)
from .textnorm import SNIPPET_MAX, contains, fold, snippet

_ClaimT = TypeVar("_ClaimT", TaggedDefinition, TaggedInstance, TaggedRole)

# The PageTags sections, in the order their claims are verified and reported.
_DEFINITIONS, _INSTANCES, _ROLES = "definitions", "instances", "block_roles"
_SECTIONS = (_DEFINITIONS, _INSTANCES, _ROLES)


class _Page:
    """One request's citable blocks, and the drops collected against it."""

    def __init__(self, request: PageRequest) -> None:
        self.request_id = request.request_id
        self.blocks: dict[str, Block] = {block.id: block for block in request.blocks}
        self.drops: list[Drop] = []

    def drop(self, claim_type: ClaimType, reason: DropReason, *, block_id: str | None = None, detail: str = "") -> None:
        # A cited id is model-supplied and unbounded, so an over-long one is
        # cut like any other snippet. Up to the limit it is reported exactly
        # as cited: cleaning it could make an unknown id read as a real one.
        if block_id is not None and len(block_id) > SNIPPET_MAX:
            block_id = snippet(block_id)
        self.drops.append(
            Drop(
                request_id=self.request_id,
                claim_type=claim_type,
                reason=reason,
                block_id=block_id,
                detail=snippet(detail),
            )
        )


def _sections(raw: RawTagResult) -> tuple[Sequence[object], ...] | None:
    """The three claim lists of a response, or None when the response is an
    error or is not shaped like PageTags at all. A missing or null section is
    empty: a gap is a correct outcome. A section holding anything else that
    is not a list is not parseable."""
    if raw.error is not None or raw.payload is None:
        return None
    found: list[Sequence[object]] = []
    for name in _SECTIONS:
        value = raw.payload.get(name)
        if value is None:  # absent or null: the model says there is nothing
            value = []
        if not isinstance(value, (list, tuple)):
            return None
        found.append(value)
    return tuple(found)


def _parse(model_type: type[_ClaimT], item: object) -> tuple[_ClaimT | None, str]:
    """Validate one claim on its own, so a malformed claim costs only itself.

    The failure detail is the first error's field path and error type. It is
    never built from the error message or the offending input, either of which
    would carry the model's text into a report.
    """
    try:
        return model_type.model_validate(item), ""
    except ValidationError as exc:
        first = exc.errors(include_url=False, include_context=False, include_input=False)[0]
        where = ".".join(str(part) for part in first["loc"])
        return None, f"{where}: {first['type']}" if where else str(first["type"])


# A quote shorter than this, after folding, occurs in almost any block and so
# locates nothing. A short block quoted whole is exempt.
MIN_QUOTE = 8


def _too_short(quote: str, blocks) -> bool:
    folded = fold(quote)
    return len(folded) < MIN_QUOTE and not any(fold(block.text) == folded for block in blocks)


def _definition(page: _Page, claim: TaggedDefinition, seen: set[tuple[str, str]]) -> TaggedDefinition | None:
    term = claim.term

    # Unknown ids are reported before anything else can end the check, so an
    # id the request did not contain is always counted.
    cited: dict[str, Block] = {}
    unknown: dict[str, None] = {}
    for block_id in claim.block_ids:
        block = page.blocks.get(block_id)
        if block is None:
            unknown[block_id] = None
        else:
            cited[block_id] = block
    for block_id in unknown:
        page.drop("definition_block", "unknown_block_id", block_id=block_id, detail=term)

    if not fold(claim.term):
        page.drop("definition", "empty_term")
        return None
    if not cited:
        page.drop("definition", "no_valid_blocks", detail=term)
        return None
    ordered = sorted(cited.values(), key=lambda block: block.order)
    first = ordered[0].id
    if not fold(claim.quote):
        page.drop("definition", "empty_quote", block_id=first, detail=term)
        return None
    # One block at a time: a quote that straddles two blocks is in neither.
    if not any(contains(block.text, claim.quote) for block in ordered):
        page.drop("definition", "quote_not_found", block_id=first, detail=term)
        return None
    if _too_short(claim.quote, ordered):
        page.drop("definition", "quote_too_short", block_id=first, detail=term)
        return None
    # The one part of `kind` the blocks can answer: a table entry holds a table.
    if claim.kind == "table" and not any(block.label == "table" for block in ordered):
        page.drop("definition", "kind_without_table", block_id=first, detail=term)
        return None
    key = (fold(claim.term), first)
    if key in seen:
        page.drop("definition", "duplicate", block_id=first, detail=term)
        return None
    seen.add(key)
    return claim.model_copy(update={"block_ids": [block.id for block in ordered]})


def _instance(page: _Page, claim: TaggedInstance) -> TaggedInstance | None:
    term = claim.term
    block = page.blocks.get(claim.block_id)
    if block is None:
        page.drop("instance", "unknown_block_id", block_id=claim.block_id, detail=term)
        return None
    if not fold(claim.term):
        page.drop("instance", "empty_term", block_id=block.id)
        return None
    if not fold(claim.quote):
        page.drop("instance", "empty_quote", block_id=block.id, detail=term)
        return None
    if not contains(block.text, claim.quote):
        page.drop("instance", "quote_not_found", block_id=block.id, detail=term)
        return None
    if _too_short(claim.quote, (block,)):
        page.drop("instance", "quote_too_short", block_id=block.id, detail=term)
        return None
    return claim


def _role(page: _Page, claim: TaggedRole, seen: set[str]) -> TaggedRole | None:
    if claim.block_id not in page.blocks:
        page.drop("role", "unknown_block_id", block_id=claim.block_id, detail=claim.role)
        return None
    if claim.block_id in seen:
        page.drop("role", "duplicate", block_id=claim.block_id, detail=claim.role)
        return None
    seen.add(claim.block_id)
    return claim


def verify_page(request: PageRequest, raw: RawTagResult) -> tuple[VerifiedPage | None, tuple[Drop, ...], int]:
    """Verify one response against the request it answers.

    Returns the verified page, the drops, and the number of claims seen
    (definitions + instances + roles, malformed ones included). The page is
    None, with no drops and no claims, when the response is an error or cannot
    be read as PageTags at all.

    Raises ValueError when `raw` answers a different request: checking one
    page's claims against another page's blocks is a caller's bug, not a
    model's, and must not be reported as drops.
    """
    if raw.request_id != request.request_id:
        raise ValueError(f"raw result {raw.request_id!r} does not answer request {request.request_id!r}")
    sections = _sections(raw)
    if sections is None:
        return None, (), 0
    raw_definitions, raw_instances, raw_roles = sections
    page = _Page(request)

    definitions: list[TaggedDefinition] = []
    seen_definitions: set[tuple[str, str]] = set()
    for n, item in enumerate(raw_definitions):
        parsed, problem = _parse(TaggedDefinition, item)
        if parsed is None:
            page.drop("definition", "schema_invalid", detail=f"{_DEFINITIONS}[{n}] {problem}")
            continue
        kept = _definition(page, parsed, seen_definitions)
        if kept is not None:
            definitions.append(kept)

    instances: list[TaggedInstance] = []
    for n, item in enumerate(raw_instances):
        parsed_instance, problem = _parse(TaggedInstance, item)
        if parsed_instance is None:
            page.drop("instance", "schema_invalid", detail=f"{_INSTANCES}[{n}] {problem}")
            continue
        kept_instance = _instance(page, parsed_instance)
        if kept_instance is not None:
            instances.append(kept_instance)

    roles: list[TaggedRole] = []
    seen_roles: set[str] = set()
    for n, item in enumerate(raw_roles):
        parsed_role, problem = _parse(TaggedRole, item)
        if parsed_role is None:
            page.drop("role", "schema_invalid", detail=f"{_ROLES}[{n}] {problem}")
            continue
        kept_role = _role(page, parsed_role, seen_roles)
        if kept_role is not None:
            roles.append(kept_role)

    verified = VerifiedPage(
        request_id=request.request_id,
        book=request.book,
        page=request.page,
        definitions=tuple(definitions),
        instances=tuple(instances),
        block_roles=tuple(roles),
    )
    seen = len(raw_definitions) + len(raw_instances) + len(raw_roles)
    return verified, tuple(page.drops), seen


def verify_all(requests: Iterable[PageRequest], raws: Iterable[RawTagResult]) -> tuple[tuple[VerifiedPage, ...], VerifyReport]:
    """Verify a run: each request against the raw result with its request id.

    Pages and drops come out in request order. A request with no raw result is
    a failed page. A raw result for a request that is not in `requests` is
    ignored. When several raw results carry one request id, the last one is
    used: a later record supersedes an earlier one.

    Raises ValueError when two requests share a request id, since their
    claims would be counted twice.
    """
    by_id: dict[str, RawTagResult] = {raw.request_id: raw for raw in raws}

    pages: list[VerifiedPage] = []
    drops: list[Drop] = []
    seen_ids: set[str] = set()
    failed: list[str] = []
    pages_total = pages_failed = claims_total = claims_kept = 0
    for request in requests:
        if request.request_id in seen_ids:
            raise ValueError(f"duplicate request id {request.request_id!r}")
        seen_ids.add(request.request_id)
        pages_total += 1
        raw = by_id.get(request.request_id)
        if raw is None:
            pages_failed += 1
            failed.append(request.request_id)
            continue
        page, page_drops, seen = verify_page(request, raw)
        if page is None:
            pages_failed += 1
            failed.append(request.request_id)
            continue
        pages.append(page)
        drops.extend(page_drops)
        claims_total += seen
        claims_kept += len(page.definitions) + len(page.instances) + len(page.block_roles)

    report = VerifyReport(
        pages_total=pages_total,
        pages_failed=pages_failed,
        claims_total=claims_total,
        claims_kept=claims_kept,
        drops=tuple(drops),
        failed_request_ids=tuple(failed),
    )
    return tuple(pages), report
