"""The build: stored model responses in, a gated index out.

`build` composes the offline stages in their one fixed order. It makes no
model call and reads no PDF: its inputs are the calibrated blocks, the
requests that were sent, and the raw responses that came back. Running it
twice on the same inputs writes the same bytes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from . import containers, gates, index, stitch, tables, verify
from .calibration import Calibration, CoherenceError
from .models import (
    Entry,
    GateReport,
    IndexManifest,
    Instance,
    Ledger,
    LedgerCheck,
    PageRequest,
    RawTagResult,
    StitchEvent,
    TableShape,
    VerifiedPage,
    VerifyReport,
)


class LedgerFailure(RuntimeError):
    """A gate found a defect the ledger does not know. Nothing was written."""

    def __init__(self, check: LedgerCheck) -> None:
        super().__init__(f"{len(check.new)} finding(s) not in the ledger")
        self.check = check


@dataclass(frozen=True)
class BuildResult:
    verify: VerifyReport
    events: tuple[StitchEvent, ...]
    entries: tuple[Entry, ...]
    instances: tuple[Instance, ...]
    gates: tuple[GateReport, ...]
    table_shapes: tuple[TableShape, ...]
    ledger_check: LedgerCheck | None
    manifest: IndexManifest | None
    instances_outside_flow: int = 0
    cover: containers.Cover | None = None


def build(
    cal: Calibration,
    requests: Sequence[PageRequest],
    raws: Sequence[RawTagResult],
    prompt_version: str,
    *,
    out_dir: Path | None = None,
    ledger: Ledger | None = None,
    allow_shrink: bool = False,
) -> BuildResult:
    """Verify, stitch, add tables, gate, and (when `out_dir` is given) index.

    With a ledger, a finding it does not list raises `LedgerFailure` before
    the index is written: a new defect fails the build. Without a ledger the
    index is written and the caller decides whether to accept the findings
    as the first ledger.
    """
    _check_same_extraction(cal, requests, ledger)
    pages, verify_report = verify.verify_all(requests, raws)
    stitched = stitch.stitch(cal, pages)
    entries = tables.with_tables(cal, stitched.entries)
    instances = stitch.collect_instances(cal, pages)
    left_out = stitch.instances_outside_flow(cal, pages)
    # A page whose response failed was still asked: the gates see it as a
    # tagged page with no claims, so everything on it is unclaimed. The
    # stitcher does not see it, since its openings are unknown.
    asked = {r.request_id: r for r in requests}
    failed = [
        VerifiedPage(request_id=rid, book=asked[rid].book, page=asked[rid].page)
        for rid in verify_report.failed_request_ids
        if rid in asked
    ]
    reports = gates.run_gates(cal, [*pages, *failed], entries, instances)
    shapes = tables.table_shapes(cal, entries)
    # Held by a heading is counted beside claimed by an entry, and is no gate.
    cover = containers.cover(cal, containers.contain(cal), entries, instances, {vp.page for vp in (*pages, *failed)})

    check = gates.check_ledger(reports, ledger) if ledger is not None else None
    if check is not None and not check.ok:
        raise LedgerFailure(check)

    manifest = None
    if out_dir is not None:
        manifest = index.write_index(out_dir, cal, entries, instances, prompt_version, allow_shrink=allow_shrink)

    return BuildResult(
        verify=verify_report,
        events=stitched.events,
        entries=entries,
        instances=instances,
        gates=reports,
        table_shapes=shapes,
        ledger_check=check,
        manifest=manifest,
        instances_outside_flow=left_out,
        cover=cover,
    )


def _check_same_extraction(cal: Calibration, requests: Sequence[PageRequest], ledger: Ledger | None) -> None:
    """Refuse to mix extractions. A stored request holds the blocks it was
    built from, and a stored ledger names the extraction its keys belong to;
    after a re-extraction the same ids name other text, so claims verified
    against the old blocks must not be stitched onto the new ones."""
    sent = [b for r in requests for b in r.blocks]
    differ = [b.id for b in sent if cal.by_id.get(b.id) != b]
    if differ:
        raise CoherenceError(
            f"the stored requests were built from another extraction of {cal.book.book!r}: "
            f"{len(differ)} of {len(sent)} blocks differ, first {differ[0]!r}; build the requests and tag again"
        )
    if ledger is not None and ledger.extraction and ledger.extraction != cal.book.extraction_id:
        raise CoherenceError(
            f"the ledger for {cal.book.book!r} names blocks of extraction {ledger.extraction}, "
            f"the blocks are extraction {cal.book.extraction_id}; pass --accept-ledger to start a new one"
        )


def summary(result: BuildResult) -> dict:
    """The build as numbers: what was checked, what was dropped, what is left.
    Structural only, so it is safe to print, commit, or diff between runs."""
    v = result.verify
    return {
        "pages": {"total": v.pages_total, "failed": v.pages_failed},
        "claims": {
            "total": v.claims_total,
            "kept": v.claims_kept,
            "dropped": dict(sorted(Counter(d.reason for d in v.drops).items())),
        },
        "entries": dict(sorted(Counter(e.kind for e in result.entries).items())),
        "instances": len(result.instances),
        "instances_outside_flow": result.instances_outside_flow,
        "stops": dict(sorted(Counter(e.stop for e in result.entries).items())),
        "stitch": dict(sorted(Counter(e.outcome for e in result.events).items())),
        "gates": {
            g.gate: {
                "status": g.status,
                "checked": g.checked,
                "total": g.total,
                "findings": len(g.findings),
                "folded": sum(f.count for f in g.findings),
            }
            for g in result.gates
        },
        "tables": len(result.table_shapes),
        "containers": asdict(result.cover) if result.cover is not None else None,
    }


def render_summary(result: BuildResult) -> str:
    """The summary as lines for a console."""
    s = summary(result)
    lines = [
        f"pages     {s['pages']['total']} requested, {s['pages']['failed']} failed",
        f"claims    kept {s['claims']['kept']} of {s['claims']['total']}",
    ]
    for reason, n in s["claims"]["dropped"].items():
        lines.append(f"  dropped {n:>5}  {reason}")
    lines.append("entries   " + (", ".join(f"{n} {k}" for k, n in s["entries"].items()) or "none"))
    lines.append(f"instances {s['instances']}")
    if s["instances_outside_flow"]:
        lines.append(f"  left out {s['instances_outside_flow']:>4}  on a block outside the flow (furniture, a skip, a picture)")
    if s["stitch"]:
        lines.append("stitch    " + ", ".join(f"{n} {k}" for k, n in s["stitch"].items()))
    for name, g in s["gates"].items():
        extra = f" ({g['folded']} before folding)" if g["folded"] != g["findings"] else ""
        lines.append(
            f"gate {name:<10} {g['status']:<4} checked {g['checked']} of {g['total']}, {g['findings']} finding(s){extra}"
        )
    for g in result.gates:
        if g.note:
            lines.append(f"  {g.gate}: {g.note}")
    if result.cover is not None:
        lines.append(containers.render_cover(result.cover))
    return "\n".join(lines)
