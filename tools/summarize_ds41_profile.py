#!/usr/bin/env python3
"""Summarize opt-in DS4.1 JSONL attribution; never infer critical-path speed.

Each file is one engine process. Prefill --request and --native-request filters
refer to independent ID namespaces. Only successful completion records in their
own namespace contribute to aggregates. No inference is performed.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

LIMITS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
LOCATIONS = ("vram_main", "ram_prestaged", "vram_tail", "ram_staged", "disk_staged", "ram_host")
KINDS = {"prefill", "phase", "experts", "placement", "plan_cost", "host_lane", "executor", "engram", "split_projection", "chunk"}
KINDS |= {"executor_observation", "executor_cuda_observation", "executor_copy", "executor_transfers", "executor_plan_v2"}
IO_COUNTERS = ("io_windows", "io_unique_rows", "io_submitted_rows", "io_completed_rows", "io_peak_workspace_bytes",
               "io_cache_hits", "io_cache_misses", "io_read_bytes", "io_demand_wait_ms")
NATIVE_KINDS = {"native_request", "native_request_phase"}
PREFILL_HOST_TIMES = ("pool_lend_host_ms", "run_host_ms", "pool_return_host_ms")
HOST_TIMES = ("hip_ms", "cpu_branch_host_ms", "join_host_ms")
HOST_COST_TIMES = ("completion_host_ms", "host_budget_ms")
EXECUTOR_TIMES = ("input_ready_ms", "submit_ms", "output_ready_ms", "upload_queued_ms", "observed_join_ms",
                  "staging_backpressure_ms", "predicted_layer_ms", "baseline_layer_ms")
WAITS = ("route_map_wait_host_ms", "async_input_wait_host_ms", "late_input_wait_host_ms")
NOTES = [
    "Diagnostic profiling changes scheduling. This report is not throughput or numerical acceptance.",
    "CUDA phases, Engram spans, HIP events, host waits and worker totals overlap. Never add different metrics as request latency.",
    "Each file is a separate process/cohort; engine-local request IDs are not HTTP request IDs. Warmup exclusion is explicit.",
    "Placement describes planned weight residency. Actual CPU/HIP execution comes from host_lane; planned copy bytes are not measured PCIe/NVMe traffic.",
    "Calibration groups preserve quant pair, RAM residency, total host-route row bucket, actual kernel/timer source and fallback outcome. Expert row histograms are retained.",
    "Residual row-cost samples are descriptive, include the existing timer's overheads and are not fitted routing-policy recommendations.",
    "Engram file reads are foreground logical bytes, excluding concurrent prefetch and physical page-cache/NVMe effects.",
    "native_request IDs occupy a separate namespace from prefill request IDs. Filters and completion accounting never join these domains by integer ID.",
    "Nested CUDA spans are reported separately from their parents. Native host phases can also nest; neither family can be summed into critical-path time.",
    "Executor output readiness is observed on the HIP worker. The later main-thread join and upload enqueue timestamps are not HIP execution time.",
]


def number(value, label, integer=False, minimum=0):
    if type(value) not in ((int,) if integer else (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError("invalid " + label)
    return value


def metric(values):
    return {"count": len(values), "sum": sum(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)} if values else {"count": 0}


def metrics(rows, fields):
    return {field: metric([number(r[field], field) for r in rows if field in r]) for field in fields}


def key(row):
    return tuple(number(row.get(n), n, integer=True, minimum=-1 if n == "layer" else 0)
                 for n in ("request", "device", "layer", "position"))


def bucket(rows):
    return 1 << (rows - 1).bit_length()


def quant(row):
    return tuple(number(row.get(n), n, integer=True) for n in ("gu_type", "down_type"))


def reject_constant(value):
    raise ValueError("nonfinite JSON constant: " + value)


def load(path):
    digest = hashlib.sha256()
    before = path.stat()
    records = []
    with path.open("rb") as stream:
        for line_no, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw, parse_constant=reject_constant)
                if not isinstance(row, dict) or not isinstance(row.get("kind"), str):
                    raise ValueError("expected a record with kind")
                if row["kind"] in NATIVE_KINDS:
                    number(row.get("native_request"), "native_request", integer=True, minimum=1)
                    if "request" in row:
                        raise ValueError("native record must not alias the prefill request namespace")
                else:
                    number(row.get("request"), "request", integer=True)
                    number(row.get("device"), "device", integer=True)
                    if row["kind"] != "prefill":
                        key(row)
                records.append(row)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("profile changed while reading: " + str(path))
    if not records:
        raise ValueError("empty profile: " + str(path))
    return records, digest.hexdigest()


def summarize_native(rows, selected=None):
    available = {r["native_request"] for r in rows}
    if selected is not None and not set(selected) <= available:
        raise ValueError("selected native request absent from profile")
    rows = [r for r in rows if selected is None or r["native_request"] in selected]
    complete, phases = {}, defaultdict(dict)
    for r in rows:
        ident = r["native_request"]
        number(r.get("wall_ms"), "native wall_ms")
        if r["kind"] == "native_request":
            if ident in complete:
                raise ValueError("duplicate native request identity; use one process per file")
            if r.get("outcome") not in ("complete", "cancel", "error") or r.get("finish") not in ("length", "stop", "cancel", "error"):
                raise ValueError("invalid native outcome/finish")
            for field in ("tokens", "capacity", "reused", "generated"):
                number(r.get(field), "native " + field, integer=True)
            number(r.get("max_new"), "native max_new", integer=True, minimum=-(1 << 63))
            # Direct run_request admission errors can report the invalid signed
            # budget that was refused. Preserve those diagnostics as errors.
            if r["outcome"] != "error" and (r["max_new"] <= 0 or r["reused"] > r["tokens"] or r["generated"] > r["max_new"]):
                raise ValueError("invalid native token accounting")
            if "done_ms" not in r:
                raise ValueError("native summary missing done_ms (number or null)")
            if r["done_ms"] is not None:
                if number(r["done_ms"], "native done_ms") > r["wall_ms"] + .000003:
                    raise ValueError("native DONE time exceeds entire request time")
            complete[ident] = r
        else:
            phase = r.get("phase")
            if not isinstance(phase, str) or not phase:
                raise ValueError("invalid native phase")
            number(r.get("calls"), "native phase calls", integer=True, minimum=1)
            if phase in phases[ident]:
                raise ValueError("duplicate native phase identity")
            phases[ident][phase] = r
    good = {ident for ident, r in complete.items() if r["outcome"] == "complete"}
    incomplete = {r["native_request"] for r in rows} - set(complete)
    grouped = defaultdict(list)
    for ident in good:
        for phase, r in phases[ident].items():
            grouped[phase].append(r)
    warnings = ["Native phases with missing completion summaries excluded from aggregates."] if incomplete else []
    return {
        "selected_native_requests": sorted({r["native_request"] for r in rows}),
        "completed_successful_native_requests": sorted(good), "incomplete_native_requests": sorted(incomplete),
        "outcome_counts": dict(Counter(r["outcome"] for r in complete.values())),
        "record_counts": dict(Counter(r["kind"] for r in rows)), "warnings": warnings,
        "requests": [{"native_request": ident, "summary": complete.get(ident),
                      "phases": list(phases.get(ident, {}).values())}
                     for ident in sorted({r["native_request"] for r in rows})],
        "successful_host_metrics": {
            "wall_ms": metric([complete[i]["wall_ms"] for i in sorted(good)]),
            "done_ms": metric([complete[i]["done_ms"] for i in sorted(good) if complete[i]["done_ms"] is not None])},
        "successful_phases": [{"phase": phase, "records": len(rr), "calls": sum(r["calls"] for r in rr),
                               "wall_ms": metrics(rr, ("wall_ms",))["wall_ms"]} for phase, rr in sorted(grouped.items())],
    }


def summarize(path, requests=None, native_requests=None):
    path = Path(path).resolve()
    all_rows, digest = load(path)
    native_rows = [r for r in all_rows if r["kind"] in NATIVE_KINDS]
    setups = [r for r in all_rows if r["kind"] == "executor_setup"]
    for r in setups:
        for field in ("reserved_rows", "host_bytes", "hip_device_bytes", "calibration_pairs"):
            number(r.get(field), field, integer=True)
        number(r.get("setup_ms"), "setup_ms")
    prefill_rows = [r for r in all_rows if r["kind"] not in NATIVE_KINDS and r["kind"] != "executor_setup"]
    native = summarize_native(native_rows, native_requests)
    available = {r["request"] for r in prefill_rows}
    if requests is not None and not set(requests) <= available:
        raise ValueError("selected request absent from " + str(path))
    rows = [r for r in prefill_rows if requests is None or r["request"] in requests]
    by_kind = defaultdict(list)
    completion = {}
    for r in rows:
        by_kind[r["kind"]].append(r)
        if r["kind"] == "prefill":
            ident = (r["request"], r["device"])
            if ident in completion:
                raise ValueError("duplicate prefill identity; use one process per file: " + str(ident))
            if type(r.get("ok")) is not bool:
                raise ValueError("prefill missing boolean ok")
            completion[ident] = r
    good = {r["request"] for r in completion.values() if r["ok"]}
    bad = {r["request"] for r in completion.values() if not r["ok"]}
    good -= bad
    warnings = []
    if requests is not None and native_rows and native_requests is None:
        warnings.append("The prefill --request filter does not filter native IDs; native observations remain unfiltered.")
    if native_requests is not None and prefill_rows and requests is None:
        warnings.append("The --native-request filter does not filter prefill IDs; prefill observations remain unfiltered.")
    if set(by_kind) - KINDS:
        warnings.append("Unknown record kinds were counted but not aggregated: " + ", ".join(sorted(set(by_kind) - KINDS)))
    if {r["request"] for r in rows} - good:
        warnings.append("Failed/incomplete requests excluded from aggregates.")
    accepted = {kind: [r for r in rr if r["request"] in good] for kind, rr in by_kind.items()}
    indexed = {}
    for kind in ("placement", "plan_cost", "host_lane", "executor", "experts", "engram", "split_projection"):
        indexed[kind] = {}
        for r in accepted.get(kind, []):
            ident = key(r)
            if ident in indexed[kind]:
                raise ValueError(f"duplicate {kind} identity: {ident}")
            indexed[kind][ident] = r

    placements = defaultdict(list)
    for ident, r in indexed["placement"].items():
        q = quant(r)
        locs = r.get("locations")
        if (not isinstance(locs, list) or len(locs) != len(LOCATIONS) or
                not all(isinstance(x, dict) for x in locs) or {x.get("location") for x in locs} != set(LOCATIONS)):
            raise ValueError("placement does not contain the six unique locations")
        total = 0
        for loc in locs:
            for field in ("experts", "rows", "planned_weight_copy_bytes"):
                number(loc.get(field), field, integer=True)
            bins = loc.get("row_bins")
            if not isinstance(bins, list) or len(bins) != 12:
                raise ValueError("invalid row histogram")
            for n in bins:
                number(n, "row histogram count", integer=True)
            if sum(bins) != loc["experts"] or (not loc["experts"] and loc["rows"]) or loc["rows"] < loc["experts"]:
                raise ValueError("placement histogram/rows do not match expert count")
            lower = sum(n * bound for n, bound in zip(bins, (1,) + tuple(n + 1 for n in LIMITS)))
            upper = sum(n * bound for n, bound in zip(bins, LIMITS))
            if loc["rows"] < lower or (not bins[-1] and loc["rows"] > upper):
                raise ValueError("placement rows outside histogram bounds")
            total += loc["rows"]
            placements[(r["device"],) + q + (loc["location"],)].append(loc)
        if total != number(r.get("route_rows"), "route_rows", integer=True):
            raise ValueError("placement rows do not partition route_rows")
        expert = indexed["experts"].get(ident)
        if expert is None:
            raise ValueError("completed placement lacks expert dispatch record")
        if expert:
            counts = expert.get("expert_row_counts")
            if not isinstance(counts, list) or sum(number(n, "expert rows", integer=True) for n in counts) != total:
                raise ValueError("expert row counts disagree with placement")
            if quant(expert) != q:
                raise ValueError("expert quant pair disagrees with placement")
        host = next(x for x in locs if x["location"] == "ram_host")
        if host["rows"] and ident not in indexed["host_lane"]:
            raise ValueError("planned host rows lack actual host completion record")

    calibration = defaultdict(list)
    for ident, r in indexed["host_lane"].items():
        q = quant(r)
        route_rows = number(r.get("route_rows"), "host route_rows", integer=True, minimum=1)
        hip_rows = number(r.get("hip_rows"), "hip_rows", integer=True)
        if type(r.get("hip_attempted")) is not bool or hip_rows not in (0, route_rows):
            raise ValueError("invalid host-lane ownership")
        status = number(r.get("hip_status"), "hip_status", integer=True, minimum=-2)
        kernel = number(r.get("hip_kernel"), "hip_kernel", integer=True, minimum=-1)
        if hip_rows and (not r["hip_attempted"] or status != 0):
            raise ValueError("HIP rows claimed without successful HIP completion")
        placement = indexed["placement"].get(ident)
        plan = indexed["plan_cost"].get(ident)
        host = next((x for x in placement["locations"] if x["location"] == "ram_host"), None) if placement else None
        if host and (host["rows"] != route_rows or quant(placement) != q):
            raise ValueError("host lane disagrees with planned RAM-host ownership")
        if plan and quant(plan) != q:
            raise ValueError("host quant pair disagrees with plan")
        if plan and type(plan.get("hip_eligible")) is not bool:
            raise ValueError("plan missing boolean hip_eligible")
        expert = indexed["experts"].get(ident)
        if expert and (expert.get("hip_rows") != hip_rows or expert.get("cpu_rows") != route_rows - hip_rows):
            raise ValueError("host actual ownership disagrees with expert dispatch")
        outcome = "hip" if hip_rows else "cpu_fallback" if r["hip_attempted"] else "cpu_only"
        if kernel not in (-1, 0, 1):
            raise ValueError("unrecognized HIP kernel/timing source")
        timing = ("hip_event" if kernel >= 0 else "synchronous_host") if hip_rows else "cpu_host"
        if hip_rows and number(r.get("hip_ms"), "hip_ms") == 0:
            timing += "_unavailable"
        sample = dict(r)
        if any(n in r for n in HOST_COST_TIMES):
            if not all(n in r for n in HOST_COST_TIMES):
                raise ValueError("partial host completion-cost schema")
            for n in HOST_COST_TIMES:
                number(r[n], n)
        if all(n in r for n in WAITS):
            parts = sum(number(r[n], n) for n in WAITS)
            if not math.isclose(parts, number(r.get("input_wait_host_ms"), "input_wait_host_ms"), abs_tol=0.000003, rel_tol=1e-7):
                raise ValueError("input wait components do not sum to total")
            sample["total_input_wait_host_ms"] = r["input_wait_host_ms"]
        elif any(n in r for n in WAITS):
            raise ValueError("partial input-wait component schema")
        else:
            sample["legacy_late_input_wait_host_ms"] = number(r.get("input_wait_host_ms"), "legacy input wait")
        sample["host_experts"] = host["experts"] if host else None
        sample["row_bins"] = host["row_bins"] if host else None
        comparable = (plan is not None and host is not None and bool(plan.get("hip_eligible")) == bool(hip_rows)
                      and not timing.endswith("_unavailable"))
        if plan and host:
            for n in ("host_expert_ms", "host_row_ms", "balance", "copy_expert_ms"):
                sample[n] = number(plan.get(n), n)
            unbalanced = host["experts"] * sample["host_expert_ms"] + route_rows * sample["host_row_ms"]
            sample["scheduler_estimate_host_ms"] = sample["balance"] * unbalanced
            # The CPU learner uses join wall time; the HIP learner uses event
            # time (or legacy synchronous wall time). Do not substitute one.
            learned_from = number(r["hip_ms"] if hip_rows else r["join_host_ms"], "learner measured time")
            if comparable and learned_from > 0:
                sample["unclamped_row_cost_sample_ms"] = (learned_from - host["experts"] * sample["host_expert_ms"]) / route_rows
                if unbalanced > 0:
                    sample["measured_to_unbalanced_estimate"] = learned_from / unbalanced
        calibration[(r["device"],) + q + ("ram_host", outcome, timing, kernel, status, bucket(route_rows), comparable)].append(sample)

    executors = defaultdict(list)
    for ident, r in indexed["executor"].items():
        q = quant(r)
        mode = r.get("mode")
        if mode not in ("overlap", "balanced", "balanced-v2", "balanced-v3"):
            raise ValueError("invalid executor mode")
        count = number(r.get("rows"), "executor rows", integer=True, minimum=1)
        status = number(r.get("status"), "executor status", integer=True, minimum=-2)
        for field in EXECUTOR_TIMES:
            number(r.get(field), "executor " + field)
        number(r.get("saved_weight_bytes"), "saved_weight_bytes", integer=True)
        host = indexed["host_lane"].get(ident)
        if not host or quant(host) != q or host["route_rows"] != count or host["hip_status"] != status:
            raise ValueError("executor disagrees with host completion")
        if r["output_ready_ms"] + .000003 < r["input_ready_ms"]:
            raise ValueError("executor output precedes input")
        if status == 0 and r["upload_queued_ms"] + .000003 < r["output_ready_ms"]:
            raise ValueError("executor upload precedes output")
        executors[(r["device"],) + q + (mode, status, bucket(count))].append(r)

    chunks = accepted.get("chunk", [])
    for r in chunks:
        for field in ("rows", "chunk_index", "chunk_count", "request_position", "request_rows", "skip_cut",
                      "skip_cut_position", "mixer_sub", "shared_sub", "borrow_bytes"):
            number(r.get(field), "chunk " + field, integer=True)
        number(r.get("skip_layer"), "chunk skip_layer", integer=True, minimum=-1)
        if r.get("planned") is not True or type(r.get("kv_only")) is not bool:
            raise ValueError("chunk missing planned/kv_only flags")
        if r["chunk_count"] < 1 or r["chunk_index"] >= r["chunk_count"]:
            raise ValueError("invalid planned chunk index/count")

    prefill_host = defaultdict(list)
    for r in accepted.get("prefill", []):
        if any(n in r for n in PREFILL_HOST_TIMES):
            if not all(n in r for n in PREFILL_HOST_TIMES):
                raise ValueError("partial prefill host-timing schema")
            elapsed = sum(number(r[n], n) for n in PREFILL_HOST_TIMES)
            if elapsed > number(r.get("wall_ms"), "prefill wall_ms") + .000004:
                raise ValueError("sequential prefill host scopes exceed total wall time")
        prefill_host[r["device"]].append(r)
    disk_wait = defaultdict(list)
    for r in accepted.get("experts", []):
        if "disk_wait_host_ms" in r:
            number(r["disk_wait_host_ms"], "disk_wait_host_ms")
            disk_wait[(r["device"], r["layer"]) + quant(r)].append(r)

    phase_groups, nested_groups = defaultdict(list), defaultdict(list)
    invalid_phases = 0
    for r in accepted.get("phase", []):
        if not isinstance(r.get("phase"), str):
            raise ValueError("missing phase name")
        nested = r.get("nested", False)
        if type(nested) is not bool:
            raise ValueError("phase nested flag is not boolean")
        if (nested or "timing_valid" in r) and type(r.get("timing_valid")) is not bool:
            raise ValueError("phase missing boolean timing_valid")
        if nested and (not isinstance(r.get("parent_phase"), str) or not r["parent_phase"]):
            raise ValueError("nested phase missing parent_phase")
        if r.get("timing_valid", True) is False:
            invalid_phases += 1
            continue
        if nested:
            nested_groups[(r["device"], r["layer"], r["parent_phase"], r["phase"])].append(r)
        else:
            phase_groups[(r["device"], r["layer"], r["phase"])].append(r)
    engram_groups = defaultdict(list)
    invalid_engram = 0
    for r in accepted.get("engram", []):
        if r.get("completed") is not True or r.get("timing_valid") is not True:
            invalid_engram += 1
            continue
        engram_groups[(r["device"], r["layer"], r.get("table"))].append(r)
    if invalid_engram:
        warnings.append(f"Excluded {invalid_engram} incomplete/invalid Engram measurements.")
    if invalid_phases:
        warnings.append(f"Excluded {invalid_phases} invalid CUDA phase measurements.")
    if any("legacy_late_input_wait_host_ms" in r for rr in calibration.values() for r in rr):
        warnings.append("Legacy input wait records measure only the late wait; they are not total input-wait observations.")
    if any(r["host_experts"] is None for rr in calibration.values() for r in rr):
        warnings.append("Some host records lack placement; no per-expert calibration is inferred for those samples.")
    if any(k[5].endswith("_unavailable") for k in calibration):
        warnings.append("Some successful HIP calls report zero elapsed time; excluded from cost calibration as unavailable timing.")

    observations = accepted.get("executor_observation", [])
    observed_keys = set()
    for r in observations:
        ident = key(r)
        if ident in observed_keys:
            raise ValueError("duplicate executor observation")
        observed_keys.add(ident)
        quant(r)
        for field in ("rows", "input_bytes", "output_bytes"):
            number(r.get(field), field, integer=True)
        for field in ("ready_ms", "job_ms", "device_ms", "budget_ms", "output_dma_ms"):
            number(r.get(field), field)
        number(r.get("input_dma_ms"), "input_dma_ms", minimum=-1)
        for field in ("success", "budget_miss", "severe_stall"):
            if type(r.get(field)) is not bool:
                raise ValueError("executor observation missing boolean " + field)
    copies = defaultdict(list)
    cuda_costs = defaultdict(list)
    for r in accepted.get("executor_cuda_observation", []):
        pair = quant(r)
        kernel = number(r.get("kernel"), "CUDA kernel", integer=True)
        location = number(r.get("location"), "CUDA location", integer=True)
        if kernel not in (1, 2, 3, 8, 16, 32) or location not in (0, 1, 2):
            raise ValueError("unknown CUDA kernel/location")
        count = number(r.get("rows"), "CUDA rows", integer=True, minimum=1)
        experts = number(r.get("experts"), "CUDA experts", integer=True, minimum=1)
        shape = r.get("shape")
        if not isinstance(shape, list) or len(shape) != 7:
            raise ValueError("invalid CUDA shape")
        shape = tuple(number(n, "CUDA shape count", integer=True) for n in shape)
        lower = sum(n * bound for n, bound in zip(shape, (1, 5, 17, 33, 65, 129, 257)))
        upper = sum(n * bound for n, bound in zip(shape, (4, 16, 32, 64, 128, 256)))
        if sum(shape) != experts or count < lower or (not shape[-1] and count > upper):
            raise ValueError("CUDA shape/rows do not match expert count")
        number(r.get("stream_ms"), "CUDA stream_ms")
        cuda_costs[(r["device"],) + pair + (kernel, location, count, shape)].append(r)
    for r in accepted.get("executor_copy", []):
        if not isinstance(r.get("source"), str) or type(r.get("bandwidth_sample")) is not bool:
            raise ValueError("invalid executor copy source/sample")
        number(r.get("enqueued_bytes"), "enqueued_bytes", integer=True)
        number(r.get("copy_span_ms"), "copy_span_ms")
        copies[r["source"]].append(r)
    transfers = accepted.get("executor_transfers", [])
    for r in transfers:
        for field in ("enqueued_h2d_weight_bytes", "enqueued_d2d_weight_bytes"):
            number(r.get(field), field, integer=True)
        number(r.get("copy_bytes_per_ms"), "copy_bytes_per_ms")
        if r.get("ok") is not True:
            raise ValueError("completed transfer summary is not successful")
    coordinated = {}
    for r in accepted.get("engram", []):
        if not r.get("coordinated_io", False):
            continue
        if r.get("coordinated_io") is not True or r.get("io_counter_scope") != "chunk_cumulative":
            raise ValueError("invalid coordinated Engram counter scope")
        ident = (r["request"], r["device"], r["position"])
        current = {field: number(r.get(field), field, integer=field != "io_demand_wait_ms") for field in IO_COUNTERS}
        if current["io_completed_rows"] > current["io_submitted_rows"]:
            raise ValueError("coordinated completions exceed submissions")
        previous = coordinated.get(ident)
        if previous and any(current[f] < previous[f] for f in IO_COUNTERS):
            raise ValueError("coordinated chunk counters decreased")
        coordinated[ident] = current

    result = {"path": str(path), "sha256": digest, "selected_requests": sorted({r["request"] for r in rows}),
              "completed_successful_requests": sorted(good), "excluded_requests": sorted({r["request"] for r in rows} - good),
              "record_counts": dict(Counter(r["kind"] for r in rows)), "warnings": warnings,
              "coverage": {kind: len(accepted.get(kind, [])) for kind in sorted(KINDS)},
              "prefill_calls": [r for r in accepted.get("prefill", [])], "placement": [], "calibration": [],
              "phases": [], "nested_phases": [], "engram": [], "planned_chunks": chunks,
              "split_projection": accepted.get("split_projection", []), "native": native,
              "executor_setup": setups, "executor_observations": observations,
              "executor_cuda_costs": [{"device": device, "gu_type": gu, "down_type": down,
                  "kernel": kernel, "location": location, "rows": count, "shape": list(shape),
                  "stream_ms": metric([r["stream_ms"] for r in rr])}
                  for (device, gu, down, kernel, location, count, shape), rr in sorted(cuda_costs.items())],
              "executor_transfer_totals": transfers, "executor_plans_v2": accepted.get("executor_plan_v2", []),
              "executor_copy_samples": [{"source": source, "records": len(rr),
                   "sampled_enqueued_bytes": sum(r["enqueued_bytes"] for r in rr),
                   "copy_span_ms": metric([r["copy_span_ms"] for r in rr])} for source, rr in sorted(copies.items())],
              "coordinated_engram_io": [{"request": k[0], "device": k[1], "position": k[2],
                   "counter_scope": "final_chunk_snapshot", **v} for k, v in sorted(coordinated.items())],
              "executor": [{"device": device, "gu_type": gu, "down_type": down, "mode": mode,
                  "status": status, "row_bucket": row_bucket, "records": len(rr),
                  "metrics": metrics(rr, EXECUTOR_TIMES), "rows": sum(r["rows"] for r in rr),
                  "saved_weight_bytes": sum(r["saved_weight_bytes"] for r in rr)}
                  for (device, gu, down, mode, status, row_bucket), rr in sorted(executors.items())],
              "prefill_host_metrics": [{"device": device, "records": len(rr),
                  "metrics": metrics(rr, ("wall_ms",) + PREFILL_HOST_TIMES)} for device, rr in sorted(prefill_host.items())],
              "expert_disk_wait": [{"device": device, "layer": layer, "gu_type": gu, "down_type": down,
                  "disk_wait_host_ms": metrics(rr, ("disk_wait_host_ms",))["disk_wait_host_ms"]}
                  for (device, layer, gu, down), rr in sorted(disk_wait.items())]}
    for (device, gu, down, loc), rr in sorted(placements.items()):
        result["placement"].append({"device": device, "gu_type": gu, "down_type": down, "location": loc, "records": len(rr),
            "experts": sum(x["experts"] for x in rr), "rows": sum(x["rows"] for x in rr),
            "planned_weight_copy_bytes": sum(x["planned_weight_copy_bytes"] for x in rr),
            "row_bins": [sum(x["row_bins"][i] for x in rr) for i in range(12)]})
    for (device, gu, down, loc, outcome, timing, kernel, status, bin_, comparable), rr in sorted(calibration.items()):
        fields = HOST_TIMES + HOST_COST_TIMES + WAITS + ("total_input_wait_host_ms", "legacy_late_input_wait_host_ms", "route_rows", "input_rows",
            "input_bytes", "output_bytes", "host_row_ms", "host_expert_ms", "balance", "copy_expert_ms",
            "scheduler_estimate_host_ms", "measured_to_unbalanced_estimate")
        row = {"device": device, "gu_type": gu, "down_type": down, "location": loc, "outcome": outcome, "timing_source": timing,
            "hip_kernel": kernel, "hip_status": status, "host_route_rows_upper_bound": bin_, "cost_sample_eligible": comparable,
            "records": len(rr), "metrics": metrics(rr, fields),
            "expert_row_bins": [sum(x["row_bins"][i] for x in rr if x["row_bins"] is not None) for i in range(12)]}
        row["unclamped_row_cost_sample_ms"] = metric([r["unclamped_row_cost_sample_ms"] for r in rr if "unclamped_row_cost_sample_ms" in r])
        result["calibration"].append(row)
    for (device, layer, phase), rr in sorted(phase_groups.items()):
        result["phases"].append({"device": device, "layer": layer, "phase": phase, "stream_ms": metrics(rr, ("stream_ms",))["stream_ms"]})
    for (device, layer, parent, phase), rr in sorted(nested_groups.items()):
        result["nested_phases"].append({"device": device, "layer": layer, "parent_phase": parent, "phase": phase,
                                       "stream_ms": metrics(rr, ("stream_ms",))["stream_ms"]})
    for (device, layer, table), rr in sorted(engram_groups.items()):
        fields = sorted({n for r in rr for n in r if n.endswith("_ms") and not n.startswith("io_")})
        counters = sorted({n for r in rr for n in r if n not in {"request", "device", "layer", "table", "position", "rows"}
                           and type(r[n]) is int and not n.startswith("io_")})
        result["engram"].append({"device": device, "layer": layer, "table": table, "records": len(rr),
            "metrics": metrics(rr, fields),
            "counters": {n: sum(number(r.get(n, 0), n, integer=True) for r in rr) for n in counters if n != "projection_cache_bytes"},
            "projection_cache_bytes_max": max(number(r.get("projection_cache_bytes", 0), "projection_cache_bytes", integer=True) for r in rr)})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", type=Path)
    parser.add_argument("--request", type=int, action="append", help="Prefill-call request ID to include; independent of --native-request.")
    parser.add_argument("--native-request", type=int, action="append", help="Native run_request ID to include; independent of --request.")
    parser.add_argument("--output", type=Path, help="Write JSON here instead of stdout.")
    args = parser.parse_args(argv)
    try:
        paths = [p.resolve() for p in args.profiles]
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate profile path")
        report = {"schema": 2, "purpose": "attribution_only", "row_bin_upper_bounds": list(LIMITS) + [">1024"],
                  "notes": NOTES, "sources": [summarize(p, args.request, args.native_request) for p in paths]}
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            if args.output.resolve() in paths:
                raise ValueError("output must not overwrite an input profile")
            args.output.write_text(text)
        else:
            sys.stdout.write(text)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print("profile summary failed: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
