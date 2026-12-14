#!/usr/bin/env python3
"""Validate saved diagnostic traces without running inference or changing artifacts.

Mapped-host HIP work need not issue memory-copy commands. Accept that narrow case
only with enabled tracing, matching engine metadata and correlated kernel/API
records; never manufacture copy events from registrations or kernel accesses.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3


def csv_rows(path, required):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(required) <= set(reader.fieldnames or ()):
            raise ValueError("missing trace columns: " + str(path))
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("incomplete trace record: " + str(path))
            if "Start_Timestamp" in required:
                start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
                if start < 0 or end < start:
                    raise ValueError("invalid trace timestamps: " + str(path))
            yield row


def validate_hip(directory, benchmark, report):
    expected = [benchmark["config"]["exe"], *benchmark["config"]["args"], "--serve"]
    matches = []
    for path in sorted((directory / "hip").glob("*_config.json")):
        for item in json.loads(path.read_text()).get("rocprofiler-sdk-tool", []):
            metadata = item.get("metadata", {})
            if metadata.get("command") == expected:
                matches.append((path, metadata))
    if len(matches) != 1:
        raise ValueError("expected one ROCProfiler config for the benchmark engine")
    path, metadata = matches[0]
    config = metadata["config"]
    for flag in ("kernel_trace", "hip_runtime_api_trace", "memory_copy_trace"):
        if config.get(flag) is not True:
            raise ValueError("engine tracing disabled: " + flag)
    if (config.get("kernel_filter_include", ".*") != ".*" or
            config.get("kernel_filter_exclude", "") or config.get("kernel_filter_range", [])):
        raise ValueError("filtered kernel capture is not a complete timeline")
    if (config.get("selected_regions", False) or
            config.get("collection_periods", {}).get("container", []) or
            config.get("minimum_output_bytes", 0)):
        raise ValueError("partial collection cannot establish absent copy activity")
    pid = int(metadata["pid"])
    prefix = path.name.removesuffix("_config.json")
    api_path = path.with_name(prefix + "_hip_api_trace.csv")
    kernel_path = path.with_name(prefix + "_kernel_trace.csv")
    copy_path = path.with_name(prefix + "_memory_copy_trace.csv")
    functions, launches, api_count = Counter(), {}, 0
    required = ("Function", "Process_Id", "Correlation_Id", "Start_Timestamp", "End_Timestamp")
    for row in csv_rows(api_path, required):
        if int(row["Process_Id"]) != pid:
            raise ValueError("HIP API process does not match engine config")
        function = row["Function"]
        functions[function] += 1
        api_count += 1
        if "Launch" in function and "Kernel" in function:
            correlation = int(row["Correlation_Id"])
            if correlation in launches:
                raise ValueError("duplicate kernel launch correlation")
            launches[correlation] = function
    if not api_count:
        raise ValueError("empty HIP runtime trace")
    kernels = list(csv_rows(kernel_path, ("Kernel_Name", "Correlation_Id", "Start_Timestamp", "End_Timestamp")))
    if not kernels:
        raise ValueError("empty HIP kernel trace")
    kernel_ids = [int(row["Correlation_Id"]) for row in kernels]
    if len(set(kernel_ids)) != len(kernel_ids) or set(kernel_ids) != set(launches):
        raise ValueError("HIP kernel/launch correlation coverage differs")
    copy_count = sum(1 for _ in csv_rows(copy_path, ("Kind", "Start_Timestamp", "End_Timestamp"))) if copy_path.exists() else 0
    report.update(kernel_events=len(kernels), copy_events=copy_count,
                  engine_pid=pid, hip_api_events=api_count,
                  hip_api_functions=dict(functions), kernel_launch_correlations_matched=len(kernels))
    report["sources"].update({str(kernel_path.relative_to(directory)): len(kernels),
                              str(api_path.relative_to(directory)): api_count})
    if copy_path.exists():
        report["sources"][str(copy_path.relative_to(directory))] = copy_count
    if copy_count:
        report["copy_coverage"] = "memory_copy_events_observed"
        return
    # A HIP copy API without activity records is still unresolved, including
    # synchronous or host-only copy implementations. Do not silently exempt it.
    copy_apis = {name: count for name, count in functions.items()
                 if "memcpy" in name.lower() or "memset" in name.lower()}
    if copy_apis:
        raise ValueError("HIP copy/memset APIs exist but memory-copy activity is absent")
    if not functions["hipHostRegister"] or not functions["hipHostGetDevicePointer"]:
        raise ValueError("no HIP copy events and no registered-host mapping evidence")
    report["copy_coverage"] = "no_copy_api_calls_observed_with_registered_host_mapping"
    report["limitations"].append(
        "Zero HIP copy events are retained. Registered-host kernel reads/writes and CPU memcpy "
        "are not transfer events; inspect the separate CUDA capture for CUDA-owned transfers. "
        "This does not measure physical migration or memory traffic.")


def validate(backend, directory, report):
    benchmark = json.loads((directory / "benchmark/result.json").read_text())
    if (benchmark.get("passed") is not True or benchmark.get("engine_exit_code") != 0 or
            not benchmark.get("finished_at")):
        raise ValueError("profiled benchmark did not complete cleanly")
    if (directory / "profiler-exit-code.txt").read_text().strip() != "0":
        raise ValueError("profiler did not exit cleanly")
    report["binary_sha256"] = benchmark.get("binary_sha256", {})
    if backend == "hip":
        validate_hip(directory, benchmark, report)
    else:
        path = directory / "cuda.sqlite"
        if not path.is_file():
            raise ValueError("Nsight SQLite export missing")
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as conn:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for name in sorted(tables & {"CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL",
                                         "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMCPY2"}):
                count = conn.execute('SELECT COUNT(*) FROM "' + name + '"').fetchone()[0]
                report["sources"][name] = count
                report["copy_events" if "MEMCPY" in name else "kernel_events"] += count
        if not report["kernel_events"] or not report["copy_events"]:
            raise ValueError("CUDA trace lacks kernel or copy events")
        report["copy_coverage"] = "memory_copy_events_observed"
    report.update(passed=True, status="validated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "hip"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists; preserve original validation artifacts")
    report = {"schema_version": 2, "backend": args.backend, "passed": False, "status": "invalid",
              "scope": "Diagnostic full process, includes loading and warmup; not acceptance timing",
              "kernel_events": 0, "copy_events": 0, "sources": {},
              "limitations": ["Inspect profiler logs and buffer-loss statistics separately; record counts "
                              "and correlations alone do not prove absence of upstream collector loss."]}
    try:
        validate(args.backend, args.directory.resolve(), report)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        report["error"] = str(error)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: report.get(key) for key in ("passed", "status", "kernel_events", "copy_events", "copy_coverage", "error")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
