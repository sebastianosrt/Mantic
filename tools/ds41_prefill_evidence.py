"""Native application evidence shared by diagnostic quality runners."""
try:
    from .check_ds41_lifecycle import require
except ImportError:
    from check_ds41_lifecycle import require


def optimization_evidence(events, prefill, prompt_tokens, cached_tokens, environment):
    active = [r for r in events if r.get("request") == prefill.get("request") and
              r.get("device") == prefill.get("device")]
    trims = [r for r in active if r.get("kind") == "tail_trim_applied"]
    joins = [r for r in active if r.get("kind") == "join_cut_applied"]
    chunks = [r for r in active if r.get("kind") == "chunk"]
    trim_on = environment.get("MANTIC_DS41_PREFILL_TRIM_TAIL") == "1"
    join_on = environment.get("MANTIC_DS41_PREFILL_JOIN_CUT") == "1"
    if trim_on or join_on:
        require(type(prefill.get("request")) is int and type(prefill.get("device")) is int,
                "missing native request/device identity")
    rows, capacity = prefill["tokens"], prefill.get("chunk")
    eligible = False
    has_cut = False
    cut = rows - 2668
    if join_on:
        require(type(capacity) is int and capacity > 0, "missing native chunk capacity for JOIN_CUT")
        skip = int(environment.get("MANTIC_PROMPT_SKIP", "1")) != 0
        skip_min = max(0, int(environment.get("MANTIC_PROMPT_SKIP_MIN", "0")))
        has_cut = skip and rows >= skip_min and cut >= 1024
        eligible = has_cut and cut % capacity != 0 and rows - cut // capacity * capacity <= capacity
    fallback = trim_on and join_on and has_cut and not eligible
    fallbacks = [r for r in active if r.get("kind") == "tail_trim_fallback"]
    if fallback:
        require(len(fallbacks) == 1 and not trims and not joins,
                "unjoined prefix must retain the original tail geometry")
        record = fallbacks[0]
        require(record.get("reason") == "unjoined_prefix" and
                all(type(record.get(k)) is int for k in ("position", "rows", "cut", "capacity")) and
                (record["position"], record["rows"], record["cut"], record["capacity"]) ==
                (cached_tokens, rows, cut, capacity), "invalid native trim fallback interval")
        require(chunks and any(r.get("kv_only") is True for r in chunks) and
                any(r.get("kv_only") is False for r in chunks) and
                all(r.get("trim_tail") is False and r.get("join_cut") is False for r in chunks),
                "fallback lacks the separate prefix/tail chunk plan")
        position = cached_tokens
        for index, chunk in enumerate(chunks):
            require(chunk.get("position") == position and type(chunk.get("rows")) is int and chunk["rows"] > 0 and
                    chunk.get("chunk_index") == index and chunk.get("chunk_count") == len(chunks) and
                    chunk.get("skip_cut") == cut and chunk.get("skip_cut_position") == cached_tokens + cut and
                    chunk.get("kv_only") == (position + chunk["rows"] <= cached_tokens + cut),
                    "fallback prefix/tail chunks overlap or skip rows")
            position += chunk["rows"]
        require(position == prompt_tokens - 1, "incomplete fallback chunk coverage")
    else:
        require(not fallbacks, "unexpected trim fallback for eligible geometry")
    if trim_on and prefill["tokens"] > 128 and not fallback:
        require(trims, "TRIM_TAIL requested but no actual native trim evidence")
        require(chunks and any(r.get("trim_tail") is True and r.get("kv_only") is False for r in chunks),
                "missing eligible native trim chunk")
        previous = {}
        for row in trims:
            require(all(type(row.get(k)) is int for k in ("layer", "position", "rows", "discarded_rows", "physical_end")),
                    "invalid native trim fields")
            end = row["physical_end"]
            require(cached_tokens <= row["position"] < end <= prompt_tokens - 1 and
                    row["position"] + row["rows"] == end and row["rows"] >= 128 and row["discarded_rows"] > 0 and
                    20 <= row["layer"] <= 39 and row["layer"] > previous.get(end, 19),
                    "invalid native trim interval/order")
            previous[end] = row["layer"]
        require(any(r["physical_end"] == prompt_tokens - 1 and r["layer"] == 39 and r["rows"] == 128 for r in trims),
                "native trim did not retain final128 at the original physical end")
    elif trims and not trim_on:
        raise RuntimeError("native trim active despite configuration")
    if join_on:
        # The original model's keep=2668 and the source's1024-row crossover.
        # Canonical full prefix chunks are excluded; only the finalpartial+tail
        # need actual application, including the130560-token fresh fixture.
        if eligible:
            require(joins and any(r.get("join_cut") is True for r in chunks),
                    "JOIN_CUT requested but no actual eligible native join evidence")
    if joins:
        require(join_on and eligible, "native join active despite configuration or ineligible geometry")
        for row in joins:
            require(all(type(row.get(k)) is int for k in ("layer", "position", "rows", "discarded_prefix_rows")) and
                    row["layer"] == 20 and row["rows"] == 2668 and row["discarded_prefix_rows"] == cut % capacity and
                    cached_tokens <= row["position"] < row["position"] + row["rows"] == prompt_tokens - 1,
                    "invalid native join interval")
    return {"chunks": chunks, "tail_trim_applied": trims, "join_cut_applied": joins}
