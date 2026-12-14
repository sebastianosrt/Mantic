"""Native executor startup evidence for qualification, separate from launch fallback."""
import re


_SETUP = re.compile(
    r"^glm executor setup: balanced-v[23] rows=(-?\d+) .* calibration=(\S+) pairs=(-?\d+)$")


def native_calibration_evidence(calibration, *, events=None, stderr=None):
    """Require every startup executor to consume all validated calibration pairs."""
    if calibration.get("accepted") is not True:
        raise RuntimeError("requested calibration was not accepted for qualification")
    expected = calibration.get("pairs")
    if type(expected) is not int or not 1 <= expected <= 64:
        raise RuntimeError("accepted calibration has invalid expected pair count")
    if (events is None) == (stderr is None):
        raise ValueError("exactly one native calibration evidence source is required")
    setups = []
    if events is not None:
        for event in events:
            if event.get("kind") != "executor_setup":
                continue
            row = {key: event.get(key) for key in
                   ("kind", "reserved_rows", "calibration_status", "calibration_pairs")}
            # Instrumented native records have request/device identities. The
            # normalized stderr form has neither, because the native log does not.
            for key in ("request", "device"):
                if key in event:
                    value = event[key]
                    if type(value) is not int or value < 0 or (key == "request" and value != 0):
                        raise RuntimeError("invalid native calibration startup identity")
                    row[key] = value
            setups.append(row)
    else:
        for line in stderr.splitlines():
            if not line.startswith("glm executor setup:"):
                continue
            match = _SETUP.fullmatch(line)
            if not match:
                raise RuntimeError("malformed native executor calibration startup line")
            rows, status, pairs = match.groups()
            setups.append({"kind": "executor_setup", "reserved_rows": int(rows),
                           "calibration_status": status, "calibration_pairs": int(pairs)})
    if not setups:
        raise RuntimeError("requested calibration lacks native executor startup evidence")
    for row in setups:
        if (row["calibration_status"] != "accepted" or
                type(row["calibration_pairs"]) is not int or row["calibration_pairs"] != expected or
                type(row["reserved_rows"]) is not int or row["reserved_rows"] <= 0):
            raise RuntimeError("native executor did not accept every calibration pair with positive capacity")
    return {"accepted": True, "source": "stats" if events is not None else "stderr",
            "expected_pairs": expected, "setups": setups}


def require_native_calibration(calibration, native):
    """Revalidate persisted proof rather than trusting an accepted boolean."""
    if not isinstance(native, dict) or native.get("accepted") is not True or native.get("source") not in ("stats", "stderr"):
        raise RuntimeError("requested calibration lacks accepted native executor evidence")
    proof = native_calibration_evidence(calibration, events=native.get("setups", []))
    if (type(native.get("expected_pairs")) is not int or native["expected_pairs"] != proof["expected_pairs"] or
            native.get("setups") != proof["setups"]):
        raise RuntimeError("native calibration evidence is inconsistent")
