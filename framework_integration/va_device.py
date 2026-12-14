"""Assigned-card preflight from the GLM Graph runner, before torch imports."""
import os
import re


class GateError(RuntimeError):
    pass


def idle_device(info, physical_id):
    """Check the allocated physical card before importing the NPU runtime."""
    if type(physical_id) is not int or physical_id < 0:
        raise GateError("Nonnegative physical ID required")
    # Some allocated A5 hosts reserve >2 GiB before any user process.
    # A higher declared system baseline also requires explicit proof of
    # an empty process table. Never infer that from missing rows.
    limit = os.environ.get("GLM_IDLE_HBM_MB", "2048")
    if not re.fullmatch(r"[0-9]{1,4}", limit) or int(limit) > 8192:
        raise GateError("GLM_IDLE_HBM_MB must be an integer in [0,8192]")
    limit = int(limit)
    lines = info.splitlines()
    for i, line in enumerate(lines[:-1]):
        fields = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(fields) > 2 and fields[0] == str(physical_id):
            fields = [" ".join(fields[:2]), *fields[2:]]
        if not fields or not re.fullmatch(rf"{physical_id}\s+Ascend\s*950DT(?:_[0-9]+)?", fields[0], re.I):
            continue
        usage = [x.strip() for x in lines[i+1].strip().strip("|").split("|")]
        if len(fields) < 2 or fields[1] != "OK" or len(usage) < 4:
            break
        memory = re.fullmatch(r"(\d+)\s*/\s*(\d+)", usage[-1])
        if not memory or not usage[-3].rstrip("%").isdigit():
            break
        used, capacity = map(int, memory.groups())
        occupied = any(re.match(rf"^\s*\|\s*{physical_id}(?:\s+\d+)?\s*\|\s*\d+\s*\|", row)
                       for row in lines)
        empty = any(re.fullmatch(
            rf"no running processes(?: found)?(?: (?:in|on) (?:NPU|device)\s*{physical_id})?\.?",
            row.strip(" |\t"), re.I) for row in lines)
        if (occupied or int(usage[-3].rstrip("%")) or used > limit or capacity - used < 8192
                or (used > 2048 and not empty)):
            raise GateError(f"Physical NPU {physical_id} is busy or lacks headroom, no work launched")
        return dict(physical_id=physical_id, hbm_used_mb=used, hbm_capacity_mb=capacity,
                    idle_limit_mb=limit, empty_process_notice=empty)
    raise GateError("Cannot confirm an idle 950DT from npu-smi info. Check physical ID and table format.")
