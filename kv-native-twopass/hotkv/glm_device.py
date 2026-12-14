"""Device preflight shared by the standalone GLM Graph runners."""
import re


class GateError(RuntimeError):
    pass


def idle_device(info, physical_id):
    """Check the allocated physical card before importing the NPU runtime."""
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
        occupied = any(re.match(rf"^\s*\|\s*{physical_id}\s*\|\s*\d+\s*\|", row)
                       for row in lines)
        if occupied or int(usage[-3].rstrip("%")) or used > 2048 or capacity - used < 8192:
            raise GateError(f"Physical NPU {physical_id} is busy or lacks headroom, no work launched")
        return dict(physical_id=physical_id, hbm_used_mb=used, hbm_capacity_mb=capacity)
    raise GateError("Cannot confirm an idle 950DT from npu-smi info. Check physical ID and table format.")
