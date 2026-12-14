"""Reduce one EP8 init probe to allowlisted diagnostics. Never copy source log lines."""
import argparse
import json
from pathlib import Path
import re

STAGES = ('check_ep8 import_torch bind_device init_hccl all_reduce all_reduce_ok import_deep_gemm '
          'comm_name acquire_bare channels_ok register_tiny mapped_tiny layout create_buffer buffer_ok '
          'release_buffers destroy_group complete').split()
APIS = ('HcclCommGetHandleWithName HcclGetRankId HcclGetRankSize HcclCommMemReg HcclRankGraphGetLayers HcclRankGraphGetRanksByLayer '
        'HcclRankGraphGetLinks HcclChannelDescInit HcclChannelAcquire HcclChannelGetRemoteMems '
        'aclrtMalloc aclrtMemset aclrtIpcMemGetHandle aclrtIpcMemOpenHandle aclrtIpcMemImportByKey '
        'aclrtIpcMemSetImportPid aclrtIpcMemClose aclrtIpcMemGetExportKey aclrtDeviceGetBareTgid aclsysGetVersionStr').split()
KEYS = APIS + ['DEV_NET', 'BatchServerInitForChannels', 'BatchCreateSockets', 'ServerInit', 'listen the port',
               'CheckHcommVersion', 'GetHcommVersion', 'CheckChannelDesc', 'RegisterToClusterMonitor',
               'ProcessHcclResPackReq', 'CreateChannels', 'PrepareV2ChannelAcquire', 'RaInit', 'StartListen',
               'RecordCannVersionV2', 'HCCL_E_NOT_SUPPORT', 'HCCL_E_PARA', 'HCCL_E_INTERNAL',
               'out of memory', 'not support', 'unsupported', 'version', 'timeout', 'invalid', 'UBMEM',
               'COMM_PROTOCOL_UB_MEM', 'COMM_ENGINE_AIV', 'one-hot sum mismatch', 'undefined symbol']
TRACE = re.compile(r'\bDG_HCCL rank=([0-7]) stage=(register|link|acquire|acquire_done|mapped)\b')
CODE = re.compile(r'\b(?:rc|ret(?:urn)?|result|err(?:or)?[ _]?code|failed)\s*'
                  r'(?:[:=]\s*\[?|\[)(-?\d{1,8})\b(?!\.\d)', re.I)


def number(value):
    return int(value) if re.fullmatch(r'-?\d{1,8}', str(value)) else None


def rank_result(path, rank):
    row = dict(rank=rank, status='invalid')
    try:
        data = json.loads(path.read_text())
        if type(data['rank']) is not int or data['rank'] != rank or data['status'] not in ('ok', 'failed', 'running'):
            return row
        last = data['stages'][-1]
        stage = last.get('during', last['stage'])
        if data['status'] == 'ok' and last['stage'] != 'complete':
            return row
        if stage in STAGES:
            row['stage'] = stage
        if stage == 'create_buffer':
            for step in reversed(data['stages']):
                if step.get('stage') == stage and step.get('name') in ('w8', 'w2'):
                    row['buffer'] = step['name']
                    break
        for field, allowed in [('transport', ('hccl', 'ipc')), ('buffers', ('bare', 'tiny', 'w2', 'w8', 'reuse', 'both'))]:
            if data.get(field) in allowed:
                row[field] = data[field]
        versions = data.get('versions', {})
        hcomm = versions.get('hcomm', {})
        if type(versions.get('has_wait_3_4_30')) is bool:
            row['has_wait_3_4_30'] = versions['has_wait_3_4_30']
        for field, allowed in [('npu_ports', ('unset', 'auto', 'explicit')),
                               ('DG_HCCL_DESC', ('legacy', 'full', 'minimal'))]:
            value = data.get('flags', {}).get(field)
            if value in allowed:
                row[field] = value
        if type(data.get('warmup')) is bool:
            row['warmup'] = data['warmup']
        if number(data.get('capacity')) is not None:
            row['capacity'] = number(data['capacity'])
        version = str(hcomm.get('version'))
        # Accept release numbers and common CANN suffixes. Exclude dotted IPv4 addresses.
        if re.fullmatch(r'\d{1,3}(?:\.\d{1,3}){1,2}(?:[.-]?(?:alpha|beta|RC|SPC|B)\d{1,5})?', version, re.I):
            row['hcomm'] = version
        if 'rc' in hcomm:
            row['hcomm_rc'] = number(hcomm['rc'])
        err = last.get('error', {})
        if err:
            row['error'] = dict(api=err.get('api') if err.get('api') in APIS else None,
                                code=number(err.get('code')), tags=[t for t in err.get('tags', []) if t in KEYS])
        row['status'] = data['status']
    except FileNotFoundError:
        row['status'] = 'missing'
    except (OSError, ValueError, AttributeError, IndexError, KeyError, TypeError):
        pass  # Preserve an invalid rank as a failed probe, never include exception text.
    return row


def scan_console(path, ranks):
    first = None
    findings = {}
    with path.open(errors='replace') as stream:
        for line_no, line in enumerate(stream, 1):
            if 'libcust_opmaster_rt2.0.so' in line and 'condition_variable' in line:
                findings.setdefault('ge_wait_symbol_error', line_no)
            if 'DEV_NET' in line or 'ServerInitAll' in line:
                match = re.search(r'(?:listen the (?:preempt )?port|use the old device port) (\d{1,5})\b', line)
                if match:
                    event = 'listen_failed' if 'failed' in line else 'listen_observed'
                    port = '16666' if match[1] == '16666' else 'other'
                    findings.setdefault(event, dict(line=line_no, port=port))
            trace = TRACE.search(line)
            if trace:
                row = ranks[int(trace[1])]
                event = dict(line=line_no, stage=trace[2])
                if tag := re.search(r'\btag=deep_gemm_mega_moe_([01])\b', line):
                    event['registration'] = int(tag[1]) + 1
                row['last_trace'] = event
                if trace[2] == 'acquire_done' and (rc := CODE.search(line)):
                    event['rc'] = int(rc[1])
                    row.setdefault('acquires', []).append(event)
            if first is not None or not re.search(r'\bERROR\b', line, re.I):
                continue
            if not re.search(r'\b(?:HCCL|HCOMM)\b', line, re.I):
                continue
            lower = line.lower()
            hits = [k for k in KEYS if k.lower() in lower]
            if hits:
                rc = CODE.search(line)
                first = dict(line=line_no, matches=hits, code=int(rc[1]) if rc else None)
    return first, findings


def summarize(folder, exit_code):
    ranks = [rank_result(folder / f'rank-{i}.json', i) for i in range(8)]
    console = folder / 'console.log'
    first, findings = scan_console(console, ranks) if console.is_file() else (None, {})
    count = sum(r['status'] == 'ok' for r in ranks)
    ok = count == 8 and exit_code == 0
    summary = dict(status='ok' if ok else 'failed', exit_code=exit_code, ok_ranks=count,
                   ranks=ranks, first_error=first, findings=findings)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f"EP8 init {summary['status']} ({count}/8), exit={exit_code}, first_error={first}, findings={findings}")
    print(f"Report {folder / 'summary.json'}")
    return 0 if ok else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--exit-code', type=int, required=True)
    args = parser.parse_args()
    raise SystemExit(summarize(args.folder, args.exit_code))
