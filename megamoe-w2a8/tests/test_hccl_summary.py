"""Offline, synthetic rank files and console logs only."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class TestHcclSummary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for rank in range(8):
            self.write(rank)

    def write(self, rank, **changes):
        data = dict(rank=rank, status='ok', stages=[dict(stage='complete')], transport='hccl',
                    versions={'hcomm': dict(version='9.3.0.RC1', rc=0)})
        data.update(changes)
        (self.root / f'rank-{rank}.json').write_text(json.dumps(data))

    def check_summary(self, ok, exit_code=0):
        proc = subprocess.run([sys.executable, '-B', '-I', '-S', str(Path(__file__).with_name('hccl_summary.py')),
                               str(self.root), '--exit-code', str(exit_code)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0 if ok else 1, proc.stderr)
        text = (self.root / 'summary.json').read_text()
        for secret in ('192.0.2.', '0xabc123', 'secret', '/private/'):
            self.assertNotIn(secret, text + proc.stdout + proc.stderr)
        report = json.loads(text)
        self.assertEqual(report['status'], 'ok' if ok else 'failed')
        self.assertEqual(report['exit_code'], exit_code)
        self.assertEqual([row['rank'] for row in report['ranks']], list(range(8)))
        return report

    def test_complete_ranks_still_require_zero_launcher_status(self):
        self.write(2, transport='ipc')
        report = self.check_summary(True)
        self.assertEqual(report['ranks'][2]['transport'], 'ipc')
        self.assertEqual(report['ranks'][0]['hcomm'], '9.3.0.RC1')
        self.assertEqual(self.check_summary(False, 124)['ok_ranks'], 8)

    def test_trace_and_first_known_error(self):
        self.write(3, status='failed', stages=[dict(stage='failed', during='create_buffer',
                   error=dict(api='HcclChannelAcquire', code='4', tags=['UBMEM', 'secret']))])
        (self.root / 'console.log').write_text(
            '[INFO] HCCL CreateChannels\n[ERROR] APP RaInit\n[ERROR] HCOMM unknown\n'
            'DG_HCCL rank=3 stage=acquire_done tag=deep_gemm_mega_moe_0 rc=0\n'
            '[ERROR] HCOMM(17) /private/secret.cc PrepareV2ChannelAcquire ret=4 peer=192.0.2.20\n'
            'DG_HCCL rank=3 stage=acquire_done tag=deep_gemm_mega_moe_1 rc=4\n'
            '[ERROR] HCCL HcclChannelAcquire rc=6 ptr=0xabc123\n')
        report = self.check_summary(False, 1)
        rank = report['ranks'][3]
        self.assertEqual(rank['stage'], 'create_buffer')
        self.assertEqual(rank['error'], dict(api='HcclChannelAcquire', code=4, tags=['UBMEM']))
        self.assertEqual([(e['registration'], e['rc']) for e in rank['acquires']], [(1, 0), (2, 4)])
        self.assertEqual(report['first_error'], dict(line=5, code=4, matches=['PrepareV2ChannelAcquire']))

    def test_ge_and_device_port_failures_are_independent(self):
        self.write(0, status='failed', flags={'npu_ports': 'auto'},
                   versions={'has_wait_3_4_30': False}, stages=[dict(stage='failed', during='create_buffer')])
        (self.root / 'console.log').write_text(
            '[ERROR] GE /private/libcust_opmaster_rt2.0.so undefined symbol _ZNSt18condition_variable4wait\n'
            '[ERROR] HCCL Local PortData[rankId=0, type=PortDeploymentType::DEV_NET, id=0] listen the port 16666 failed\n'
            '[ERROR] HCCL CreateChannels ret[4]\n')
        report = self.check_summary(False, 1)
        self.assertEqual(report['findings']['listen_failed'], dict(line=2, port='16666'))
        self.assertEqual(report['findings']['ge_wait_symbol_error'], 1)
        self.assertEqual(report['first_error']['line'], 2)
        self.assertFalse(report['ranks'][0]['has_wait_3_4_30'])
        self.assertEqual(report['ranks'][0]['npu_ports'], 'auto')

    def test_partial_probe_and_strict_fields(self):
        (self.root / 'rank-0.json').unlink()
        (self.root / 'rank-1.json').write_text('{')
        self.write(2, status='running', stages=[dict(stage='acquire_bare')])
        self.write(3, status='failed', transport='secret', versions={'hcomm': {'version': '192.0.2.10'}},
                   stages=[dict(stage='failed', during='secret', error=dict(api='Hcclsecret', code='0xabc123'))])
        (self.root / 'console.log').write_text('DG_HCCL rank=0 stage=acquire mode=full tag=bare\n'
                                               '[ERROR] HCCL RaInit rc=192.0.2.93\n')
        report = self.check_summary(False)
        self.assertEqual(report['ok_ranks'], 4)
        self.assertEqual([r['status'] for r in report['ranks'][:4]], ['missing', 'invalid', 'running', 'failed'])
        self.assertEqual(report['ranks'][0]['last_trace']['stage'], 'acquire')
        self.assertIsNone(report['first_error']['code'])


if __name__ == '__main__':
    unittest.main()
