"""Mooncake READ ABI with independent local and remote registration owners.

The first address list belongs to the local client even for READ; bytes move
from the second (remote) list into it. These host tests use actual distinct
addresses and copies, with no shared registration registry to mask reversal.
"""
import ctypes
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from framework_integration.sfa_recent128.pd_tail import read_registered


class Buffer:
    def __init__(self,nbytes,fill):
        self.nbytes=nbytes
        self.owner=ctypes.create_string_buffer(nbytes)
        self.pointer=ctypes.addressof(self.owner)
        ctypes.memset(self.pointer,fill,nbytes)
    def raw(self):return ctypes.string_at(self.pointer,self.nbytes)
    def cpu(self):raise AssertionError("Payload CPU serialization is forbidden")
    def numpy(self):raise AssertionError("Payload NumPy serialization is forbidden")
    def tolist(self):raise AssertionError("Payload list serialization is forbidden")


class RemoteOwner:
    def __init__(self,buffers):
        self.buffers=tuple(buffers)
        self.registered={value.pointer:value.nbytes for value in buffers}


class ClientEngine:
    """Only local destinations can be in this client's registration table."""
    def __init__(self,remote):
        self.remote=remote
        self.registered={}
        self.calls=[]
        self.copies=0
    def register_memory(self,pointer,nbytes):
        self.registered[pointer]=nbytes
        return 0
    def batch_transfer_sync_read(self,session,buffers,peer_buffer_addresses,lengths):
        self.calls.append((session,tuple(buffers),tuple(peer_buffer_addresses),tuple(lengths)))
        if not (len(buffers)==len(peer_buffer_addresses)==len(lengths)):
            raise RuntimeError("Address/length list mismatch")
        # ABI ownership is validated for the whole batch before any copy.
        for local,nbytes in zip(buffers,lengths):
            if self.registered.get(local,0)<nbytes:
                raise RuntimeError("Client memory verification failed: local buffer is not registered")
        for remote,nbytes in zip(peer_buffer_addresses,lengths):
            if self.remote.registered.get(remote,0)<nbytes:
                raise RuntimeError("Server memory verification failed: remote buffer is not registered")
        for local,remote,nbytes in zip(buffers,peer_buffer_addresses,lengths):
            ctypes.memmove(local,remote,nbytes)
            self.copies+=1
        return 0


class PDReadContractTests(unittest.TestCase):
    def fixture(self):
        lengths=(23552,2944,184,184)  # 23-token BF16 latent/RoPE and INT64 tags.
        remote=[Buffer(nbytes,41+index) for index,nbytes in enumerate(lengths)]
        local=[Buffer(nbytes,91+index) for index,nbytes in enumerate(lengths)]
        engine=ClientEngine(RemoteOwner(remote))
        for value in local:engine.register_memory(value.pointer,value.nbytes)
        self.assertTrue(set(engine.registered).isdisjoint(engine.remote.registered))
        return engine,local,remote,lengths

    def test_helper_reads_remote_bytes_into_local_buffers_and_keeps_source_unchanged(self):
        engine,local,remote,lengths=self.fixture()
        source_before=[value.raw() for value in remote]
        result=read_registered(engine,"remote-peer",local_buffers=[value.pointer for value in local],
            remote_sources=[value.pointer for value in remote],lengths=lengths)
        self.assertEqual(result,0)
        self.assertEqual([value.raw() for value in local],source_before)
        self.assertEqual([value.raw() for value in remote],source_before)
        self.assertEqual(engine.copies,4)
        self.assertEqual(engine.calls[0][1],tuple(value.pointer for value in local))
        self.assertEqual(engine.calls[0][2],tuple(value.pointer for value in remote))

    def test_old_remote_first_order_fails_local_ownership_before_any_copy(self):
        engine,local,remote,lengths=self.fixture()
        local_before=[value.raw() for value in local]
        remote_before=[value.raw() for value in remote]
        with self.assertRaisesRegex(RuntimeError,"Client memory verification failed"):
            engine.batch_transfer_sync_read("remote-peer",[value.pointer for value in remote],
                [value.pointer for value in local],lengths)
        self.assertEqual(engine.copies,0)
        self.assertEqual([value.raw() for value in local],local_before)
        self.assertEqual([value.raw() for value in remote],remote_before)

    def test_local_registration_cannot_substitute_for_remote_ownership(self):
        engine,local,remote,lengths=self.fixture()
        engine.remote.registered.pop(remote[-1].pointer)
        with self.assertRaisesRegex(RuntimeError,"Server memory verification failed"):
            read_registered(engine,"remote-peer",local_buffers=[value.pointer for value in local],
                remote_sources=[value.pointer for value in remote],lengths=lengths)
        self.assertEqual(engine.copies,0)


if __name__=="__main__":unittest.main()
