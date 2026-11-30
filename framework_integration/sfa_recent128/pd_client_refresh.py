"""Refresh local client registrations at the final startup KV boundary.

Call only AFTER the OUTERMOST Multi connector registered every child cache and
the persistent BF16 arena, BEFORE admitting service requests. The caller owns
the once-per-startup gate. This function invokes one supported native API; it
does not initialize another engine, register memory, retry, or run per request.

Primary-source mechanism (HIXL ce906d5d31399f90f4cd30513a9ec8d032df1c46):
HixlEngine::RegisterMem updates server_ and mem_map_, whereas the local client
memory list is copied when Connect/AutoConnect creates a peer. An existing
ClientManager::GetOrCreateClient returns ALREADY_CONNECTED before RegisterMem.
HcommChannel::RegMem populates HixlMemStore's separate client_regions_ map;
BatchValidateMemoryAccess checks remote/server first, local/client second.

https://github.com/hicann/hixl/blob/ce906d5d31399f90f4cd30513a9ec8d032df1c46/src/hixl/engine/hixl_engine.cc
https://github.com/hicann/hixl/blob/ce906d5d31399f90f4cd30513a9ec8d032df1c46/src/hixl/engine/client_manager.cc
https://github.com/hicann/hixl/blob/ce906d5d31399f90f4cd30513a9ec8d032df1c46/src/hixl/cs/hcomm_channel.cc
https://github.com/hicann/hixl/blob/ce906d5d31399f90f4cd30513a9ec8d032df1c46/src/hixl/cs/hixl_mem_store.cc

Mooncake's documented Python `disconnect_all_peers()` calls the native
disconnectAllPeers path, which quiesces outbound transfers and drops cached
clients. The next normal native transfer establishes a client using all final
startup registrations. Installed wheels must actually expose this method:
https://github.com/kvcache-ai/Mooncake/blob/main/python/mooncake/engine.pyi
https://github.com/kvcache-ai/Mooncake/blob/main/mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/transfer_executor_base.cpp

API success is not evidence of a healthy data plane or completed BF16 import.
"""


def refresh_client(engine):
    """Disconnect cached clients once; the startup caller enforces call count."""
    method = getattr(engine, "disconnect_all_peers", None)
    if not callable(method):
        raise RuntimeError(
            "RECENT128_PD_CLIENT_REFRESH_UNSUPPORTED: installed TransferEngine "
            "must expose disconnect_all_peers; no fallback was attempted")
    try:
        result = method()
    except Exception as error:
        raise RuntimeError(
            "RECENT128_PD_CLIENT_REFRESH_FAILED: disconnect_all_peers raised " +
            type(error).__name__) from error
    if type(result) is not int or result != 0:
        # Return values are scalar status codes; do not include object repr,
        # session settings or an engine pointer in the shared capability report.
        detail = str(result) if type(result) is int else type(result).__name__
        raise RuntimeError(
            "RECENT128_PD_CLIENT_REFRESH_FAILED: disconnect_all_peers returned " + detail)
    return dict(status="STARTUP_CLIENTS_DISCONNECTED", supported=True,
                method="disconnect_all_peers", native_result=0, native_calls=1,
                scope="after_outermost_startup_kv_registration",
                data_plane_validated=False)
