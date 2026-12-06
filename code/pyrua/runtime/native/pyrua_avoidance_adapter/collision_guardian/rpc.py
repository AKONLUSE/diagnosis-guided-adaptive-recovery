
def make_rpc_client(endpoint):
    from rpent.utils.rpc import parse_endpoint
    protocol,host,port = parse_endpoint(endpoint)
    if protocol == 'http':
        from rpent.utils.http_rpc import HttpRpcClient
        return HttpRpcClient(f'http://{host}:{port}')
    if protocol == 'socket':
        from rpent.utils.socket_rpc import SocketRpcClient
        return SocketRpcClient(host,port)
    raise ValueError('unsupported RPC transport')
