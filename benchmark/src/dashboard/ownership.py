"""Linux loopback peer ownership; adapted from Group 3 dashboard_workstation.py."""
import socket

def connection_uid(client, server, table='/proc/net/tcp'):
    def address(value):
        return socket.inet_aton(value[0])[::-1].hex().upper() + f':{value[1]:04X}'
    try:
        source, destination = address(client), address(server)
        with open(table, encoding='ascii') as stream:
            for line in stream:
                fields = line.split()
                if len(fields) >= 8 and fields[1:4] == [source, destination, '01']:
                    return int(fields[7])
    except (OSError, ValueError):
        pass
    return None
