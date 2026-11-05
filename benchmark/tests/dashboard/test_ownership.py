import os
import threading
import unittest
from unittest.mock import patch
from urllib.request import urlopen
from urllib.error import HTTPError
from dashboard.app import make_server
from dashboard.ownership import connection_uid

class OwnershipTest(unittest.TestCase):
    def test_missing_socket_table_fails_closed(self):
        self.assertIsNone(connection_uid(('127.0.0.1',1),('127.0.0.1',2),'/nonexistent/socket-table'))

    def test_http_owner_boundary(self):
        server=make_server(None)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        url=f'http://127.0.0.1:{server.server_port}/'
        try:
            with urlopen(url) as response:self.assertEqual(response.status,200)
            for uid in (None,os.getuid()+1):
                with patch('dashboard.ownership.connection_uid',return_value=uid):
                    with self.assertRaises(HTTPError) as error:urlopen(url)
                    self.assertEqual(error.exception.code,403)
        finally:
            server.shutdown();server.server_close();thread.join()
