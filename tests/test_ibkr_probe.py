from unittest.mock import patch

import pytest

import test_ibkr_connection as probe


@pytest.mark.parametrize("result, expected", [(0, True), (111, False)])
def test_connection_probe_uses_explicit_endpoint(result, expected):
    with patch.object(probe.socket, "socket") as constructor:
        sock = constructor.return_value
        sock.connect_ex.return_value = result
        assert probe.test_ibkr_connection("example.invalid", 1234) is expected
        sock.connect_ex.assert_called_once_with(("example.invalid", 1234))
        sock.close.assert_called_once_with()
