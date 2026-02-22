from unittest.mock import MagicMock
from lichess.client import LichessClient

def test_submit_move_calls_correct_endpoint():
    mock_session = MagicMock()
    client = LichessClient(session=mock_session)
    client.submit_move("gameId123", "e2e4")
    mock_session.bots.make_move.assert_called_once_with("gameId123", "e2e4")

def test_accept_challenge_calls_correct_endpoint():
    mock_session = MagicMock()
    client = LichessClient(session=mock_session)
    client.accept_challenge("challengeId456")
    mock_session.challenges.accept.assert_called_once_with("challengeId456")

def test_decline_challenge_calls_correct_endpoint():
    mock_session = MagicMock()
    client = LichessClient(session=mock_session)
    client.decline_challenge("challengeId789")
    mock_session.challenges.decline.assert_called_once_with("challengeId789")
