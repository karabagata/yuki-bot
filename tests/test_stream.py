from lichess.stream import parse_game_state

def test_parse_last_move_from_multi_move_state():
    event = {"type": "gameState", "moves": "e2e4 e7e5"}
    assert parse_game_state(event) == "e7e5"

def test_parse_single_move_state():
    event = {"type": "gameState", "moves": "e2e4"}
    assert parse_game_state(event) == "e2e4"

def test_parse_empty_moves_returns_none():
    event = {"type": "gameState", "moves": ""}
    assert parse_game_state(event) is None

def test_parse_missing_moves_key_returns_none():
    event = {"type": "gameState"}
    assert parse_game_state(event) is None
