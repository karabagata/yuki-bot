def parse_game_state(event: dict) -> str | None:
    moves = event.get("moves") or ""
    moves = moves.strip()
    if not moves:
        return None
    return moves.split()[-1]
