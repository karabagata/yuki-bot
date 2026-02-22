import berserk

class LichessClient:
    def __init__(self, session=None, token: str | None = None):
        if session is not None:
            self._session = session
        elif token is not None:
            self._session = berserk.Client(berserk.TokenSession(token))
        else:
            raise ValueError("Either session or token must be provided")

    def submit_move(self, game_id: str, move: str) -> None:
        self._session.bots.make_move(game_id, move)

    def accept_challenge(self, challenge_id: str) -> None:
        self._session.challenges.accept(challenge_id)

    def decline_challenge(self, challenge_id: str) -> None:
        self._session.challenges.decline(challenge_id)
