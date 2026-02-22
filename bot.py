import os
from pathlib import Path
from dotenv import load_dotenv
import berserk
import torch
import config
from chess_engine.board import ChessBoard
from chess_engine.move_selector import MCTSMoveSelector
from lichess.client import LichessClient
from nn_engine.model import ValueNetwork

ACCEPTED_SPEEDS = set(config.ACCEPTED_TIME_CONTROLS)


def handle_game(client: LichessClient, game_id: str, bot_color: str, session, model) -> None:
    selector = MCTSMoveSelector(simulations=200, model=model)
    print(f"[Game {game_id}] Starting as {bot_color}")

    for event in session.bots.stream_game_state(game_id):
        event_type = event.get("type")

        if event_type == "gameFull":
            state = event.get("state")
            if state is None:
                continue
        elif event_type == "gameState":
            state = event
        elif event_type == "gameFinish":
            print(f"[Game {game_id}] Game over.")
            break
        else:
            continue

        if state.get("status") not in ("started", "created"):
            print(f"[Game {game_id}] Game ended with status: {state.get('status')}")
            break

        moves = state.get("moves", "").split()
        # Even number of moves = white to move; odd = black to move
        is_white_turn = len(moves) % 2 == 0
        is_bot_turn = (bot_color == "white" and is_white_turn) or \
                      (bot_color == "black" and not is_white_turn)

        if not is_bot_turn:
            continue

        # Reconstruct board from full move history
        board = ChessBoard()
        try:
            for move in moves:
                board.push_uci(move)
        except ValueError as exc:
            print(f"[Game {game_id}] Error replaying moves: {exc}. Skipping turn.")
            continue

        if board.is_game_over():
            break

        chosen = selector.select(board)
        print(f"[Game {game_id}] Playing: {chosen}")
        try:
            client.submit_move(game_id, chosen)
        except Exception as exc:
            print(f"[Game {game_id}] Failed to submit move {chosen}: {exc}")
            break


def load_model() -> ValueNetwork:
    checkpoint = Path(__file__).parent / "nn_engine" / "best_model.pt"
    model = ValueNetwork()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    print(f"Model loaded from {checkpoint}")
    return model


def main() -> None:
    load_dotenv()
    lichess_token = os.getenv("LICHESS_TOKEN")
    if not lichess_token:
        raise ValueError("LICHESS_TOKEN is missing. Add it to the .env file.")
    model = load_model()

    token_session = berserk.TokenSession(lichess_token)
    raw_session = berserk.Client(token_session)
    client = LichessClient(session=raw_session)

    print(f"Bot started as {config.BOT_USERNAME}. Listening for events...")

    for event in raw_session.bots.stream_incoming_events():
        event_type = event.get("type")

        if event_type == "challenge":
            challenge = event["challenge"]
            challenge_id = challenge["id"]
            speed = challenge.get("speed", "")

            if speed in ACCEPTED_SPEEDS:
                print(f"Accepting challenge {challenge_id} ({speed})")
                client.accept_challenge(challenge_id)
            else:
                print(f"Declining challenge {challenge_id} ({speed})")
                client.decline_challenge(challenge_id)

        elif event_type == "gameStart":
            game = event["game"]
            game_id = game["id"]
            bot_color = "white" if game.get("color") == "white" else "black"
            handle_game(client, game_id, bot_color, raw_session, model)


if __name__ == "__main__":
    main()
