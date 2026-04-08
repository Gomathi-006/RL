"""Compatibility wrapper exposing the package server at the template path."""

from card_battle_env.server.app import app as app
from card_battle_env.server.app import main as package_main


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    package_main(host=host, port=port)


if __name__ == "__main__":
    main()
