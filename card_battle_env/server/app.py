"""FastAPI app for the Card Battle environment."""

from openenv.core.env_server.http_server import create_app
from fastapi.responses import RedirectResponse

from ..models import CardBattleAction, CardBattleObservation
from .card_battle_environment import CardBattleEnvironment

app = create_app(
    CardBattleEnvironment,
    CardBattleAction,
    CardBattleObservation,
    env_name="card-battle",
    max_concurrent_envs=4,
)


@app.get("/", include_in_schema=False)
def index() -> RedirectResponse:
    return RedirectResponse(url="/docs", status_code=307)


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
