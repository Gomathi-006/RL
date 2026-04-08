"""Gradio UI for interacting with ShadowHeistEnv."""

from __future__ import annotations

import html
import json
from typing import Any, Dict, Optional

import gradio as gr

from agent import ShadowHeistDecisionAgent
from env import ACTION_SPACE, ShadowHeistEnv
from graders import grade_easy, grade_hard, grade_medium


CELL_STYLES = {
    "?": "background:#1f2937;color:#9ca3af;",
    ".": "background:#f8fafc;color:#475569;",
    "P": "background:#dbeafe;color:#1d4ed8;font-weight:700;",
    "G": "background:#fee2e2;color:#b91c1c;font-weight:700;",
    "T": "background:#fef3c7;color:#b45309;font-weight:700;",
    "E": "background:#dcfce7;color:#15803d;font-weight:700;",
}

DIFFICULTY_PRESETS = {
    "easy": {
        "grid_size": 6,
        "num_guards": 1,
        "num_treasures": 2,
        "seed": 7,
        "max_steps": 80,
    },
    "medium": {
        "grid_size": 8,
        "num_guards": 2,
        "num_treasures": 3,
        "seed": 7,
        "max_steps": 100,
    },
    "hard": {
        "grid_size": 10,
        "num_guards": 3,
        "num_treasures": 4,
        "seed": 7,
        "max_steps": 120,
    },
}


def _preset_values(difficulty: str) -> tuple[int, int, int, int, int]:
    preset = DIFFICULTY_PRESETS.get(difficulty, DIFFICULTY_PRESETS["medium"])
    return (
        preset["grid_size"],
        preset["num_guards"],
        preset["num_treasures"],
        preset["seed"],
        preset["max_steps"],
    )


def _create_session(
    grid_size: int,
    num_guards: int,
    num_treasures: int,
    seed: int,
    max_steps: int,
) -> Dict[str, Any]:
    env = ShadowHeistEnv(
        grid_size=grid_size,
        num_guards=num_guards,
        num_treasures=num_treasures,
        max_steps=max_steps,
        seed=seed,
    )
    agent = ShadowHeistDecisionAgent(seed=seed)
    state = env.reset()
    return {
        "env": env,
        "agent": agent,
        "state": state,
        "last_reward": 0.0,
        "last_action": "reset",
        "last_info": {"message": "New game started."},
    }


def _render_board(state: Dict[str, Any]) -> str:
    rows = []
    for row in state["visible_grid"]:
        cells = []
        for cell in row:
            style = CELL_STYLES.get(cell, CELL_STYLES["?"])
            cells.append(
                f"<td style='width:42px;height:42px;text-align:center;border:1px solid #cbd5e1;"
                f"font-family:monospace;font-size:20px;{style}'>{html.escape(cell)}</td>"
            )
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        "<table style='border-collapse:collapse;margin:auto;'>"
        + "".join(rows)
        + "</table>"
    )


def _render_summary(session: Dict[str, Any]) -> str:
    state = session["state"]
    info = session["last_info"]
    lines = [
        f"**Last action:** `{session['last_action']}`",
        f"**Last reward:** `{session['last_reward']}`",
        f"**Player:** `{state['player_pos']}`",
        f"**Exit:** `{state['exit']}`",
        f"**Guards:** `{state['guards']}`",
        f"**Treasures remaining:** `{state['remaining_treasures']}`",
        f"**Collected:** `{state['collected_treasures']}`",
        f"**Detected steps:** `{state['detected_steps']}`",
        f"**Hidden:** `{state['hidden']}`",
        f"**Step count:** `{state['step_count']} / {session['env'].max_steps}`",
        f"**Done:** `{state['done']}`",
        f"**Caught:** `{state['caught']}`",
        f"**Escaped:** `{state['escaped']}`",
        f"**Grades:** easy `{grade_easy(state)}`, medium `{grade_medium(state)}`, hard `{grade_hard(state)}`",
    ]
    if "message" in info:
        lines.append(f"**Message:** {info['message']}")
    return "\n\n".join(lines)


def _render_info(session: Dict[str, Any]) -> str:
    return json.dumps(session["last_info"], indent=2, default=str)


def _render_outputs(session: Dict[str, Any]):
    return (
        session,
        _render_board(session["state"]),
        _render_summary(session),
        _render_info(session),
    )


def _step_session(session: Optional[Dict[str, Any]], action: str):
    if session is None:
        session = _create_session(8, 2, 3, 7, 100)

    env: ShadowHeistEnv = session["env"]
    if session["state"]["done"]:
        session["last_action"] = action
        session["last_reward"] = 0.0
        session["last_info"] = {"message": "Episode already finished. Reset to start a new run."}
        return _render_outputs(session)

    state, reward, _, info = env.step(action)
    session["state"] = state
    session["last_reward"] = reward
    session["last_action"] = action
    session["last_info"] = info
    return _render_outputs(session)


def reset_game(
    grid_size: int,
    num_guards: int,
    num_treasures: int,
    seed: int,
    max_steps: int,
):
    session = _create_session(grid_size, num_guards, num_treasures, seed, max_steps)
    return _render_outputs(session)


def apply_difficulty(difficulty: str):
    return _preset_values(difficulty)


def take_action(session: Optional[Dict[str, Any]], action: str):
    return _step_session(session, action)


def agent_step(session: Optional[Dict[str, Any]]):
    if session is None:
        session = _create_session(8, 2, 3, 7, 100)
    action = session["agent"].decide_action(session["state"])
    return _step_session(session, action)


def auto_play(session: Optional[Dict[str, Any]], turns: int):
    if session is None:
        session = _create_session(8, 2, 3, 7, 100)

    for _ in range(max(1, int(turns))):
        if session["state"]["done"]:
            break
        action = session["agent"].decide_action(session["state"])
        _step_session(session, action)
    return _render_outputs(session)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Shadow Heist") as demo:
        gr.Markdown(
            """
            # Shadow Heist
            Play the stealth grid manually or let the fallback/Hugging Face agent drive the run.
            """
        )

        session = gr.State()

        with gr.Row():
            with gr.Column(scale=1):
                difficulty = gr.Dropdown(
                    choices=["easy", "medium", "hard"],
                    value="medium",
                    label="Difficulty",
                )
                grid_size = gr.Slider(5, 12, value=8, step=1, label="Grid Size")
                num_guards = gr.Slider(1, 4, value=2, step=1, label="Guards")
                num_treasures = gr.Slider(1, 5, value=3, step=1, label="Treasures")
                seed = gr.Number(value=7, precision=0, label="Seed")
                max_steps = gr.Slider(20, 200, value=100, step=1, label="Max Steps")
                reset_btn = gr.Button("Reset Game", variant="primary")
                auto_turns = gr.Slider(1, 50, value=10, step=1, label="Agent Auto-Run Turns")
                agent_btn = gr.Button("Agent Step")
                autoplay_btn = gr.Button("Auto Run Agent")

            with gr.Column(scale=2):
                board = gr.HTML(label="Board")
                summary = gr.Markdown(label="Summary")

        gr.Markdown("## Manual Controls")
        with gr.Row():
            up_btn = gr.Button("Up")
            down_btn = gr.Button("Down")
            left_btn = gr.Button("Left")
            right_btn = gr.Button("Right")
            hide_btn = gr.Button("Hide")
            steal_btn = gr.Button("Steal")
            wait_btn = gr.Button("Wait")

        info = gr.Code(label="Last Step Info", language="json", interactive=False)

        outputs = [session, board, summary, info]

        difficulty.change(
            apply_difficulty,
            inputs=[difficulty],
            outputs=[grid_size, num_guards, num_treasures, seed, max_steps],
        )
        reset_btn.click(
            reset_game,
            inputs=[grid_size, num_guards, num_treasures, seed, max_steps],
            outputs=outputs,
        )
        agent_btn.click(agent_step, inputs=[session], outputs=outputs)
        autoplay_btn.click(auto_play, inputs=[session, auto_turns], outputs=outputs)

        action_map = {
            up_btn: "move_up",
            down_btn: "move_down",
            left_btn: "move_left",
            right_btn: "move_right",
            hide_btn: "hide",
            steal_btn: "steal",
            wait_btn: "wait",
        }
        for button, action in action_map.items():
            button.click(
                lambda current_session, current_action=action: take_action(current_session, current_action),
                inputs=[session],
                outputs=outputs,
            )

        demo.load(
            reset_game,
            inputs=[grid_size, num_guards, num_treasures, seed, max_steps],
            outputs=outputs,
        )

    return demo


def main() -> None:
    app = build_app()
    app.launch()


if __name__ == "__main__":
    main()
