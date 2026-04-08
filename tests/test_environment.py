"""Tests for ShadowHeistEnv."""

from env import ShadowHeistEnv
from graders import grade_easy, grade_hard, grade_medium
from tasks import collect_one, perfect_escape, safe_heist
from agent import ShadowHeistDecisionAgent


def test_reset_returns_expected_shape():
    env = ShadowHeistEnv(grid_size=8, num_guards=2, num_treasures=3, seed=1)
    state = env.reset()

    assert set(("player_pos", "guards", "treasures", "exit", "visible_grid")).issubset(state)
    assert len(state["guards"]) == 2
    assert len(state["treasures"]) == 3
    assert len(state["visible_grid"]) == 8


def test_steal_removes_treasure_and_rewards():
    env = ShadowHeistEnv(grid_size=6, num_guards=1, num_treasures=1, seed=2)
    env.reset()
    env.player_pos = env.treasures[0]

    state, reward, done, info = env.step("steal")

    assert reward >= 10.0
    assert state["collected_treasures"] == 1
    assert info["treasure_stolen"] is True
    assert done is False


def test_hide_reduces_detection_progress():
    env = ShadowHeistEnv(
        grid_size=6,
        num_guards=1,
        num_treasures=1,
        detection_radius=3,
        hide_detection_multiplier=0.0,
        seed=3,
    )
    env.reset()
    env.player_pos = (2, 2)
    env.guards[0].position = (2, 3)

    state, reward, done, info = env.step("hide")

    assert state["detected_steps"] == 0
    assert info["detected"] is False
    assert done is False
    assert reward >= 0.2


def test_caught_after_repeated_detection():
    env = ShadowHeistEnv(
        grid_size=6,
        num_guards=1,
        num_treasures=1,
        detection_radius=4,
        max_detection_steps=2,
        hide_detection_multiplier=1.0,
        seed=4,
    )
    env.reset()
    env.player_pos = (1, 1)
    env.guards[0].position = (1, 2)

    _, _, done_first, info_first = env.step("wait")
    state, reward, done_second, info_second = env.step("wait")

    assert done_first is False
    assert info_first["detected"] is True
    assert done_second is True
    assert info_second["caught"] is True
    assert state["caught"] is True
    assert reward <= -55.0


def test_escape_ends_episode_with_bonus():
    env = ShadowHeistEnv(grid_size=6, num_guards=1, num_treasures=1, seed=5)
    env.reset()
    env.collected_treasures = 1
    env.treasures.clear()
    env.player_pos = env.exit_pos

    state, reward, done, info = env.step("wait")

    assert done is True
    assert info["escaped"] is True
    assert state["escaped"] is True
    assert reward >= 89.9


def test_tasks_and_graders():
    final_state = {
        "collected_treasures": 3,
        "remaining_treasures": 0,
        "caught": False,
        "escaped": True,
    }

    assert collect_one(final_state) is True
    assert safe_heist(final_state) is True
    assert perfect_escape(final_state) is True
    assert grade_easy(final_state) == 1.0
    assert grade_medium(final_state) == 1.0
    assert grade_hard(final_state) == 1.0


def test_seeded_agent_run_escapes_on_medium():
    env = ShadowHeistEnv(grid_size=8, num_guards=2, num_treasures=3, seed=7)
    agent = ShadowHeistDecisionAgent(seed=7)

    state = env.reset()
    done = False

    while not done:
        action = agent.decide_action(state)
        state, _, done, _ = env.step(action)

    assert state["caught"] is False
    assert state["collected_treasures"] == 3
    assert state["escaped"] is True
    assert grade_medium(state) == 1.0


def test_seeded_agent_run_escapes_on_hard():
    env = ShadowHeistEnv(grid_size=10, num_guards=3, num_treasures=4, seed=7, max_steps=120)
    agent = ShadowHeistDecisionAgent(seed=7)

    state = env.reset()
    done = False

    while not done:
        action = agent.decide_action(state)
        state, _, done, _ = env.step(action)

    assert state["caught"] is False
    assert state["collected_treasures"] == 4
    assert state["escaped"] is True
    assert grade_hard(state) == 1.0
