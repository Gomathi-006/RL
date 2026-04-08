"""Example loop for ShadowHeistEnv."""

from __future__ import annotations

from agent import ShadowHeistDecisionAgent
from env import ShadowHeistEnv
from graders import grade_easy, grade_hard, grade_medium


def main() -> None:
    env = ShadowHeistEnv(grid_size=8, num_guards=2, num_treasures=3, seed=7)
    agent = ShadowHeistDecisionAgent(seed=7)

    state = env.reset()
    print("Initial state")
    print(env.render())
    print(state)

    done = False
    while not done:
        action = agent.decide_action(state)
        state, reward, done, info = env.step(action)
        print(f"\nAction: {action}")
        print(env.render())
        print(f"Reward: {reward}")
        print(f"Detected steps: {state['detected_steps']}")
        print(f"Collected treasures: {state['collected_treasures']}")
        print(f"Info: {info}")

    print("\nFinal scores")
    print(f"grade_easy: {grade_easy(state)}")
    print(f"grade_medium: {grade_medium(state)}")
    print(f"grade_hard: {grade_hard(state)}")


if __name__ == "__main__":
    main()
