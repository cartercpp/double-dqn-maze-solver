# Double DQN Maze Solver

A reinforcement learning agent that learns to navigate a fixed 13 × 13 maze. I implemented Double DQN, the neural network, backpropagation, and Adam from scratch in C++.

The agent gets **one piece of information** at each step, its current position. It learns where the walls are and which moves lead to the goal through trial and error.

## Build and run

Use a terminal with ANSI color support and a C++ toolchain that provides `std::mdspan` and `std::format`. On Linux with GCC 16, run the following from the repository root.

```bash
g++-16 -std=c++23 -O3 -march=native -flto=auto -DNDEBUG -pthread \
    main.cpp neural_network.cpp double_dqn.cpp -o maze
./maze
```

1. **Train.** Each run starts with a new network. The terminal prints the total reward after each episode.
2. **Press Enter** to finish the current episode and watch the agent with exploration turned off. The red `o` is the agent, the green `_` is the goal, and the white vertical bars are walls.
3. **Press Enter again** to exit after the current demonstration finishes.

The demo uses the latest weights. If the agent repeats the same sequence of moves, its current policy has learned a loop. Restarting the program starts a fresh training run.

## How it learns

[The maze](main.cpp) stays the same across episodes, so each position uniquely identifies a state. The input is a 169-element vector with a single `1` at `row * 13 + column`. For example, the starting position `(1, 1)` activates index 14.

[The network](neural_network.cpp) has two hidden layers with 32 ReLU units each. Its four outputs estimate the discounted return for moving up, down, left, or right.

| Outcome | Reward |
| --- | ---: |
| Move to an open cell | −0.1 |
| Hit a wall and stay in place | −1 |
| Reach the goal | +10 |

The shortest route takes **28 moves**. That gives a printed episode reward of **7.3** from 27 ordinary moves and one move onto the goal. Training includes random actions, so the demo is a better way to check whether the agent can follow the route on its own.

### Double DQN

Every 16 steps within an episode, [the agent](double_dqn.cpp) samples 64 transitions from a replay buffer that holds up to 4,096. The online network selects the next action. The target network estimates its value.

```text
next_action = argmax Q_online(next_state)
target = reward + 0.99 * Q_target(next_state, next_action)
```

Reaching the goal ends the episode and makes the target equal to the immediate reward. Hitting the 300-step limit resets the maze, but the agent still estimates future rewards from its last position before the reset.
