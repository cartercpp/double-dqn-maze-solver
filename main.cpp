#include <iostream>
#include <format>
#include <vector>
#include <utility>
#include <chrono>
#include <thread>
#include <stop_token>
#include <cstddef>
#include "experience.hpp"
#include "double_dqn.hpp"

enum class ITEM{AGENT, WALL, SPACE, END};
enum class ACTION{UP, DOWN, LEFT, RIGHT};

int main()
{
    constexpr std::size_t rows = 13,
                          columns = 13,
                          startRow = 1,
                          startColumn = 1,
                          maxSteps = 300;

    constexpr std::size_t hiddenLayerSize = 150,
                          actions = 4,
                          batchSize = 64,
                          bufferCapacity = batchSize * 16,
                          synchronizationInterval = batchSize * 8;

    constexpr float learningRate = 0.001f,
                    beta1 = 0.9f,
                    beta2 = 0.999f,
                    gamma = 0.99f,
                    initialEpsilon = 1.0f,
                    epsilonDecayRate = 0.99999f,
                    minEpsilon = 0.05f;

    const std::vector<ITEM> maze = {
        ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL,
        ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL,
        ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::SPACE, ITEM::WALL,
        ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL,
        ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::WALL,
        ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::WALL,
        ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::SPACE, ITEM::WALL,
        ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::WALL,
        ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::WALL, ITEM::WALL,
        ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL,
        ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::SPACE, ITEM::WALL,
        ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::WALL, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::SPACE, ITEM::END, ITEM::WALL,
        ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL, ITEM::WALL
    };

    auto getMazeVector = [&maze](std::size_t agentRow, std::size_t agentColumn) {
        std::vector<float> vec;
        vec.reserve(maze.size());

        for (const ITEM item : maze)
            switch (item)
            {
                case ITEM::WALL:
                    vec.emplace_back(-1.0f);
                    break;
                case ITEM::SPACE:
                    vec.emplace_back(0.0f);
                    break;
                case ITEM::END:
                    vec.emplace_back(0.5f);
            }

        vec[agentRow * columns + agentColumn] = 1.0f;

        return vec;
    };

    auto getItem = [&maze](std::size_t row, std::size_t column) {
        return maze[row * columns + column];
    };

    double_dqn mazeAgent(
        {rows * columns, hiddenLayerSize, hiddenLayerSize, actions},
        learningRate,
        beta1,
        beta2,
        gamma,
        initialEpsilon,
        epsilonDecayRate,
        minEpsilon,
        bufferCapacity,
        batchSize,
        synchronizationInterval
    );

    {
        std::cout << "\033[2J\033[0H";
        std::jthread thr{[&](std::stop_token st) {
            while (!st.stop_requested())
            {
                std::size_t agentRow = startRow,
                            agentColumn = startColumn,
                            steps = 0;

                float totalReward = 0.0f;

                while ((steps < maxSteps) && (getItem(agentRow, agentColumn) != ITEM::END))
                {
                    std::vector<float> state{getMazeVector(agentRow, agentColumn)};
                    const std::size_t action = mazeAgent.select_action(state);
                    float reward = -0.1f;

                    switch (static_cast<ACTION>(action))
                    {
                        case ACTION::UP:
                            if ((agentRow > 0) && (getItem(agentRow - 1, agentColumn) != ITEM::WALL))
                                --agentRow;
                            else
                                reward = -1.0f;

                            break;
                        case ACTION::DOWN:
                            if ((agentRow + 1 < rows) && (getItem(agentRow + 1, agentColumn) != ITEM::WALL))
                                ++agentRow;
                            else
                                reward = -1.0f;

                            break;
                        case ACTION::LEFT:
                            if ((agentColumn > 0) && (getItem(agentRow, agentColumn - 1) != ITEM::WALL))
                                --agentColumn;
                            else
                                reward = -1.0f;

                            break;
                        case ACTION::RIGHT:
                            if ((agentColumn + 1 < columns) && (getItem(agentRow, agentColumn + 1) != ITEM::WALL))
                                ++agentColumn;
                            else
                                reward = -1.0f;

                            break;
                    }

                    if (getItem(agentRow, agentColumn) == ITEM::END)
                        reward = 10.0f;
                    else if (steps + 1 == maxSteps)
                        reward = -10.0f;

                    std::vector<float> nextState{getMazeVector(agentRow, agentColumn)};

                    mazeAgent.store_experience(experience{
                        .m_state = std::move(state),
                        .m_nextState = std::move(nextState),
                        .m_action = action,
                        .m_reward = reward,
                        .m_terminal = (steps + 1 == maxSteps) || (getItem(agentRow, agentColumn) == ITEM::END)
                    });
                    totalReward += reward;
                    ++steps;

                    if (steps % 16 == 0)
                        mazeAgent.train();
                }

                std::cout << "Total reward: " << totalReward << '\n';
            }
        }};
        std::cin.get();
    }

    {
        std::cout << "\033[?25l";
        std::jthread thr{[&](std::stop_token st) {
            while (!st.stop_requested())
            {
                std::size_t agentRow = startRow,
                            agentColumn = startColumn,
                            steps = 0;

                while ((steps < maxSteps) && (getItem(agentRow, agentColumn) != ITEM::END))
                {
                    std::vector<float> state{getMazeVector(agentRow, agentColumn)};
                    const std::size_t action = mazeAgent.select_action(state);

                    switch (static_cast<ACTION>(action))
                    {
                        case ACTION::UP:
                            if ((agentRow > 0) && (getItem(agentRow - 1, agentColumn) != ITEM::WALL))
                                --agentRow;
                            break;
                        case ACTION::DOWN:
                            if ((agentRow + 1 < rows) && (getItem(agentRow + 1, agentColumn) != ITEM::WALL))
                                ++agentRow;
                            break;
                        case ACTION::LEFT:
                            if ((agentColumn > 0) && (getItem(agentRow, agentColumn - 1) != ITEM::WALL))
                                --agentColumn;
                            break;
                        case ACTION::RIGHT:
                            if ((agentColumn + 1 < columns) && (getItem(agentRow, agentColumn + 1) != ITEM::WALL))
                                ++agentColumn;
                            break;
                    }

                    std::cout << "\033[2J\033[0H";
                    for (std::size_t row = 0; row < rows; ++row)
                    {
                        for (std::size_t column = 0; column < columns; ++column)
                            switch (maze[row * columns + column])
                            {
                                case ITEM::WALL:
                                    std::cout << "\033[38;2;255;255;255m|";
                                    break;
                                case ITEM::SPACE:
                                    std::cout << ' ';
                                    break;
                                case ITEM::END:
                                    std::cout << "\033[38;2;0;255;0m_";
                                    break;
                            }

                        std::cout << '\n';
                    }
                    std::cout << std::format("\033[{};{}H\033[38;2;255;0;0mo", agentRow + 1, agentColumn + 1);
                    std::cout << std::flush;
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));

                    ++steps;
                }
            }
        }};
        std::cin.get();
    }
}