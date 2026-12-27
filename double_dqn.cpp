//
// Created by cartercpp on 12/26/26.
//

#include "double_dqn.hpp"
#include <vector>
#include <deque>
#include <random>
#include <algorithm>
#include <ranges>
#include <cstddef>
#include "experience.hpp"
#include "neural_network.hpp"

std::size_t double_dqn::select_action(const std::vector<float>& state)
{
    const bool explore = m_explorationDist(m_rng) < m_epsilon;

    // Keep exploration disabled when evaluation sets epsilon to zero.
    if (m_epsilon > m_minEpsilon)
        m_epsilon = std::max(m_minEpsilon, m_epsilon * m_epsilonDecayRate);

    if (explore)
        return m_actionDist(m_rng);

    const std::vector<float> qValues{m_onlineNetwork.forward(state).back()};
    return std::ranges::max_element(qValues) - std::ranges::begin(qValues);
}

void double_dqn::store_experience(const experience& ex)
{
    if (m_replayBuffer.size() == m_bufferCapacity)
        m_replayBuffer.pop_front();

    m_replayBuffer.push_back(ex);
}

void double_dqn::train()
{
    if (m_replayBuffer.empty())
        return;

    std::uniform_int_distribution<std::size_t> bufferIndexDist(0, m_replayBuffer.size() - 1);

    for (std::size_t iter = 0; iter < m_batchSize; ++iter)
    {
        const experience& ex{m_replayBuffer[bufferIndexDist(m_rng)]};
        float discountedReturn = ex.m_reward;

        if (!ex.m_terminal)
        {
            const std::vector<float> nextStateQValues{m_onlineNetwork.forward(ex.m_nextState).back()},
                                     targetNextStateQValues{m_targetNetwork.forward(ex.m_nextState).back()};

            const std::size_t nextStateActionIndex = std::ranges::max_element(nextStateQValues)
                                                        - std::ranges::begin(nextStateQValues);

            discountedReturn += m_gamma * targetNextStateQValues[nextStateActionIndex];
        }

        const std::vector<std::vector<float>> activations{m_onlineNetwork.forward(ex.m_state)};
        const float predictedDiscountedReturn = activations.back()[ex.m_action];

        std::vector<float> gradient(m_actions, 0.0f);
        gradient[ex.m_action] = predictedDiscountedReturn - discountedReturn;

        m_onlineNetwork.backward(activations, gradient);
        ++m_trainingSteps;

        if (m_trainingSteps % m_synchronizationInterval == 0)
            m_targetNetwork = m_onlineNetwork;
    }

    m_onlineNetwork.update_weights_and_biases();
}

double_dqn::double_dqn(
    const std::vector<std::size_t>& layerSizes,
    float learningRate,
    float beta1,
    float beta2,
    float gamma,
    float initialEpsilon,
    float epsilonDecayRate,
    float minEpsilon,
    std::size_t bufferCapacity,
    std::size_t batchSize,
    std::size_t synchronizationInterval
)
    : m_onlineNetwork{layerSizes, learningRate, beta1, beta2},
    m_targetNetwork{m_onlineNetwork},
    m_gamma{gamma},
    m_epsilon{initialEpsilon},
    m_epsilonDecayRate{epsilonDecayRate},
    m_minEpsilon{minEpsilon},
    m_actions{layerSizes.back()},
    m_bufferCapacity{bufferCapacity},
    m_batchSize{batchSize},
    m_synchronizationInterval{synchronizationInterval},
    m_rng{std::random_device{}()},
    m_explorationDist(0.0f, 1.0f),
    m_actionDist(0, layerSizes.back() - 1),
    m_trainingSteps(1)
{}