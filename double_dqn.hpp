//
// Created by cartercpp on 12/26/26.
//

#pragma once

#include <vector>
#include <deque>
#include <random>
#include <cstddef>
#include "experience.hpp"
#include "neural_network.hpp"

class double_dqn
{
public:

    // CONSTRUCTORS

    explicit double_dqn(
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
    );
        //pre((beta1 >= 0.0f) && (beta1 <= 1.0f))
        //pre((beta2 >= 0.0f) && (beta2 <= 1.0f))
        //pre((gamma >= 0.0f) && (gamma <= 1.0f))
        //pre((epsilon >= 0.0f) && (epsilon <= 1.0f));

    // METHODS

    std::size_t select_action(const std::vector<float>& state);
    void store_experience(const experience& ex);
    void train();
    void set_epsilon(float epsilon) {m_epsilon = epsilon;}

private:

    neural_network m_onlineNetwork,
                   m_targetNetwork;
    std::deque<experience> m_replayBuffer;
    std::mt19937_64 m_rng;
    std::uniform_real_distribution<float> m_explorationDist;
    std::uniform_int_distribution<std::size_t> m_actionDist;
    std::size_t m_actions,
                m_bufferCapacity,
                m_batchSize,
                m_trainingSteps,
                m_synchronizationInterval;
    float m_gamma,
          m_epsilon,
          m_epsilonDecayRate,
          m_minEpsilon;
};