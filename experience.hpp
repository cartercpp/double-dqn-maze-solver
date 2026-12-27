//
// Created by cartercpp on 12/26/26.
//

#pragma once

#include <vector>
#include <cstddef>

struct experience
{
    std::vector<float> m_state,
                       m_nextState;
    std::size_t m_action;
    float m_reward;
    bool m_terminal;
};