cmake_minimum_required(VERSION 4.4)
project(DoubleDQNMazeSolver)

set(CMAKE_CXX_STANDARD 26)

add_executable(DoubleDQNMazeSolver main.cpp
        experience.hpp
        neural_network.hpp
        neural_network.cpp
        double_dqn.hpp
        double_dqn.cpp)
