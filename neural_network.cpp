//
// Created by cartercpp on 12/26/26.
//

#include "neural_network.hpp"
#include <vector>
#include <mdspan>
#include <utility>
#include <algorithm>
#include <ranges>
#include <random>
#include <cstddef>
#include <cmath>

float neural_network::Relu(float x) noexcept
{
    return (x > 0.0f) ? x : 0.0f;
}

float neural_network::ReluDerivative(float x) noexcept
{
    return (x > 0.0f) ? 1.0f : 0.0f;
}

std::vector<float> neural_network::OuterProduct(const std::vector<float>& lArg, const std::vector<float>& rArg)
{
    std::vector<float> output(lArg.size() * rArg.size(), 0.0f);
    for (std::size_t i = 0; i < lArg.size(); ++i)
        for (std::size_t i2 = 0; i2 < rArg.size(); ++i2)
            std::mdspan(output.data(), lArg.size(), rArg.size())[i, i2] = lArg[i] * rArg[i2];

    return output;
}

std::vector<float> neural_network::MatrixMatrix(Matrix lArg, Matrix rArg)
{
    const std::size_t rows = lArg.extent(0),
                      columns = rArg.extent(1),
                      iterCount = lArg.extent(1);

    std::vector<float> output(rows * columns, 0.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            for (std::size_t i = 0; i < iterCount; ++i)
                std::mdspan(output.data(), rows, columns)[row, column] += lArg[row, i] * rArg[i, column];

    return output;
}

std::vector<float> neural_network::MatrixVector(Matrix mat, const std::vector<float>& vec)
{
    const std::size_t rows = mat.extent(0);

    std::vector<float> output(rows, 0.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t i = 0; i < vec.size(); ++i)
            output[row] += mat[row, i] * vec[i];

    return output;
}

std::vector<float> neural_network::VectorMatrix(const std::vector<float>& vec, Matrix mat)
{
    const std::size_t columns = mat.extent(1);

    std::vector<float> output(columns, 0.0f);
    for (std::size_t i = 0; i < vec.size(); ++i)
        for (std::size_t column = 0; column < columns; ++column)
            output[column] += vec[i] * mat[i, column];

    return output;
}

std::vector<std::vector<float>> neural_network::forward(const std::vector<float>& input) const
{
    std::vector<std::vector<float>> activations;
    activations.reserve(m_layerSizes.size());
    activations.push_back(input);

    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        std::vector<float> layerActivations = MatrixVector(
            Matrix{m_weights[weightIndex].data(), m_layerSizes[weightIndex + 1], m_layerSizes[weightIndex]},
            activations[weightIndex]
        );

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
        {
            layerActivations[neuron] += m_biases[weightIndex][neuron];

            if (weightIndex + 1 < m_weights.size())
                layerActivations[neuron] = Relu(layerActivations[neuron]);
        }

        activations.emplace_back(std::move(layerActivations));
    }

    return activations;
}

std::vector<float> neural_network::backward(
    const std::vector<std::vector<float>>& activations,
    std::vector<float> gradient
)
{
    for (std::size_t weightIndex = m_weights.size(); weightIndex-- > 0;)
    {
        if (weightIndex + 1 < m_weights.size())
            for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
                gradient[neuron] *= ReluDerivative(activations[weightIndex + 1][neuron]);

        const std::vector<float> weightGradient{OuterProduct(gradient, activations[weightIndex])};
        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1] * m_layerSizes[weightIndex]; ++neuron)
            m_weightGradients[weightIndex][neuron] += weightGradient[neuron];

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
            m_biasGradients[weightIndex][neuron] += gradient[neuron];

        gradient = VectorMatrix(
            gradient,
            Matrix{m_weights[weightIndex].data(), m_layerSizes[weightIndex + 1], m_layerSizes[weightIndex]}
        );
    }

    return gradient;
}

void neural_network::update_weights_and_biases()
{
    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1] * m_layerSizes[weightIndex]; ++neuron)
        {
            float& g = m_weightGradients[weightIndex][neuron];
            float& m = m_weightGradientsEMA[weightIndex][neuron];
            float& v = m_squaredWeightGradientsEMA[weightIndex][neuron];

            m = m_beta1 * m + (1 - m_beta1) * g;
            v = m_beta2 * v + (1 - m_beta2) * g * g;

            const float mHat = m / static_cast<float>(1.0f - std::pow(m_beta1, m_timestep)),
                        vHat = v / static_cast<float>(1.0f - std::pow(m_beta2, m_timestep));

            m_weights[weightIndex][neuron] -= m_learningRate * mHat / std::max(std::sqrt(vHat), s_epsilon);
            g = 0.0f;
        }

    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
        {
            float& g = m_biasGradients[weightIndex][neuron];
            float& m = m_biasGradientsEMA[weightIndex][neuron];
            float& v = m_squaredBiasGradientsEMA[weightIndex][neuron];

            m = m_beta1 * m + (1 - m_beta1) * g;
            v = m_beta2 * v + (1 - m_beta2) * g * g;

            const float mHat = m / static_cast<float>(1.0f - std::pow(m_beta1, m_timestep)),
                        vHat = v / static_cast<float>(1.0f - std::pow(m_beta2, m_timestep));

            m_biases[weightIndex][neuron] -= m_learningRate * mHat / std::max(std::sqrt(vHat), s_epsilon);
            g = 0.0f;
        }

    ++m_timestep;
}

neural_network::neural_network(
    const std::vector<std::size_t>& layerSizes,
    float learningRate,
    float beta1,
    float beta2
)
    : m_layerSizes{layerSizes},
    m_learningRate{learningRate},
    m_beta1{beta1},
    m_beta2{beta2},
    m_timestep(1)
{
    std::mt19937_64 rng{std::random_device{}()};

    for (std::size_t layer = 1; layer < m_layerSizes.size(); ++layer)
    {
        const std::size_t layerSize = m_layerSizes[layer],
                          prevLayerSize = m_layerSizes[layer - 1];

        const double limit = std::sqrtf(6.0f / static_cast<float>(prevLayerSize));
        std::uniform_real_distribution<float> dist(-limit, limit);

        std::vector<float> weightMatrix(layerSize * prevLayerSize, 0.0f);
        std::ranges::for_each(weightMatrix, [&](float& weightRef){weightRef = dist(rng);});

        m_weights.emplace_back(std::move(weightMatrix));
        m_weightGradients.emplace_back(layerSize * prevLayerSize, 0.0f);
        m_weightGradientsEMA.emplace_back(layerSize * prevLayerSize, 0.0f);
        m_squaredWeightGradientsEMA.emplace_back(layerSize * prevLayerSize, 0.0f);
        m_biases.emplace_back(layerSize, 0.0f);
        m_biasGradients.emplace_back(layerSize, 0.0f);
        m_biasGradientsEMA.emplace_back(layerSize, 0.0f);
        m_squaredBiasGradientsEMA.emplace_back(layerSize, 0.0f);
    }
}