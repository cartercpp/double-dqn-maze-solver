//
// Created by cartercpp on 12/26/26.
//

#pragma once

#include <vector>
#include <mdspan>
#include <cstddef>

class neural_network
{
public:

    // CONSTRUCTORS

    explicit neural_network(
        const std::vector<std::size_t>& layerSizes,
        float learningRate,
        float beta1,
        float beta2
    );
        //pre(layerSizes.size() >= 3)
        //pre((learningRate > 0.0f) && (learningRate < 1.0f))

    // METHODS

    std::vector<std::vector<float>> forward(const std::vector<float>& input) const;
        //pre(input.size() == m_layerSizes[0])
        //post(output : output.size() == m_layerSizes.size());

    std::vector<float> backward(
        const std::vector<std::vector<float>>& activations,
        std::vector<float> gradient
    );
        //pre(activations.size() == m_layerSizes.size())
        //pre(gradient.size() == m_layerSizes.back())
        //post(output : output.size() == m_layerSizes[0]);

    void update_weights_and_biases();

private:

    static float Relu(float x) noexcept;
    static float ReluDerivative(float x) noexcept;
    static std::vector<float> OuterProduct(const std::vector<float>& lArg, const std::vector<float>& rArg);
    static constexpr float s_epsilon = 1e-8f;

    using Matrix = std::mdspan<const float, std::dextents<std::size_t, 2>>;

    static std::vector<float> MatrixMatrix(Matrix lArg, Matrix rArg);
        //pre(lArg.extent(1) == rArg.extent(0));

    static std::vector<float> MatrixVector(Matrix mat, const std::vector<float>& vec);
        //pre(mat.extent(1) == vec.size());

    static std::vector<float> VectorMatrix(const std::vector<float>& vec, Matrix mat);
        //pre(vec.size() == mat.extent(0));

    std::vector<std::vector<float>> m_weights,
                                    m_biases,
                                    m_weightGradients,
                                    m_weightGradientsEMA,
                                    m_squaredWeightGradientsEMA,
                                    m_biasGradients,
                                    m_biasGradientsEMA,
                                    m_squaredBiasGradientsEMA;
    std::vector<std::size_t> m_layerSizes;
    std::size_t m_timestep;
    float m_learningRate,
          m_beta1,
          m_beta2;
};