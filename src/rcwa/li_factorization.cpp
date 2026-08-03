#include "rcwa/li_factorization.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace rcwa::detail {

namespace {

constexpr Complex one{1.0, 0.0};

std::size_t checkedGridSize(int countX, int countY, std::string_view context) {
    if (countX <= 0 || countY <= 0) {
        throw std::invalid_argument(std::string(context) + " counts must be positive");
    }
    const auto x = static_cast<std::size_t>(countX);
    const auto y = static_cast<std::size_t>(countY);
    if (x > std::numeric_limits<std::size_t>::max() / y) {
        throw std::invalid_argument(std::string(context) + " size exceeds addressable range");
    }
    return x * y;
}

int oddCountForOrder(int order, std::string_view context) {
    if (order < 0 || order > (std::numeric_limits<int>::max() - 1) / 2) {
        throw std::invalid_argument(std::string(context) + " order is outside the supported range");
    }
    return 2 * order + 1;
}

int convolutionCount(int retainedCount, std::string_view context) {
    if (retainedCount <= 0 || retainedCount % 2 == 0 ||
        retainedCount > (std::numeric_limits<int>::max() + std::int64_t{1}) / 2) {
        throw std::invalid_argument(
            std::string(context) + " retained count must be a supported positive odd integer");
    }
    return 2 * retainedCount - 1;
}

void requireSquare(const Matrix& matrix, std::string_view context) {
    if (matrix.empty() || matrix.rows() != matrix.cols()) {
        throw std::invalid_argument(std::string(context) + " must be a non-empty square matrix");
    }
}

Matrix inverseBlock(const Matrix& matrix,
                    std::string_view tensorName,
                    std::string_view blockName) {
    requireSquare(matrix, std::string(tensorName) + " " + std::string(blockName));
    try {
        return inverse(matrix);
    } catch (const std::exception& error) {
        throw std::runtime_error(
            std::string(tensorName) + " " + std::string(blockName) +
            " is singular during Li factorization: " + error.what());
    }
}

Complex pointwisePivotInverse(const Tensor3& tensor,
                              std::size_t pivot,
                              std::string_view tensorName) {
    const Complex pivotValue = tensor(pivot, pivot);
    if (!isFinite(pivotValue) || std::abs(pivotValue) == Real{0}) {
        throw std::runtime_error(
            std::string(tensorName) + " has a singular pointwise Li pivot");
    }
    return one / pivotValue;
}

Complex pointwiseLiMinusComponent(const Tensor3& tensor,
                                  std::size_t pivot,
                                  std::size_t row,
                                  std::size_t column,
                                  Complex pivotInverse) {
    if (row == pivot && column == pivot) {
        return pivotInverse;
    }
    if (row == pivot) {
        return pivotInverse * tensor(row, column);
    }
    if (column == pivot) {
        return tensor(row, column) * pivotInverse;
    }
    return tensor(row, column) -
        tensor(row, pivot) * pivotInverse * tensor(pivot, column);
}

Tensor3 pointwiseLiMinus(const Tensor3& tensor,
                         std::size_t pivot,
                         std::string_view tensorName) {
    const Complex pivotInverse = pointwisePivotInverse(
        tensor, pivot, tensorName);
    Tensor3 transformed;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            transformed(row, column) = pointwiseLiMinusComponent(
                tensor, pivot, row, column, pivotInverse);
        }
    }
    return transformed;
}

LiTensorBlocks liBlockTransform(const LiTensorBlocks& input,
                                std::size_t pivot,
                                bool plus,
                                std::string_view tensorName) {
    LiTensorBlocks output;
    output[pivot][pivot] = inverseBlock(
        input[pivot][pivot], tensorName, "pivot block");

    for (std::size_t column = 0; column < 3; ++column) {
        if (column != pivot) {
            output[pivot][column] =
                output[pivot][pivot] * input[pivot][column];
        }
    }
    for (std::size_t row = 0; row < 3; ++row) {
        if (row != pivot) {
            output[row][pivot] =
                input[row][pivot] * output[pivot][pivot];
        }
    }
    for (std::size_t row = 0; row < 3; ++row) {
        if (row == pivot) {
            continue;
        }
        for (std::size_t column = 0; column < 3; ++column) {
            if (column == pivot) {
                continue;
            }
            const Matrix correction =
                input[row][pivot] * output[pivot][column];
            output[row][column] = plus
                ? input[row][column] + correction
                : input[row][column] - correction;
        }
    }
    return output;
}

std::vector<std::vector<Complex>> centeredFourierWeights(int sampleCount,
                                                          int coefficientCount) {
    if (sampleCount <= 0 || coefficientCount <= 0 || coefficientCount % 2 == 0) {
        throw std::invalid_argument(
            "partial Fourier transform requires positive samples and an odd coefficient count");
    }
    const int half = coefficientCount / 2;
    std::vector<std::vector<Complex>> weights(
        static_cast<std::size_t>(coefficientCount),
        std::vector<Complex>(static_cast<std::size_t>(sampleCount)));
    const Real normalization = Real{1} / static_cast<Real>(sampleCount);
    for (int order = -half; order <= half; ++order) {
        auto& row = weights[static_cast<std::size_t>(order + half)];
        for (int sample = 0; sample < sampleCount; ++sample) {
            const Real coordinate =
                (static_cast<Real>(sample) + Real{0.5}) /
                    static_cast<Real>(sampleCount) -
                Real{0.5};
            row[static_cast<std::size_t>(sample)] =
                normalization *
                std::exp(Complex{0.0, -twoPi * order * coordinate});
        }
    }
    return weights;
}

std::vector<std::size_t> rectangularProjectionIndices(
    int retainedCountX,
    int retainedCountY,
    const HarmonicBasis& basis) {
    const int orderX = retainedCountX / 2;
    const int orderY = retainedCountY / 2;
    std::vector<std::size_t> indices;
    indices.reserve(basis.size());
    for (const HarmonicIndex harmonic : basis.orders) {
        if (std::abs(harmonic.m) > orderX || std::abs(harmonic.n) > orderY) {
            throw std::invalid_argument(
                "requested harmonic lies outside the ordered Li envelope");
        }
        indices.push_back(
            static_cast<std::size_t>(harmonic.n + orderY) *
                static_cast<std::size_t>(retainedCountX) +
            static_cast<std::size_t>(harmonic.m + orderX));
    }
    return indices;
}

Matrix projectRectangularMatrix(const Matrix& rectangular,
                                const std::vector<std::size_t>& indices) {
    Matrix projected(indices.size(), indices.size());
    for (std::size_t row = 0; row < indices.size(); ++row) {
        for (std::size_t column = 0; column < indices.size(); ++column) {
            projected(row, column) = rectangular(indices[row], indices[column]);
        }
    }
    return projected;
}

using FourierBlockCoefficients =
    std::array<std::array<std::vector<Matrix>, 3>, 3>;

FourierBlockCoefficients allocateBlockCoefficients(
    int coefficientCount,
    int blockSize) {
    FourierBlockCoefficients coefficients;
    for (auto& tensorRow : coefficients) {
        for (auto& blocks : tensorRow) {
            blocks.reserve(static_cast<std::size_t>(coefficientCount));
            for (int order = 0; order < coefficientCount; ++order) {
                blocks.emplace_back(
                    static_cast<std::size_t>(blockSize),
                    static_cast<std::size_t>(blockSize));
            }
        }
    }
    return coefficients;
}

void accumulatePartialTransform(FourierBlockCoefficients& coefficients,
                                const LiTensorBlocks& sampled,
                                const std::vector<std::vector<Complex>>& weights,
                                int sampleIndex) {
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            const auto& sampleData = sampled[row][column].data();
            for (std::size_t order = 0; order < weights.size(); ++order) {
                auto& coefficientData = coefficients[row][column][order].data();
                const Complex weight = weights[order][static_cast<std::size_t>(sampleIndex)];
                for (std::size_t index = 0; index < coefficientData.size(); ++index) {
                    coefficientData[index] += weight * sampleData[index];
                }
            }
        }
    }
}

LiTensorBlocks makeBlockToeplitz(
    FourierBlockCoefficients coefficients,
    int retainedCountX,
    int retainedCountY) {
    const auto rectangularSize = checkedGridSize(
        retainedCountX, retainedCountY, "ordered Li rectangular harmonic");
    const int coefficientHalfY = static_cast<int>(
        coefficients[0][0].size() / 2);
    LiTensorBlocks transformed;
    for (std::size_t tensorRow = 0; tensorRow < 3; ++tensorRow) {
        for (std::size_t tensorColumn = 0; tensorColumn < 3; ++tensorColumn) {
            Matrix convolution(rectangularSize, rectangularSize);
            for (int rowY = 0; rowY < retainedCountY; ++rowY) {
                for (int columnY = 0; columnY < retainedCountY; ++columnY) {
                    const int difference = rowY - columnY;
                    convolution.setBlock(
                        static_cast<std::size_t>(rowY) *
                            static_cast<std::size_t>(retainedCountX),
                        static_cast<std::size_t>(columnY) *
                            static_cast<std::size_t>(retainedCountX),
                        coefficients[tensorRow][tensorColumn][
                            static_cast<std::size_t>(difference + coefficientHalfY)]);
                }
            }
            transformed[tensorRow][tensorColumn] = std::move(convolution);
        }
    }
    return transformed;
}

} // namespace

LiFactorization liFactorizeUniform(const Tensor3& tensor,
                                   std::size_t harmonicCount,
                                   std::string_view tensorName) {
    if (harmonicCount == 0) {
        throw std::invalid_argument("uniform Li factorization requires at least one harmonic");
    }
    const Complex zz = tensor(2, 2);
    if (!isFinite(zz) || std::abs(zz) == Real{0}) {
        throw std::runtime_error(
            std::string(tensorName) + " zz block is singular during Li factorization");
    }
    LiFactorization result;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            result.q[row][column] =
                Matrix::scaledIdentity(harmonicCount, tensor(row, column));
        }
    }
    result.zzInverse = Matrix::scaledIdentity(harmonicCount, one / zz);
    return result;
}

LiFactorization liFactorizeDirect(const LiTensorBlocks& direct,
                                  std::string_view tensorName) {
    LiFactorization result;
    result.q = direct;
    result.zzInverse = inverseBlock(
        result.q[2][2], tensorName, "zz block");
    return result;
}

LiFactorization liFactorizeScalarLamellar(const Matrix& direct,
                                          const Matrix& reciprocal,
                                          LiInterfaceAxis normalAxis,
                                          std::string_view tensorName) {
    requireSquare(direct, std::string(tensorName) + " direct convolution");
    requireSquare(reciprocal, std::string(tensorName) + " reciprocal convolution");
    if (direct.rows() != reciprocal.rows()) {
        throw std::invalid_argument(
            std::string(tensorName) + " direct and reciprocal convolutions must have equal size");
    }

    const std::size_t size = direct.rows();
    const Matrix zero(size, size);
    LiFactorization result;
    for (auto& row : result.q) {
        for (Matrix& block : row) {
            block = zero;
        }
    }
    result.q[0][0] = direct;
    result.q[1][1] = direct;
    result.q[2][2] = direct;
    const std::size_t normal = static_cast<std::size_t>(normalAxis);
    result.q[normal][normal] = inverseBlock(
        reciprocal, tensorName, "reciprocal normal block");
    result.zzInverse = inverseBlock(
        result.q[2][2], tensorName, "zz block");
    return result;
}

LiFactorization liFactorizeTensorLamellar(
    LiInterfaceAxis normalAxis,
    const LiConvolutionBuilder& convolution,
    std::string_view tensorName) {
    if (!convolution) {
        throw std::invalid_argument("tensor Li factorization requires a convolution builder");
    }
    const std::size_t pivot = static_cast<std::size_t>(normalAxis);
    LiTensorBlocks afterFourier;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            afterFourier[row][column] = convolution(
                [=](const Tensor3& tensor) {
                    return pointwiseLiMinusComponent(
                        tensor,
                        pivot,
                        row,
                        column,
                        pointwisePivotInverse(tensor, pivot, tensorName));
                });
        }
    }

    LiFactorization result;
    result.q = liBlockTransform(afterFourier, pivot, true, tensorName);
    result.zzInverse = inverseBlock(
        result.q[2][2], tensorName, "zz block");
    return result;
}

LiFactorization liFactorizeTensor2dOrdered(
    const std::vector<Tensor3>& samples,
    int sampleCountX,
    int sampleCountY,
    const HarmonicBasis& basis,
    std::string_view tensorName) {
    const auto expected = checkedGridSize(
        sampleCountX, sampleCountY, "ordered Li sample");
    if (samples.size() != expected) {
        throw std::invalid_argument(
            "ordered Li sample array size must equal sample_count_x * sample_count_y");
    }
    if (basis.orders.empty()) {
        throw std::invalid_argument("ordered Li factorization requires a non-empty harmonic basis");
    }

    const int retainedCountX = oddCountForOrder(basis.orderX, "ordered Li x");
    const int retainedCountY = oddCountForOrder(basis.orderY, "ordered Li y");
    const int coefficientCountX = convolutionCount(retainedCountX, "ordered Li x");
    const int coefficientCountY = convolutionCount(retainedCountY, "ordered Li y");
    const int coefficientHalfX = coefficientCountX / 2;
    const auto xWeights = centeredFourierWeights(sampleCountX, coefficientCountX);
    const auto yWeights = centeredFourierWeights(sampleCountY, coefficientCountY);
    FourierBlockCoefficients yCoefficients = allocateBlockCoefficients(
        coefficientCountY, retainedCountX);
    std::vector<Tensor3> xTransformed(static_cast<std::size_t>(sampleCountX));

    for (int sampleY = 0; sampleY < sampleCountY; ++sampleY) {
        for (int sampleX = 0; sampleX < sampleCountX; ++sampleX) {
            const std::size_t sampleIndex =
                static_cast<std::size_t>(sampleY) *
                    static_cast<std::size_t>(sampleCountX) +
                static_cast<std::size_t>(sampleX);
            xTransformed[static_cast<std::size_t>(sampleX)] =
                pointwiseLiMinus(samples[sampleIndex], 0, tensorName);
        }

        LiTensorBlocks afterXFourier;
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t column = 0; column < 3; ++column) {
                std::vector<Complex> coefficients(
                    static_cast<std::size_t>(coefficientCountX));
                for (int order = -coefficientHalfX;
                     order <= coefficientHalfX;
                     ++order) {
                    Complex coefficient{};
                    const auto& weights = xWeights[
                        static_cast<std::size_t>(order + coefficientHalfX)];
                    for (int sampleX = 0; sampleX < sampleCountX; ++sampleX) {
                        coefficient +=
                            xTransformed[static_cast<std::size_t>(sampleX)](row, column) *
                            weights[static_cast<std::size_t>(sampleX)];
                    }
                    coefficients[static_cast<std::size_t>(order + coefficientHalfX)] =
                        coefficient;
                }
                afterXFourier[row][column] =
                    toeplitzConvMatrix(coefficients, retainedCountX);
            }
        }

        const LiTensorBlocks afterX = liBlockTransform(
            afterXFourier, 0, true, tensorName);
        const LiTensorBlocks beforeY = liBlockTransform(
            afterX, 1, false, tensorName);
        accumulatePartialTransform(
            yCoefficients, beforeY, yWeights, sampleY);
    }

    LiTensorBlocks afterYFourier = makeBlockToeplitz(
        std::move(yCoefficients), retainedCountX, retainedCountY);
    LiTensorBlocks rectangular = liBlockTransform(
        afterYFourier, 1, true, tensorName);
    const auto projection = rectangularProjectionIndices(
        retainedCountX, retainedCountY, basis);

    LiFactorization result;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            result.q[row][column] = projectRectangularMatrix(
                rectangular[row][column], projection);
        }
    }
    result.zzInverse = inverseBlock(
        result.q[2][2], tensorName, "zz block");
    return result;
}

} // namespace rcwa::detail
