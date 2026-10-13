#include "rcwa/bands.hpp"

#include "rcwa/solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace rcwa {

namespace {

constexpr Real rankTolerance = Real{1e-8};
constexpr Real metricTolerance = Real{1e-9};
constexpr Real overlapTieTolerance = Real{1e-6};

Matrix selectColumns(const Matrix& matrix, const std::vector<std::size_t>& indices) {
    Matrix result(matrix.rows(), indices.size());
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        for (std::size_t column = 0; column < indices.size(); ++column) {
            result(row, column) = matrix(row, indices[column]);
        }
    }
    return result;
}

void storeColumns(Matrix& target, const std::vector<std::size_t>& indices,
                  const Matrix& source) {
    for (std::size_t row = 0; row < source.rows(); ++row) {
        for (std::size_t column = 0; column < indices.size(); ++column) {
            target(row, indices[column]) = source(row, column);
        }
    }
}

Real columnNormSquared(const Matrix& matrix, std::size_t column) {
    Real norm = 0;
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        norm += std::norm(matrix(row, column));
    }
    return norm;
}

void normalizeColumn(Matrix& matrix, std::size_t column, Real normSquared) {
    const Real norm = std::sqrt(normSquared);
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        matrix(row, column) /= norm;
    }
}

void normalizeColumns(Matrix& matrix) {
    for (std::size_t column = 0; column < matrix.cols(); ++column) {
        const Real norm = columnNormSquared(matrix, column);
        if (!(norm > 0) || !std::isfinite(norm)) {
            throw std::runtime_error("invalid band eigenvector");
        }
        normalizeColumn(matrix, column, norm);
    }
}

bool orthogonalize(Matrix& basis) {
    for (std::size_t column = 0; column < basis.cols(); ++column) {
        const Real original = columnNormSquared(basis, column);
        // Reorthogonalization preserves rank detection near defective roots.
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t previous = 0; previous < column; ++previous) {
                Complex overlap{};
                for (std::size_t row = 0; row < basis.rows(); ++row) {
                    overlap += std::conj(basis(row, previous)) * basis(row, column);
                }
                for (std::size_t row = 0; row < basis.rows(); ++row) {
                    basis(row, column) -= basis(row, previous) * overlap;
                }
            }
        }
        const Real norm = columnNormSquared(basis, column);
        if (!(original > 0) || norm < rankTolerance * rankTolerance * original ||
            !std::isfinite(norm)) {
            return false;
        }
        normalizeColumn(basis, column, norm);
    }
    return true;
}

std::vector<Complex> physicalWavevectors(const ModeSolution& solution, Real k0) {
    std::vector<Complex> result(solution.effectiveIndices.size());
    std::transform(solution.effectiveIndices.begin(), solution.effectiveIndices.end(),
                   result.begin(), [k0](Complex index) { return index * k0; });
    return result;
}

Real phaseDistance(Complex difference, Real period) {
    difference *= period;
    return std::abs(Complex{std::remainder(difference.real(), twoPi), difference.imag()});
}

struct ModeCluster {
    std::vector<std::size_t> indices;
    Matrix basis;
    bool fullRank{};
};

struct ModeClusters {
    std::vector<ModeCluster> groups;
    std::vector<std::size_t> byMode;
};

ModeClusters clusterModes(const std::vector<Complex>& kz, const std::vector<bool>& finite,
                         const Matrix& vectors, Real period, Real tolerance) {
    const auto count = kz.size();
    std::vector<std::size_t> parent(count);
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](std::size_t index) {
        while (parent[index] != index) {
            parent[index] = parent[parent[index]];
            index = parent[index];
        }
        return index;
    };
    for (std::size_t i = 0; i < count; ++i) {
        if (!finite[i]) {
            continue;
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (finite[j] && phaseDistance(kz[i] - kz[j], period) <= tolerance) {
                parent[root(i)] = root(j);
            }
        }
    }
    ModeClusters result;
    result.byMode.resize(count);
    std::vector<std::size_t> groupIndex(count, count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto representative = root(i);
        if (groupIndex[representative] == count) {
            groupIndex[representative] = result.groups.size();
            result.groups.emplace_back();
        }
        result.byMode[i] = groupIndex[representative];
        result.groups[result.byMode[i]].indices.push_back(i);
    }
    for (auto& group : result.groups) {
        group.basis = selectColumns(vectors, group.indices);
        group.fullRank = finite[group.indices.front()] && orthogonalize(group.basis);
    }
    return result;
}

Matrix clusterProjections(const ModeClusters& clusters, const Matrix& vectors) {
    Matrix bases(vectors.rows(), clusters.byMode.size());
    std::size_t offset = 0;
    for (const auto& group : clusters.groups) {
        if (group.fullRank) {
            bases.setBlock(0, offset, group.basis);
        }
        offset += group.basis.cols();
    }
    // One BLAS product avoids quartic work for large degenerate subspaces.
    const Matrix overlaps = adjoint(bases) * vectors;
    Matrix scores(clusters.groups.size(), vectors.cols());
    offset = 0;
    for (std::size_t group = 0; group < clusters.groups.size(); ++group) {
        const auto size = clusters.groups[group].basis.cols();
        for (std::size_t column = 0; column < vectors.cols(); ++column) {
            Real sum = 0;
            for (std::size_t row = 0; row < size; ++row) {
                sum += std::norm(overlaps(offset + row, column));
            }
            scores(group, column) = std::clamp(sum, Real{0}, Real{1});
        }
        offset += size;
    }
    return scores;
}

// Fix the initial gauge independently of LAPACK's arbitrary degenerate basis.
Matrix canonicalFrame(const Matrix& basis) {
    Matrix coefficients(basis.cols(), basis.cols());
    std::vector<Complex> candidate(basis.cols()), selected(basis.cols());
    for (std::size_t column = 0; column < basis.cols(); ++column) {
        Real bestNorm = -1;
        for (std::size_t axis = 0; axis < basis.rows(); ++axis) {
            for (std::size_t row = 0; row < basis.cols(); ++row) {
                candidate[row] = std::conj(basis(axis, row));
            }
            for (std::size_t previous = 0; previous < column; ++previous) {
                Complex overlap{};
                for (std::size_t row = 0; row < basis.cols(); ++row) {
                    overlap += std::conj(coefficients(row, previous)) * candidate[row];
                }
                for (std::size_t row = 0; row < basis.cols(); ++row) {
                    candidate[row] -= coefficients(row, previous) * overlap;
                }
            }
            Real norm = 0;
            for (const Complex value : candidate) {
                norm += std::norm(value);
            }
            if (norm > bestNorm) {
                bestNorm = norm;
                selected.swap(candidate);
            }
        }
        const Real norm = std::sqrt(bestNorm);
        for (std::size_t row = 0; row < basis.cols(); ++row) {
            coefficients(row, column) = selected[row] / norm;
        }
    }
    return basis * coefficients;
}

// Hungarian assignment workspace, reused for every augmenting path.
class AssignmentWorkspace {
public:
    explicit AssignmentWorkspace(const Matrix& cost)
        : mCost(cost), mRowPotential(cost.rows() + 1), mColumnPotential(cost.rows() + 1),
          mRowForColumn(cost.rows() + 1), mPredecessor(cost.rows() + 1),
          mDistance(cost.rows() + 1), mVisited(cost.rows() + 1) {}

    std::vector<std::size_t> solve() {
        for (std::size_t row = 1; row <= mCost.rows(); ++row) {
            augment(row);
        }
        std::vector<std::size_t> assignment(mCost.rows());
        for (std::size_t column = 1; column <= mCost.cols(); ++column) {
            assignment[mRowForColumn[column] - 1] = column - 1;
        }
        return assignment;
    }

private:
    void augment(std::size_t row) {
        mRowForColumn[0] = row;
        std::fill(mDistance.begin(), mDistance.end(), std::numeric_limits<Real>::infinity());
        std::fill(mVisited.begin(), mVisited.end(), false);
        std::size_t column = 0;
        do {
            mVisited[column] = true;
            const auto currentRow = mRowForColumn[column];
            Real delta = std::numeric_limits<Real>::infinity();
            std::size_t nextColumn = 0;
            for (std::size_t next = 1; next <= mCost.cols(); ++next) {
                if (mVisited[next]) {
                    continue;
                }
                const Real reducedCost = mCost(currentRow - 1, next - 1).real() -
                    mRowPotential[currentRow] - mColumnPotential[next];
                if (reducedCost < mDistance[next]) {
                    mDistance[next] = reducedCost;
                    mPredecessor[next] = column;
                }
                if (mDistance[next] < delta) {
                    delta = mDistance[next];
                    nextColumn = next;
                }
            }
            for (std::size_t next = 0; next <= mCost.cols(); ++next) {
                if (mVisited[next]) {
                    mRowPotential[mRowForColumn[next]] += delta;
                    mColumnPotential[next] -= delta;
                } else {
                    mDistance[next] -= delta;
                }
            }
            column = nextColumn;
        } while (mRowForColumn[column] != 0);
        do {
            const auto previous = mPredecessor[column];
            mRowForColumn[column] = mRowForColumn[previous];
            column = previous;
        } while (column != 0);
    }

    const Matrix& mCost;
    std::vector<Real> mRowPotential, mColumnPotential;
    std::vector<std::size_t> mRowForColumn, mPredecessor;
    std::vector<Real> mDistance;
    std::vector<bool> mVisited;
};

std::vector<std::size_t> initialBandOrder(const std::vector<Complex>& kz,
                                        const std::vector<bool>& finite) {
    std::vector<std::size_t> order(kz.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        if (finite[a] != finite[b]) {
            return bool(finite[a]);
        }
        if (!finite[a]) {
            return false;
        }
        return kz[a].real() == kz[b].real() ? kz[a].imag() < kz[b].imag() :
            kz[a].real() < kz[b].real();
    });
    return order;
}

struct BandMatch {
    std::vector<std::size_t> order;
    Matrix scores;
};

BandMatch matchBands(const ModeSolution& solution, const std::vector<Complex>& kz,
                    const Matrix& vectors, const ModeClusters& clusters,
                    const BandFrame& previous, Real tolerance) {
    const auto count = kz.size();
    if (previous.kz.size() != count || previous.transportVectors.rows() != vectors.rows() ||
        std::abs(previous.periodZUm - solution.periodZUm) > 1e-12 * solution.periodZUm) {
        throw std::invalid_argument("band tracking requires the same modal basis and cell height");
    }
    const auto oldClusters = clusterModes(previous.kz, previous.finite,
        previous.transportVectors, solution.periodZUm, tolerance);
    BandMatch result;
    result.scores = clusterProjections(clusters, previous.transportVectors);
    const Matrix oldScores = clusterProjections(oldClusters, vectors);
    Matrix cost(count, count);
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = 0; j < count; ++j) {
            if (!previous.finite[i] || !solution.finite[j]) {
                cost(i, j) = previous.finite[i] == solution.finite[j] ? 2 : 100;
                continue;
            }
            const auto oldGroup = oldClusters.byMode[i];
            const auto newGroup = clusters.byMode[j];
            const Real overlap = oldClusters.groups[oldGroup].fullRank &&
                    clusters.groups[newGroup].fullRank ?
                Real{.5} * (result.scores(newGroup, i).real() + oldScores(oldGroup, j).real()) : 0;
            const Real distance = phaseDistance(kz[j] - previous.kz[i], solution.periodZUm);
            cost(i, j) = 1 - overlap + overlapTieTolerance * distance / (1 + distance);
        }
    }
    result.order = minimumCostAssignment(cost);
    return result;
}

BandFrame initializeBandFrame(const ModeSolution& solution, const std::vector<Complex>& kz,
                              const Matrix& vectors, const ModeClusters& clusters,
                              std::vector<std::size_t> order) {
    const auto count = kz.size();
    BandFrame result;
    result.periodZUm = solution.periodZUm;
    result.wavelengthUm = solution.wavelengthUm;
    result.modeIndices = std::move(order);
    result.transportVectors = selectColumns(vectors, result.modeIndices);
    result.kz.resize(count);
    result.residuals.resize(count);
    result.overlaps.assign(count, 1);
    result.resolved.resize(count);
    result.finite.resize(count);
    result.clusterIds.resize(count);
    result.clusterSizes.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto mode = result.modeIndices[i];
        const auto& group = clusters.groups[clusters.byMode[mode]];
        result.kz[i] = kz[mode];
        result.finite[i] = solution.finite[mode];
        result.resolved[i] = group.fullRank;
        result.residuals[i] = solution.residuals.empty() ? 0 : solution.residuals[mode];
        result.clusterSizes[i] = group.indices.size();
    }
    return result;
}

void updateBandContinuity(BandFrame& result, const BandFrame& previous,
                          const ModeClusters& clusters, const Matrix& scores,
                          const BandTrackingOptions& options) {
    for (std::size_t i = 0; i < result.kz.size(); ++i) {
        if (!result.finite[i] || !previous.finite[i]) {
            result.overlaps[i] = 0;
            result.resolved[i] = false;
            continue;
        }
        const auto group = clusters.byMode[result.modeIndices[i]];
        result.overlaps[i] = scores(group, i).real();
        result.resolved[i] = result.resolved[i] && previous.resolved[i] &&
            result.overlaps[i] >= options.minimumOverlap;
        if (options.unwrap) {
            result.kz[i] += twoPi / result.periodZUm * std::round(
                (previous.kz[i].real() - result.kz[i].real()) * result.periodZUm / twoPi);
        }
        // Nearly tied projections onto distinct clusters require denser sampling.
        Real alternative = 0;
        for (std::size_t other = 0; other < clusters.groups.size(); ++other) {
            if (other != group) {
                alternative = std::max(alternative, scores(other, i).real());
            }
        }
        if (alternative > result.overlaps[i] - overlapTieTolerance) {
            result.resolved[i] = false;
        }
    }
}

void transportBandSubspaces(BandFrame& result, const ModeClusters& clusters,
                            const BandFrame* previous) {
    // Build ordered labels once instead of scanning every mode for each cluster.
    std::vector<std::vector<std::size_t>> labels(clusters.groups.size());
    for (std::size_t group = 0; group < labels.size(); ++group) {
        labels[group].reserve(clusters.groups[group].indices.size());
    }
    for (std::size_t i = 0; i < result.modeIndices.size(); ++i) {
        labels[clusters.byMode[result.modeIndices[i]]].push_back(i);
    }
    for (std::size_t group = 0; group < clusters.groups.size(); ++group) {
        const auto& indices = labels[group];
        const auto& cluster = clusters.groups[group];
        for (const auto index : indices) {
            result.clusterIds[index] = static_cast<int>(indices.front());
        }
        if (!cluster.fullRank) {
            continue;
        }
        Matrix frame;
        if (previous) {
            frame = cluster.basis * (adjoint(cluster.basis) *
                selectColumns(previous->transportVectors, indices));
            if (!orthogonalize(frame)) {
                for (const auto index : indices) {
                    result.resolved[index] = false;
                }
                frame = canonicalFrame(cluster.basis);
            }
        } else {
            frame = canonicalFrame(cluster.basis);
        }
        storeColumns(result.transportVectors, indices, frame);
    }
}

struct DerivativeEstimate {
    Matrix value;
    Matrix error;
    Matrix smoothness;
};

struct PencilDerivative {
    DerivativeEstimate a;
    DerivativeEstimate b;
};

using ModalDerivatives = std::array<DerivativeEstimate, 3>;

DerivativeEstimate estimateDerivative(const Matrix& center, const Matrix& minus,
                                      const Matrix& plus, const Matrix& halfMinus,
                                      const Matrix& halfPlus, Real step) {
    DerivativeEstimate result{Matrix(center.rows(), center.cols()),
        Matrix(center.rows(), center.cols()), Matrix(center.rows(), center.cols())};
    const Complex coarseScale{1 / (2 * step)}, fineScale{1 / step};
    const Complex third{Real{1} / 3};
    for (std::size_t i = 0; i < center.size(); ++i) {
        const Complex coarse = coarseScale * (plus.data()[i] - minus.data()[i]);
        const Complex fine = fineScale * (halfPlus.data()[i] - halfMinus.data()[i]);
        result.value.data()[i] = third * (Real{4} * fine - coarse);
        result.error.data()[i] = third * (fine - coarse);
        // Opposite one-sided slopes expose material-table kinks that symmetric
        // step halving alone can average into a false derivative.
        result.smoothness.data()[i] = coarseScale * (-Real{6} * center.data()[i] +
            Real{4} * (halfPlus.data()[i] + halfMinus.data()[i]) - plus.data()[i] - minus.data()[i]);
    }
    return result;
}

std::array<PencilDerivative, 3> differentiatePencil(const SolverState& state, Vec2 period,
                                                  Complex bx, Complex by,
                                                  const ModeSolution& center, Real step) {
    const Real k0 = twoPi / state.wavelengthUm;
    const std::array<Real, 4> offsets{-step, step, -step / 2, step / 2};
    std::array<PencilDerivative, 3> result;
    for (std::size_t axis = 0; axis < result.size(); ++axis) {
        std::array<std::pair<Matrix, Matrix>, 4> samples;
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            SolverState shifted = state;
            Complex x = bx, y = by;
            // Transverse perturbations generally break a requested mirror.
            shifted.computation.symmetry.xUm.reset();
            shifted.computation.symmetry.yUm.reset();
            if (axis == 0) {
                shifted.wavelengthUm = twoPi / (k0 + offsets[i]);
            } else if (axis == 1) {
                x += offsets[i] * period.x / twoPi;
            } else {
                y += offsets[i] * period.y / twoPi;
            }
            samples[i] = cellBlochPencil(shifted, period, x, y, &center.stack.media.front());
        }
        result[axis].a = estimateDerivative(center.pencilA, samples[0].first,
            samples[1].first, samples[2].first, samples[3].first, step);
        result[axis].b = estimateDerivative(center.pencilB, samples[0].second,
            samples[1].second, samples[2].second, samples[3].second, step);
    }
    return result;
}

Real squaredNorm(const Matrix& matrix) {
    Real result = 0;
    for (const Complex value : matrix.data()) {
        result += std::norm(value);
    }
    return result;
}

std::optional<ModalDerivatives> restrictDerivatives(const ModeSolution& center,
    const ModeCluster& group, const std::array<PencilDerivative, 3>& pencil) {
    const Complex multiplier = center.multipliers[group.indices.front()];
    if (!group.fullRank || !isFinite(multiplier) || std::abs(multiplier) == 0) {
        return std::nullopt;
    }
    const Matrix right = selectColumns(center.portModes, group.indices);
    const Matrix left = adjoint(selectColumns(center.leftPortModes, group.indices));
    const Matrix weightedRight = center.pencilB * right;
    const Matrix metric = left * weightedRight;
    // A scalar metric has rcond=1 even near left/right eigenvector decoupling.
    if (maxAbs(metric) < metricTolerance * std::sqrt(squaredNorm(left) * squaredNorm(weightedRight))) {
        return std::nullopt;
    }
    const Complex scale = Complex{1} / (iu * center.periodZUm * multiplier);
    const auto project = [&](const Matrix& a, const Matrix& b, Matrix& output) {
        const auto solved = trySolveLinearWellConditioned(
            metric, left * (a - multiplier * b) * right, metricTolerance);
        if (!solved) {
            return false;
        }
        output = scale * (*solved);
        return true;
    };
    ModalDerivatives result;
    for (std::size_t axis = 0; axis < result.size(); ++axis) {
        const auto& [a, b] = pencil[axis];
        auto& derivative = result[axis];
        if (!project(a.value, b.value, derivative.value) ||
            !project(a.error, b.error, derivative.error) ||
            !project(a.smoothness, b.smoothness, derivative.smoothness)) {
            return std::nullopt;
        }
    }
    return result;
}

Real maximumRowSum(const Matrix& matrix) {
    Real result = 0;
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        Real sum = 0;
        for (std::size_t column = 0; column < matrix.cols(); ++column) {
            sum += std::abs(matrix(row, column));
        }
        result = std::max(result, sum);
    }
    return result;
}

struct VelocityBasis {
    Matrix vectors;
    std::array<Matrix, 3> derivatives;
    std::array<Real, 3> axisErrors{};
    Real offDiagonal{};
    Real derivativeScale{1};
    Real error{};
};

std::optional<VelocityBasis> resolveVelocityBasis(const Matrix& vectors,
                                                 const ModalDerivatives& derivatives) {
    Matrix rotation = Matrix::identity(vectors.cols());
    // A vector gradient at degeneracy requires shared eigenvectors for all axes.
    if (vectors.cols() > 1) {
        rotation = eig(derivatives[0].value + Real{1.4142135623730951} * derivatives[1].value +
            Real{1.7320508075688772} * derivatives[2].value).vectors;
    }
    const auto inverseRotation = trySolveLinearWellConditioned(
        rotation, Matrix::identity(vectors.cols()), rankTolerance);
    if (!inverseRotation) {
        return std::nullopt;
    }
    VelocityBasis result;
    result.vectors = vectors * rotation;
    normalizeColumns(result.vectors);
    for (std::size_t axis = 0; axis < derivatives.size(); ++axis) {
        const auto& derivative = derivatives[axis];
        result.derivatives[axis] = (*inverseRotation) * derivative.value * rotation;
        result.axisErrors[axis] = std::max(
            maximumRowSum((*inverseRotation) * derivative.error * rotation),
            maximumRowSum((*inverseRotation) * derivative.smoothness * rotation));
        result.derivativeScale = std::max(result.derivativeScale, maxAbs(result.derivatives[axis]));
        result.error = std::max(result.error, result.axisErrors[axis]);
        const auto& diagonal = result.derivatives[axis];
        for (std::size_t row = 0; row < diagonal.rows(); ++row) {
            for (std::size_t column = 0; column < diagonal.cols(); ++column) {
                if (row != column) {
                    result.offDiagonal = std::max(result.offDiagonal, std::abs(diagonal(row, column)));
                }
            }
        }
    }
    return result;
}

std::vector<std::size_t> matchVelocityModes(const Matrix& original, const Matrix& rotated) {
    Matrix cost = adjoint(original) * rotated;
    for (auto& overlap : cost.data()) overlap = 1 - std::norm(overlap);
    return minimumCostAssignment(cost);
}

GroupVelocityResult initializeGroupVelocity(const ModeSolution& center) {
    const auto count = center.effectiveIndices.size();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    GroupVelocityResult result;
    result.dispersionVelocityOverC = Matrix(count, 3, Complex{nan, nan});
    result.groupVelocityOverC = Matrix(count, 3, Complex{nan, 0});
    result.kzDerivatives = Matrix(count, 3, Complex{nan, nan});
    result.modeVectors = center.tangentialModes;
    result.estimatedError.assign(count, nan);
    result.derivativeValid.assign(count, false);
    result.propagating.assign(count, false);
    result.status.assign(count, "unresolved_root");
    return result;
}

Real relativeVelocityError(const std::array<Complex, 3>& velocity, Complex frequencySlope,
                           const std::array<Real, 3>& axisErrors) {
    // Propagate frequency uncertainty through the quotient. This estimates step
    // convergence, not RCWA truncation or QZ conditioning errors.
    const Real denominator = std::abs(frequencySlope) - axisErrors[0];
    const Real error = std::max({
        (axisErrors[1] + std::abs(velocity[0]) * axisErrors[0]) / denominator,
        (axisErrors[2] + std::abs(velocity[1]) * axisErrors[0]) / denominator,
        std::abs(velocity[2]) * axisErrors[0] / denominator});
    return error / std::max({Real{1}, std::abs(velocity[0]), std::abs(velocity[1]), std::abs(velocity[2])});
}

void storeModeVelocity(GroupVelocityResult& result, std::size_t mode, std::size_t column,
                       const VelocityBasis& basis, Complex kz, Real k0,
                       bool realBloch, Real tolerance) {
    for (std::size_t row = 0; row < basis.vectors.rows(); ++row) {
        result.modeVectors(row, mode) = basis.vectors(row, column);
    }
    const Complex dw = basis.derivatives[0](column, column);
    const Complex dx = basis.derivatives[1](column, column);
    const Complex dy = basis.derivatives[2](column, column);
    if (basis.error > tolerance * basis.derivativeScale ||
        !isFinite(dw) || !isFinite(dx) || !isFinite(dy)) {
        result.status[mode] = "derivative_not_converged";
        return;
    }
    if (std::abs(dw) < std::max(Real{1e-10}, Real{10} * basis.error)) {
        result.status[mode] = "singular_frequency_derivative";
        return;
    }
    const std::array<Complex, 3> velocity{-dx / dw, -dy / dw, Complex{1} / dw};
    result.estimatedError[mode] = relativeVelocityError(velocity, dw, basis.axisErrors);
    if (!std::isfinite(result.estimatedError[mode]) || result.estimatedError[mode] > tolerance) {
        result.status[mode] = "derivative_not_converged";
        return;
    }
    result.derivativeValid[mode] = true;
    result.kzDerivatives(mode, 0) = dw;
    result.kzDerivatives(mode, 1) = dx;
    result.kzDerivatives(mode, 2) = dy;
    bool propagating = realBloch && std::abs(kz.imag()) < tolerance * std::max(k0, std::abs(kz));
    for (const Complex value : velocity) {
        propagating = propagating && isFinite(value) &&
            std::abs(value.imag()) < tolerance * std::max(Real{1}, std::abs(value));
    }
    result.propagating[mode] = propagating;
    result.status[mode] = propagating ? "ok" : "complex_dispersion";
    for (std::size_t axis = 0; axis < velocity.size(); ++axis) {
        result.dispersionVelocityOverC(mode, axis) = velocity[axis];
        if (propagating) {
            result.groupVelocityOverC(mode, axis) = velocity[axis].real();
        }
    }
}

} // namespace

std::vector<std::size_t> minimumCostAssignment(const Matrix& cost) {
    if (cost.rows() != cost.cols()) {
        throw std::invalid_argument("assignment requires square costs");
    }
    for (const Complex value : cost.data()) {
        if (!isFinite(value) || value.imag() != 0) {
            throw std::invalid_argument("assignment costs must be finite real values");
        }
    }
    return AssignmentWorkspace(cost).solve();
}

BandFrame trackBandFrame(const ModeSolution& solution, const BandTrackingOptions& options,
                         const BandFrame* previous) {
    requirePositive(options.degeneracyTolerance, "degeneracy tolerance");
    if (!std::isfinite(options.minimumOverlap) || options.minimumOverlap < 0 || options.minimumOverlap > 1) {
        throw std::invalid_argument("minimum overlap must be in [0,1]");
    }
    const auto count = solution.effectiveIndices.size();
    if (solution.tangentialModes.cols() != count || solution.finite.size() != count) {
        throw std::invalid_argument("inconsistent band frame");
    }
    requirePositive(solution.periodZUm, "band cell height");
    const auto kz = physicalWavevectors(solution, twoPi / solution.wavelengthUm);
    Matrix vectors = solution.tangentialModes;
    normalizeColumns(vectors);
    const auto clusters = clusterModes(kz, solution.finite, vectors,
        solution.periodZUm, options.degeneracyTolerance);
    const auto* reference = options.track ? previous : nullptr;
    auto match = reference ? matchBands(solution, kz, vectors, clusters, *reference, options.degeneracyTolerance) :
        BandMatch{initialBandOrder(kz, solution.finite), {}};
    auto result = initializeBandFrame(solution, kz, vectors, clusters, std::move(match.order));
    if (reference) {
        updateBandContinuity(result, *reference, clusters, match.scores, options);
    }
    transportBandSubspaces(result, clusters, reference);
    return result;
}

GroupVelocityResult cellGroupVelocity(const SolverState& state, Vec2 period, Complex bx, Complex by,
                                      const ModeSolution& center, const GroupVelocityOptions& options) {
    const ComputationScope scope(state.computation);
    requirePositive(options.relativeStep, "derivative step");
    requirePositive(options.tolerance, "derivative tolerance");
    if (options.relativeStep >= Real{.1}) {
        throw std::invalid_argument("derivative step must be less than 0.1");
    }
    if (center.leftPortModes.empty()) {
        throw std::invalid_argument("group velocity requires left QZ vectors");
    }
    auto result = initializeGroupVelocity(center);
    if (std::none_of(center.finite.begin(), center.finite.end(), [](bool finite) { return finite; })) {
        return result;
    }
    const Real k0 = twoPi / state.wavelengthUm;
    const auto pencil = differentiatePencil(state, period, bx, by, center, options.relativeStep * k0);
    const auto kz = physicalWavevectors(center, k0);
    const auto clusters = clusterModes(kz, center.finite, center.tangentialModes,
        center.periodZUm, Real{2048} * std::numeric_limits<Real>::epsilon());
    for (const auto& group : clusters.groups) {
        if (!center.finite[group.indices.front()]) {
            continue;
        }
        for (const auto index : group.indices) {
            result.status[index] = "defective_or_ill_conditioned";
        }
        const auto derivatives = restrictDerivatives(center, group, pencil);
        if (!derivatives) {
            continue;
        }
        const Matrix original = selectColumns(center.tangentialModes, group.indices);
        const auto basis = resolveVelocityBasis(original, *derivatives);
        if (!basis) {
            continue;
        }
        if (basis->offDiagonal > options.tolerance * basis->derivativeScale) {
            for (const auto index : group.indices) {
                result.status[index] = "direction_dependent_degeneracy";
            }
            continue;
        }
        const auto assignment = matchVelocityModes(original, basis->vectors);
        for (std::size_t row = 0; row < group.indices.size(); ++row) {
            const auto index = group.indices[row];
            storeModeVelocity(result, index, assignment[row], *basis, kz[index], k0,
                bx.imag() == 0 && by.imag() == 0, options.tolerance);
        }
    }
    return result;
}


ReciprocalPath reciprocalPath(const std::vector<std::vector<Real>>& vertices,
    int pointsPerSegment, const std::vector<std::vector<Real>>& reciprocalVectors) {
    if (vertices.size()<2 || pointsPerSegment<1)
        throw std::invalid_argument("band path needs >=2 vertices and positive segment steps");
    const auto dimension=vertices.front().size();
    if (dimension<1 || dimension>3)
        throw std::invalid_argument("band path dimension must be 1, 2 or 3");
    for (const auto& vertex:vertices) {
        if (vertex.size()!=dimension) throw std::invalid_argument("inconsistent band path dimension");
        for (Real value:vertex) requireFinite(value,"band path coordinate");
    }
    if (!reciprocalVectors.empty()) {
        if (reciprocalVectors.size()!=dimension)
            throw std::invalid_argument("reciprocal basis dimension must match the path");
        for (const auto& row:reciprocalVectors) {
            if (row.size()!=dimension) throw std::invalid_argument("reciprocal basis must be square");
            for (Real value:row) requireFinite(value,"reciprocal basis");
        }
    }
    const auto intervals=checkedProduct(vertices.size()-1,std::size_t(pointsPerSegment),"band path");
    if (intervals==std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("band path size overflow");
    ReciprocalPath out;
    out.dimension=dimension;
    out.points.reserve(checkedProduct(intervals+1,dimension,"band path coordinates"));
    out.distance.reserve(intervals+1);
    out.vertexIndices.reserve(vertices.size());
    Real distance=0;
    for (std::size_t segment=0;segment+1<vertices.size();++segment) {
        const auto& a=vertices[segment];
        const auto& b=vertices[segment+1];
        if (a==b) throw std::invalid_argument("consecutive path vertices must differ");
        Real length=0;
        for (std::size_t axis=0;axis<dimension;++axis) {
            Real delta=b[axis]-a[axis];
            if (!reciprocalVectors.empty()) {
                delta=0;
                for (std::size_t j=0;j<dimension;++j)
                    delta+=(b[j]-a[j])*reciprocalVectors[j][axis];
            }
            length=std::hypot(length,delta);
        }
        requirePositive(length,"band path segment length");
        out.vertexIndices.push_back(out.distance.size());
        for (int step=0;step<pointsPerSegment;++step) {
            const Real t=Real(step)/pointsPerSegment;
            for (std::size_t axis=0;axis<dimension;++axis)
                out.points.push_back((1-t)*a[axis]+t*b[axis]);
            out.distance.push_back(distance+t*length);
        }
        distance+=length;
        requireFinite(distance,"band path length");
    }
    out.vertexIndices.push_back(out.distance.size());
    out.points.insert(out.points.end(),vertices.back().begin(),vertices.back().end());
    out.distance.push_back(distance);
    return out;
}

ResonanceBandResult resonanceBands(const ResonanceProblem& problem,
    const std::vector<Vec2>& vertices, int pointsPerSegment,
    const std::vector<Complex>& seeds, const ResonanceBandOptions& options) {
    validateRootOptions(options.root);
    if (vertices.size()<2 || pointsPerSegment<1 || pointsPerSegment>10000 || seeds.empty())
        throw std::invalid_argument("resonance bands require >=2 vertices, 1..10000 segment steps and seeds");
    if (!std::isfinite(options.minimumOverlap) || options.minimumOverlap<0 || options.minimumOverlap>1 ||
        !std::isfinite(options.duplicateTolerance) || options.duplicateTolerance<=0)
        throw std::invalid_argument("invalid resonance band overlap or duplicate tolerance");
    if (options.searchRange) {
        const auto& range=*options.searchRange;
        if (!std::isfinite(range[0]) || !std::isfinite(range[1]) || range[0]<=0 || range[0]>=range[1])
            throw std::invalid_argument("resonance search range needs 0 < minimum < maximum");
    }
    const auto inRange=[&](Complex k) {
        return !options.searchRange || (k.real()>=(*options.searchRange)[0] &&
                                        k.real()<=(*options.searchRange)[1]);
    };
    for (auto seed:seeds) {
        requireFinite(seed,"resonance band seed");
        if (seed.real()<=0) throw std::invalid_argument("resonance band seeds require positive real k0");
        if (!inRange(seed)) throw std::invalid_argument("resonance band seed outside search range");
        if (options.root.bounds) {
            const auto& b=*options.root.bounds;
            if (seed.real()<b[0] || seed.real()>b[1] || seed.imag()<b[2] || seed.imag()>b[3])
                throw std::invalid_argument("resonance band seed outside bounds");
        }
    }
    const auto period=problem.period();
    std::vector<std::vector<Real>> coordinates;
    coordinates.reserve(vertices.size());
    for (const auto v:vertices) coordinates.push_back({v.x,v.y});
    auto path=reciprocalPath(coordinates,pointsPerSegment,{{twoPi/period.x,0},{0,twoPi/period.y}});
    const auto points=path.distance.size();
    if (options.seedPoint>=points) throw std::invalid_argument("seed point outside sampled path");
    const auto bands=seeds.size(),size=checkedProduct(points,bands,"resonance bands");
    ResonanceBandResult out;
    out.bandCount=seeds.size();
    out.blochVectors.reserve(points);
    for (std::size_t i=0;i<points;++i) out.blochVectors.push_back({path.points[2*i],path.points[2*i+1]});
    out.distance=std::move(path.distance);
    out.vertexIndices=std::move(path.vertexIndices);
    const Real nan=std::numeric_limits<Real>::quiet_NaN();
    out.k0.assign(size,{nan,nan});out.qualityFactors.assign(size,nan);
    out.residuals.assign(size,nan);out.overlaps.assign(size,nan);
    out.resolved.assign(size,false);out.status.assign(size,"missing_root");
    if (options.storeModes) out.modes.resize(size);
    const auto overlap=[](const Matrix& a,const Matrix& b) {
        if (a.rows()!=b.rows()) throw std::logic_error("resonance tracking basis changed");
        Complex value{};
        for (std::size_t r=0;r<a.rows();++r) value+=std::conj(a(r,0))*b(r,0);
        return std::min(Real{1},std::norm(value));
    };
    std::vector<std::optional<ResonanceMode>> anchorModes(bands);
    std::vector<Matrix> anchorVectors(bands);
    for (const int direction:{1,-1}) {
        if (direction<0 && options.seedPoint==0) break;
        std::vector<Complex> last=seeds,older=seeds;
        std::vector<Real> lastDistance(bands,out.distance[options.seedPoint]),olderDistance=lastDistance;
        std::vector<Matrix> previous(bands);
        std::vector<std::optional<ResonanceMode>> previousModes(bands);
        std::vector<bool> active(bands,true);
        if (direction<0) {
            previousModes=anchorModes;
            previous=anchorVectors;
            for (std::size_t band=0;band<bands;++band)
                if (anchorModes[band]) last[band]=older[band]=anchorModes[band]->k0;
        }
        const auto steps=direction>0?out.blochVectors.size()-options.seedPoint:options.seedPoint+1;
        for (std::size_t step=direction>0?0:1;step<steps;++step) {
            const auto point=direction>0?options.seedPoint+step:options.seedPoint-step;
            std::vector<ResonanceMode> candidates;
            std::vector<Matrix> vectors;
            std::vector<Complex> predicted=last;
            for (std::size_t band=0;band<bands;++band)
                if (lastDistance[band]!=olderDistance[band])
                    predicted[band]+=(last[band]-older[band])*
                        ((out.distance[point]-lastDistance[band])/(lastDistance[band]-olderDistance[band]));
            const auto b=out.blochVectors[point];
            std::optional<ResonanceProblem> local;
            try { if (!options.adaptiveReference) local=problem.withBloch({b.x,b.y}); }
            catch (const std::invalid_argument& error) {
                for (std::size_t band=0;band<bands;++band) out.status[point*bands+band]=error.what();
                continue;
            }
            std::vector<std::string> failures(bands);
            for (std::size_t band=0;band<bands;++band) {
                active[band]=active[band] && inRange(predicted[band]);
                if (!active[band]) { out.status[point*bands+band]="outside_search_range";continue; }
                std::vector<Complex> trials{predicted[band],last[band],seeds[band]};
                if (options.adaptiveReference) {
                    trials.resize(1);
                    for (const Real shift:{Real{.0001},Real{-.0001},Real{.0005},Real{-.0005},
                                          Real{.0025},Real{-.0025},Real{.01},Real{-.01}})
                        trials.push_back(predicted[band]+shift*std::max(Real{1},std::abs(predicted[band])));
                    trials.push_back(last[band]);
                }
                for (auto seed:trials) {
                    if (!isFinite(seed) || seed.real()<=0 || !inRange(seed)) continue;
                    if (options.adaptiveReference && !options.root.bounds)
                        seed.imag(std::min(seed.imag(),-Real{1e-5}*seed.real()));
                    if (options.root.bounds) {
                        const auto& bound=*options.root.bounds;
                        if (seed.real()<bound[0] || seed.real()>bound[1] ||
                            seed.imag()<bound[2] || seed.imag()>bound[3]) continue;
                    }
                    try {
                        if (options.adaptiveReference) local=problem.withBloch({b.x,b.y},seed.real());
                        auto found=local->solveModes(seed,options.root,
                            previousModes[band]?&*previousModes[band]:nullptr);
                        if (options.adaptiveReference &&
                            std::abs(found.front().k0-predicted[band])>
                                Real{.025}*std::max(Real{1},std::abs(predicted[band]))) {
                            failures[band]="root_left_search_neighborhood";
                            continue;
                        }
                        std::vector<Matrix> foundVectors;
                        foundVectors.reserve(found.size());
                        for (const auto& mode:found) foundVectors.push_back(mode.trackingVector());
                        if (options.adaptiveReference && !previous[band].empty() &&
                            std::none_of(foundVectors.begin(),foundVectors.end(),[&](const auto& vector) {
                                return overlap(previous[band],vector)>=options.minimumOverlap;
                            })) {
                            failures[band]="low_overlap";
                            continue;
                        }
                        if (!inRange(found.front().k0)) {
                            active[band]=false;
                            out.status[point*bands+band]="outside_search_range";
                            break;
                        }
                        bool duplicate=false;
                        for (const auto& candidate:candidates)
                            if (std::abs(candidate.k0-found.front().k0)<=options.duplicateTolerance*
                                std::max(Real{1},std::abs(candidate.k0))) { duplicate=true;break; }
                        if (duplicate) continue;
                        for (std::size_t i=0;i<found.size();++i) {
                            vectors.push_back(std::move(foundVectors[i]));
                            candidates.push_back(std::move(found[i]));
                        }
                        break;
                    } catch (const std::runtime_error& error) {
                        failures[band]=error.what();
                    } catch (const std::invalid_argument& error) {
                        failures[band]=error.what();
                    }
                }
            }
            const auto count=std::max(bands,candidates.size());
            Matrix costs(count,count);
            for (std::size_t i=0;i<count;++i) for (std::size_t j=0;j<count;++j) {
                if (i>=bands || !active[i]) continue;
                if (j>=candidates.size()) {costs(i,j)=2;continue;}
                const Real distance=std::abs(candidates[j].k0-predicted[i])/std::max(Real{1},std::abs(predicted[i]));
                costs(i,j)=previous[i].empty()?distance/(1+distance):
                    1-overlap(previous[i],vectors[j])+Real{1e-6}*distance/(1+distance);
            }
            const auto assignment=minimumCostAssignment(costs);
            for (std::size_t band=0;band<bands;++band) {
                if (!active[band]) continue;
                const auto index=point*bands+band,j=assignment[band];
                if (j>=candidates.size()) {
                    if (!failures[band].empty()) out.status[index]=failures[band];
                    else out.status[index]="missing_or_duplicate_root";
                    continue;
                }
                const auto& mode=candidates[j];
                const Real score=previous[band].empty()?1:overlap(previous[band],vectors[j]);
                out.k0[index]=mode.k0;out.qualityFactors[index]=mode.qualityFactor;
                out.residuals[index]=mode.residual;out.overlaps[index]=score;
                bool ambiguous=false;
                if (!previous[band].empty()) for (std::size_t other=0;other<candidates.size();++other)
                    if (other!=j && std::abs(score-overlap(previous[band],vectors[other]))<Real{1e-6})
                        ambiguous=true;
                out.resolved[index]=score>=options.minimumOverlap && mode.multiplicity==1 && !ambiguous;
                out.status[index]=mode.multiplicity>1?"degenerate_subspace":
                    (ambiguous?"ambiguous_assignment":(out.resolved[index]?"ok":"low_overlap"));
                if (options.storeModes) out.modes[index]=mode;
                if (score>=options.minimumOverlap || previous[band].empty()) {
                    older[band]=last[band];olderDistance[band]=lastDistance[band];
                    last[band]=mode.k0;lastDistance[band]=out.distance[point];
                    previous[band]=vectors[j];
                    previousModes[band]=mode;
                }
            }
            if (point==options.seedPoint) {
                anchorModes=previousModes;
                anchorVectors=previous;
            }
        }
    }
    return out;
}
} // namespace rcwa
