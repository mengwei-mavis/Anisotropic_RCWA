#include "rcwa/bands.hpp"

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
    std::vector<Real> norms(matrix.cols());
    for (std::size_t row = 0; row < matrix.rows(); ++row)
        for (std::size_t col = 0; col < matrix.cols(); ++col)
            norms[col] += std::norm(matrix(row, col));
    for (auto& norm : norms) {
        if (!(norm > 0) || !std::isfinite(norm))
            throw std::runtime_error("invalid band eigenvector");
        norm = std::sqrt(norm);
    }
    for (std::size_t row = 0; row < matrix.rows(); ++row)
        for (std::size_t col = 0; col < matrix.cols(); ++col)
            matrix(row, col) /= norms[col];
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

}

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

namespace {

ReciprocalPath slabPath(Vec2 period,const std::vector<std::vector<Real>>& vertices,int steps) {
    return reciprocalPath(vertices,steps,{{twoPi/period.x,0},{0,twoPi/period.y}});
}

// Collect columns as vertical orders appear above cutoff, then return point-major data.
struct SlabColumns {
    GuidedSlabSpectrum& spectrum;
    std::size_t start{};
    std::vector<std::vector<Real>> columns;

    explicit SlabColumns(GuidedSlabSpectrum& result):spectrum(result) {}

    void store(HarmonicIndex h,int order,std::size_t point,std::size_t count,Real k0) {
        if (start+order==columns.size()) {
            columns.emplace_back(count,std::numeric_limits<Real>::quiet_NaN());
            spectrum.indices.push_back({h.m,h.n,order});
        }
        columns[start+order][point]=k0;
    }

    void finish(std::size_t points) {
        spectrum.k0.resize(checkedProduct(points,columns.size(),"guided bands"));
        for (std::size_t c=0;c<columns.size();++c)
            for (std::size_t j=0;j<points;++j) spectrum.k0[j*columns.size()+c]=columns[c][j];
    }
};

}

GuidedSlabResult guidedSlabBands(Vec2 period,Real thickness,Real core,Real top,Real bottom,
    const std::vector<std::vector<Real>>& vertices,int pointsPerSegment,int harmonics,
    Polarization polarization) {
    for (Real v:{period.x,period.y,thickness,core,top,bottom})
        requirePositive(v,"slab period, thickness and refractive indices");
    if (polarization!=Polarization::TE && polarization!=Polarization::TM && polarization!=Polarization::Both)
        throw std::invalid_argument("slab polarization must be TE, TM or Both");
    GuidedSlabResult out;
    out.path=slabPath(period,vertices,pointsPerSegment);
    out.harmonics=makeHarmonicBasisOrders(harmonics,harmonics,
        LatticeTruncation::Parallelogramic,period.x,period.y).orders;
    for (auto pol:{Polarization::TE,Polarization::TM})
        if (polarization==Polarization::Both || polarization==pol)
            out.spectra.push_back({pol,{},{}});
    const Real clad=std::max(top,bottom);
    if (core<=clad) return out;

    const auto points=out.path.distance.size();
    const Real gx=twoPi/period.x,gy=twoPi/period.y;
    const Real limit=std::sqrt((core-clad)*(core+clad))/clad;
    // q is the core longitudinal wave number divided by |k_parallel|.
    const auto interfacePhase=[&](Real index) {
        const Real ratio=index/core;
        const Real offset=std::sqrt((clad-index)*(clad+index))/clad;
        return [ratio,offset](Real q,Real tail,Polarization pol) {
            return std::atan2(std::hypot(offset,ratio*tail),pol==Polarization::TE?q:q*ratio*ratio);
        };
    };
    const auto upper=interfacePhase(top),lower=interfacePhase(bottom);
    std::vector<SlabColumns> bands;
    bands.reserve(out.spectra.size());
    for (auto& spectrum:out.spectra) bands.emplace_back(spectrum);
    for (const auto h:out.harmonics) {
        for (auto& band:bands) band.start=band.columns.size();
        for (std::size_t j=0;j<points;++j) {
            const Real beta=std::hypot(gx*(out.path.points[2*j]+h.m),gy*(out.path.points[2*j+1]+h.n));
            if (beta==0) continue;
            const Real opticalDepth=beta*thickness;
            const Real margin=Real{8}*std::numeric_limits<Real>::epsilon()*opticalDepth*limit;
            for (auto& band:bands) {
                const auto pol=band.spectrum.polarization;
                const auto phase=[&](Real q) {
                    const Real tail=std::sqrt((limit-q)*(limit+q));
                    return opticalDepth*q-upper(q,tail,pol)-lower(q,tail,pol);
                };
                const Real cutoff=phase(limit);
                requireFinite(cutoff,"slab cutoff phase");
                if (cutoff>=Real(std::numeric_limits<int>::max())*pi)
                    throw std::overflow_error("too many slab modes");
                // Each order has a unique root strictly before cutoff.
                Real lo=0;
                for (int order=0;order*pi<cutoff-margin;++order) {
                    Real hi=limit;
                    for (;;) {
                        const Real mid=std::midpoint(lo,hi);
                        if (mid==lo || mid==hi) break;
                        if (phase(mid)<order*pi) lo=mid;
                        else hi=mid;
                    }
                    const Real k=beta*std::hypot(Real{1},hi)/core;
                    band.store(h,order,j,points,k>beta/core && k<beta/clad?k:std::numeric_limits<Real>::quiet_NaN());
                }
            }
        }
    }
    for (auto& band:bands) band.finish(points);
    return out;
}

namespace {
struct Branch {
    std::size_t label;
    Complex k0;
    Complex slope{};
    Real distance{};
    std::optional<ResonanceMode> mode;
    Matrix field;
};

bool inWindow(Complex k, std::array<Real, 2> range, Real depth, Real margin = 0) {
    return k.real() >= range[0] - margin && k.real() <= range[1] + margin &&
           k.imag() >= -depth - margin && k.imag() <= margin;
}

// Continue selected poles. Re-anchor each outgoing square root on the
// local real axis so that an order can open along the path.
PoleSearch continuePoles(const ResonanceProblem& problem,
                         Vec2 b,
                         std::array<Real, 2> range,
                         Real depth,
                         const std::vector<Branch>& branches,
                         const std::vector<Complex>& predictions) {
    PoleSearch result;
    result.status = "seeded";
    result.modes.reserve(branches.size());

    for (std::size_t i = 0; i < branches.size(); ++i) {
        const auto& branch = branches[i];
        const auto predicted = predictions[i];
        if (!inWindow(predicted, range, depth) && !branch.mode) {
            continue;
        }

        // On the first step one solve returns the entire degenerate subspace.
        if (!branch.mode &&
            std::find(predictions.begin(), predictions.begin() + i, predicted) !=
                predictions.begin() + i) {
            continue;
        }

        for (const auto seed : {predicted, branch.k0}) {
            if (seed != branch.k0 && !inWindow(seed, range, depth)) {
                continue;
            }

            ++result.candidates;
            try {
                auto found = problem.withBloch({b.x, b.y}, seed.real()).solveModes(
                    seed, {}, branch.mode ? &*branch.mode : nullptr);
                if (found.empty()) {
                    throw std::runtime_error("resonance solve returned no modes");
                }

                const auto& root = found.front();
                if (!inWindow(root.k0, range, depth, 4 * root.k0Error)) {
                    break;
                }

                const auto duplicate = [&](const ResonanceMode& other) {
                    return std::abs(other.k0 - root.k0) <=
                        4 * (other.k0Error + root.k0Error);
                };
                if (std::none_of(result.modes.begin(), result.modes.end(), duplicate)) {
                    for (auto& mode : found) {
                        result.modes.push_back(std::move(mode));
                    }
                    break;
                }
            } catch (const std::runtime_error& error) {
                if (seed == branch.k0) {
                    result.status = error.what();
                }
            } catch (const std::invalid_argument& error) {
                if (seed == branch.k0) {
                    result.status = error.what();
                }
            }
            if (seed == branch.k0) {
                break;
            }
        }
    }
    return result;
}

struct BandSample {
    std::size_t point;
    std::size_t band;
    Complex k0;
    Real quality;
    Real error;
    Real residual;
    Real overlap;
    std::string qualityStatus;
    std::string status;
    std::optional<ResonanceMode> mode;
};

std::vector<Branch> matchPoles(
    std::size_t point,
    Real distance,
    std::vector<ResonanceMode>& modes,
    const MetasurfaceOptions& options,
    const std::vector<Complex>& predictions,
    std::vector<Branch> previous,
    std::vector<BandSample>& samples,
    std::size_t& bandCount) {
    const bool seeded = !options.seeds.empty();
    const auto n = modes.size();
    const auto old = previous.size();
    if (!n) {
        return seeded ? std::move(previous) : std::vector<Branch>{};
    }

    const auto size = modes.front().matchingSize();
    Matrix fields(size, n);
    Matrix prior(size, old);
    ModeClusters clusters;
    clusters.groups.reserve(n);
    clusters.byMode.reserve(n);

    for (std::size_t j = 0; j < n; ++j) {
        fields.setBlock(0, j, modes[j].trackingVector());
        if (!j || modes[j].k0 != modes[j - 1].k0) {
            clusters.groups.emplace_back();
        }
        clusters.byMode.push_back(clusters.groups.size() - 1);
        clusters.groups.back().indices.push_back(j);
    }

    for (auto& group : clusters.groups) {
        group.basis = selectColumns(fields, group.indices);
        group.fullRank = orthogonalize(group.basis);
    }

    std::vector<std::size_t> incoming(n, old);
    Matrix scores;
    std::size_t scoreRows = 0;
    if (old) {
        for (std::size_t i = 0; i < old; ++i) {
            if (!previous[i].field.empty()) {
                prior.setBlock(0, i, previous[i].field);
            }
        }
        scores = clusterProjections(clusters, prior);
        scoreRows = scores.rows();

        // Dummy columns let a band leave the window without forcing a match.
        Matrix costs(n + old, n + old);
        for (std::size_t i = 0; i < old; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                const Real score = scores(clusters.byMode[j], i).real();
                const Real delta = std::abs(modes[j].k0 - predictions[i]) /
                    std::max(Real{1}, std::abs(predictions[i]));
                const Real tie = delta / (1 + delta);
                costs(i, j) = previous[i].field.empty()
                    ? tie
                    : (score < options.minimumOverlap
                          ? Real{2}
                          : 1 - score + overlapTieTolerance * tie);
            }
            for (std::size_t j = n; j < n + old; ++j) {
                costs(i, j) = Real{1.1};
            }
        }
        const auto assignment = minimumCostAssignment(costs);
        for (std::size_t i = 0; i < old; ++i) {
            if (assignment[i] < n) {
                incoming[assignment[i]] = i;
            }
        }
    }

    for (const auto& group : clusters.groups) {
        if (!group.fullRank || group.indices.size() == 1) {
            continue;
        }
        std::vector<std::size_t> sources;
        sources.reserve(group.indices.size());
        for (const auto j : group.indices) {
            if (incoming[j] < old) {
                sources.push_back(incoming[j]);
            }
        }

        Matrix frame;
        if (sources.size() == group.indices.size()) {
            frame = group.basis * (adjoint(group.basis) * selectColumns(prior, sources));
        }
        if (frame.empty() || !orthogonalize(frame)) {
            frame = canonicalFrame(group.basis);
        }
        storeColumns(fields, group.indices, frame);
    }

    std::vector<Branch> next;
    next.reserve(n);
    for (std::size_t j = 0; j < n; ++j) {
        const auto i = incoming[j];
        const auto g = clusters.byMode[j];
        if (seeded && i == old) {
            continue;
        }

        const bool tracked = i < old && !previous[i].field.empty();
        const Real score = tracked ? scores(g, i).real() : 1;
        const auto& mode = modes[j];
        std::string status = "ok";
        if (mode.multiplicity > 1) {
            status = "degenerate_subspace";
        } else if (tracked) {
            for (std::size_t other = 0; other < scoreRows; ++other) {
                if (other != g &&
                    scores(other, i).real() >= score - overlapTieTolerance) {
                    status = "ambiguous_assignment";
                }
            }
        }

        const auto label = i < old ? previous[i].label : bandCount++;
        const auto slope = tracked
            ? (mode.k0 - previous[i].k0) / (distance - previous[i].distance)
            : Complex{};
        Branch branch{
            label,
            mode.k0,
            slope,
            distance,
            {},
            fields.block(0, j, size, 1),
        };
        if (seeded) {
            // A split pole is a valid next seed even if its label is ambiguous.
            branch.mode = mode;
            previous[i] = std::move(branch);
        } else {
            next.push_back(std::move(branch));
        }

        samples.push_back({
            point,
            label,
            mode.k0,
            mode.qualityFactor,
            mode.k0Error,
            mode.residual,
            score,
            mode.qualityStatus,
            status,
            {},
        });
        if (options.storeModes) {
            samples.back().mode = std::move(modes[j]);
        }
    }
    return seeded ? std::move(previous) : std::move(next);
}
}

ResonanceBandResult metasurfaceBands(const ResonanceProblem& problem,
    const std::vector<std::vector<Real>>& vertices,
    int pointsPerSegment,
    std::array<Real, 2> range,
    Real depth,
    const MetasurfaceOptions& options) {
    requirePositive(range[0], "minimum k0");
    requirePositive(range[1], "maximum k0");
    requirePositive(depth, "search depth");
    if (range[1] <= range[0] || options.quadrature < 4 ||
        options.quadrature > 64 ||
        !(options.minimumOverlap >= 0 && options.minimumOverlap <= 1)) {
        throw std::invalid_argument(
            "require increasing k0 range, 4..64 nodes and overlap in [0,1]");
    }

    const bool seeded = !options.seeds.empty();
    ResonanceBandResult out;
    out.path = slabPath(problem.period(), vertices, pointsPerSegment);
    const auto& path = out.path;
    const auto points = path.distance.size();
    const auto start = options.seedPoint;
    if (start >= points || (!seeded && start)) {
        throw std::invalid_argument("seed point requires seeds and must lie on the sampled path");
    }

    out.searchStatus.resize(points);
    out.rootCounts.resize(points);
    out.candidateCounts.resize(points);
    out.contourEvaluations.resize(points);
    std::vector<BandSample> samples;
    std::vector<Branch> branches;
    std::vector<Branch> anchor;
    samples.reserve(points * std::max<std::size_t>(options.seeds.size(), 1));
    branches.reserve(options.seeds.size());
    anchor.reserve(options.seeds.size());

    for (const auto k : options.seeds) {
        if (!inWindow(k, range, depth)) {
            throw std::invalid_argument("seed outside complex frequency window");
        }
        branches.push_back({out.bandCount++, k, {}, path.distance[start], {}, {}});
    }

    for (std::size_t step = 0; step < points; ++step) {
        const bool reverse = step >= points - start;
        const auto point = reverse ? points - 1 - step : start + step;
        if (reverse && point + 1 == start) {
            branches = std::move(anchor);
        }

        const Vec2 b{path.points[2 * point], path.points[2 * point + 1]};
        const auto distance = path.distance[point];
        std::vector<Complex> predictions;
        predictions.reserve(branches.size());
        for (const auto& branch : branches) {
            auto k = branch.k0 + branch.slope * (distance - branch.distance);
            if (k.imag() > 0) {
                k = std::conj(k);
            }
            predictions.push_back(k);
        }

        auto search = seeded
            ? continuePoles(problem, b, range, depth, branches, predictions)
            : problem.search(b, range, depth, options.quadrature);
        out.searchStatus[point] = std::move(search.status);
        out.rootCounts[point] = search.modes.size();
        out.candidateCounts[point] = search.candidates;
        out.contourEvaluations[point] = search.evaluations;
        branches = matchPoles(
            point,
            distance,
            search.modes,
            options,
            predictions,
            std::move(branches),
            samples,
            out.bandCount);

        if (point == start ||
            std::binary_search(path.vertexIndices.begin(), path.vertexIndices.end(), point)) {
            for (auto& branch : branches) {
                branch.slope = {};
            }
        }
        if (start && point == start) {
            anchor = branches;
        }
    }
    const auto size = checkedProduct(points, out.bandCount, "resonance bands");
    const auto nan = std::numeric_limits<Real>::quiet_NaN();
    out.k0.assign(size, {nan, nan});
    out.qualityFactors.assign(size, nan);
    out.k0Errors.assign(size, nan);
    out.qualityStatus.assign(size, "missing_root");
    out.residuals.assign(size, nan);
    out.overlaps.assign(size, nan);
    out.resolved.assign(size, false);
    out.status.assign(size, "not_present");
    if (options.storeModes) {
        out.modes.resize(size);
    }

    for (auto& sample : samples) {
        const auto index = sample.point * out.bandCount + sample.band;
        out.k0[index] = sample.k0;
        out.qualityFactors[index] = sample.quality;
        out.qualityStatus[index] = std::move(sample.qualityStatus);
        out.k0Errors[index] = sample.error;
        out.residuals[index] = sample.residual;
        out.overlaps[index] = sample.overlap;
        out.resolved[index] = sample.status == "ok";
        out.status[index] = std::move(sample.status);
        if (options.storeModes) {
            out.modes[index] = std::move(sample.mode);
        }
    }
    return out;
}
}
