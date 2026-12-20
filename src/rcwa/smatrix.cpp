#include "rcwa/smatrix.hpp"
#include "rcwa/excitation.hpp"
#include "rcwa/geometry.hpp"
#include "rcwa/symmetry.hpp"
#include "rcwa/conductor.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace rcwa {

namespace detail {

DifferentiableSBlocks differentiableTransferToScattering(MatrixTape& tape,MatrixTape::Id transfer) {
    const auto n=tape.value(transfer).rows()/2;
    if(!n || tape.value(transfer).rows()!=2*n || tape.value(transfer).cols()!=2*n)
        throw std::invalid_argument("transfer matrix must have even square shape");
    std::vector<std::size_t> first(n),second(n);
    for(std::size_t i=0;i<n;++i) {first[i]=i;second[i]=n+i;}
    const auto a=tape.select(transfer,first,first),b=tape.select(transfer,first,second);
    const auto c=tape.select(transfer,second,first),d=tape.select(transfer,second,second);
    const auto identity=tape.input(Matrix::identity(n),false);
    // Share the forward and adjoint factorization for both right-hand sides.
    const auto solved=tape.solve(d,tape.assemble({identity,c},1,2));
    const auto di=tape.select(solved,first,first),dc=tape.select(solved,first,second);
    return {tape.scale(dc,-1),di,tape.add(a,tape.product(b,dc),-1),tape.product(b,di)};
}

DifferentiableSBlocks differentiableCascade(MatrixTape& t,
    const DifferentiableSBlocks& a,const DifferentiableSBlocks& b) {
    const auto n=t.value(a[0]).rows();
    const auto identity=t.input(Matrix::identity(n),false);
    const auto denominator=t.add(identity,t.product(b[0],a[3]),-1);
    const auto rhs=t.assemble({t.product(b[0],a[2]),b[1]},1,2);
    const auto solved=t.solve(denominator,rhs);
    std::vector<std::size_t> first(n),second(n);
    for(std::size_t i=0;i<n;++i) {first[i]=i;second[i]=n+i;}
    const auto x=t.select(solved,first,first),y=t.select(solved,first,second);
    return {t.add(a[0],t.product(a[1],x)),t.product(a[1],y),
        t.product(b[2],t.add(a[2],t.product(a[3],x))),
        t.add(b[3],t.product(b[2],t.product(a[3],y)))};
}

DifferentiableSBlocks differentiableLayerScattering(MatrixTape& t,MatrixTape::Id state,
    MatrixTape::Id thickness,Real wavelength,const Matrix& ports,int minimumDoublings,int& usedDoublings) {
    requirePositive(wavelength,"wavelength");
    if(minimumDoublings<0 || minimumDoublings>40)
        throw std::invalid_argument("minimum doublings must be in [0,40]");
    const auto& a=t.value(state);
    const auto stateSize=a.rows(); // Tape growth invalidates references to nodes.
    if(!stateSize || stateSize%2 || a.cols()!=stateSize || ports.rows()!=stateSize || ports.cols()!=stateSize)
        throw std::invalid_argument("layer state and ports require matching nonempty even square shapes");
    Real norm{};std::vector<Real> columnNorms(stateSize);
    for(std::size_t j=0;j<a.cols();++j) {
        Real column{};for(std::size_t i=0;i<a.rows();++i) column+=std::abs(a(i,j));
        columnNorms[j]=column;norm=std::max(norm,column);
    }
    const Real extent=norm*std::abs(t.value(thickness)(0,0))*twoPi/wavelength;
    requireFinite(extent,"propagation norm");
    // Double uses [13/13] Pade below its backward-error threshold (5.37).
    // Use 4 rather than 5.37 to retain margin in the backward-error bound.
    constexpr Real shortStepNorm=sizeof(Real)==sizeof(float)?Real{.25}:Real{4};
    Real required=extent>shortStepNorm ? std::ceil(std::log2(extent/shortStepNorm)) : Real{0};
    if(required>40) throw std::invalid_argument("propagation requires more than 40 scattering doublings");
    MatrixTape::Id unscaled{},squared{};
    if constexpr(sizeof(Real)!=sizeof(float)) {
        unscaled=t.scale(t.scalarProduct(state,thickness),iu*(twoPi/wavelength));
        squared=t.product(unscaled,unscaled);
        Real squareNorm{};
        const auto& square=t.value(squared);
        for(std::size_t j=0;j<square.cols();++j) {
            Real column{};for(std::size_t i=0;i<square.rows();++i) column+=std::abs(square(i,j));
            squareNorm=std::max(squareNorm,column);
        }
        // Bound rounding in G^2 by gamma * || |G| |G| ||_1. The latter needs
        // only weighted column sums, not another dense product. Normalize by
        // ||state||_1 to avoid overflowing for large states with tiny thickness.
        Real absoluteSquareRatio{};
        if(norm>0) {
            const auto& stateValue=t.value(state);
            for(std::size_t j=0;j<stateSize;++j) {
                Real column{};
                for(std::size_t i=0;i<stateSize;++i)
                    column+=(columnNorms[i]/norm)*(std::abs(stateValue(i,j))/norm);
                absoluteSquareRatio=std::max(absoluteSquareRatio,column);
            }
        }
        const Real roundoff=Real{8}*stateSize*std::numeric_limits<Real>::epsilon();
        squareNorm+=(roundoff/(1-roundoff))*absoluteSquareRatio*extent*extent;
        // The [13/13] Pade backward-error series is G times a series in G^2.
        // Submultiplicativity bounds it using sqrt(||G^2||_1), which can be
        // much smaller than ||G||_1 for nonnormal generators. Reuse this square
        // in the polynomial; powers-of-two scaling introduces no extra product.
        const Real bound=std::min(extent,std::sqrt(squareNorm));
        required=bound>shortStepNorm ? std::ceil(std::log2(bound/shortStepNorm)) : Real{0};
    }
    usedDoublings=std::max(minimumDoublings,static_cast<int>(required));
    const auto generator=sizeof(Real)==sizeof(float)
        ?t.scale(t.scalarProduct(state,thickness),iu*std::ldexp(twoPi/wavelength,-usedDoublings))
        :t.scale(unscaled,std::ldexp(Real{1},-usedDoublings));
    const auto identity=t.input(Matrix::identity(stateSize),false);
    // Only this bounded short transfer is formed; thick evanescent layers use S doubling.
    DifferentiableSBlocks result;
    if constexpr(sizeof(Real)==sizeof(float)) {
        // Preserve float accumulation order: regrouping the polynomial can
        // amplify roundoff in resonance-sensitive thickness derivatives.
        auto term=identity,exponential=identity;
        for(int k=1;k<=12;++k) {
            term=t.scale(t.product(term,generator),Real{1}/k);
            exponential=t.add(exponential,term);
        }
        const auto basis=t.input(ports,false);
        result=differentiableTransferToScattering(t,t.solve(basis,t.product(exponential,basis)));
    } else {
        // Normalize Pade coefficients by b0 to keep intermediate norms modest.
        constexpr std::array<Real,14> b{
            64764752532480000.,32382376266240000.,7771770303897600.,
            1187353796428800.,129060195264000.,10559470521600.,670442572800.,
            33522128640.,1323241920.,40840800.,960960.,16380.,182.,1.};
        const auto g2=t.scale(squared,std::ldexp(Real{1},-2*usedDoublings));
        const auto g4=t.product(g2,g2),g6=t.product(g4,g2);
        const auto oddHigh=t.linearCombination({g6,g4,g2},{b[13]/b[0],b[11]/b[0],b[9]/b[0]});
        const auto oddLow=t.linearCombination({g6,g4,g2,identity},{b[7]/b[0],b[5]/b[0],b[3]/b[0],b[1]/b[0]});
        const auto evenHigh=t.linearCombination({g6,g4,g2},{b[12]/b[0],b[10]/b[0],b[8]/b[0]});
        const auto evenLow=t.linearCombination({g6,g4,g2,identity},{b[6]/b[0],b[4]/b[0],b[2]/b[0],1});
        const auto u=t.product(generator,t.add(t.product(g6,oddHigh),oddLow));
        const auto v=t.add(t.product(g6,evenHigh),evenLow);
        // (V-U) F_bottom=(V+U) F_top. In port coordinates the unknowns
        // are [a_bottom,b_top] and the inputs are [a_top,b_bottom]. With
        // J=diag(I,-I), solve (V W J-U W) X=(V W J+U W) directly. This
        // eliminates both the intermediate transfer solve and W^-1 conversion.
        std::vector<Complex> signs(stateSize,1);
        const auto n=stateSize/2;
        std::fill(signs.begin()+n,signs.end(),Complex{-1});
        const auto even=t.product(v,t.input(rightScaleColumns(ports,signs),false));
        const auto odd=t.product(u,t.input(ports,false));
        const auto solved=t.solve(t.add(even,odd,-1),t.add(even,odd));
        std::vector<std::size_t> first(n),second(n);
        for(std::size_t i=0;i<n;++i) {first[i]=i;second[i]=n+i;}
        result={t.select(solved,second,first),t.select(solved,second,second),
            t.select(solved,first,first),t.select(solved,first,second)};
    }
    for(int i=0;i<usedDoublings;++i) result=differentiableCascade(t,result,result);
    return result;
}

}

namespace {

template<class Target, class Coefficient>
void writeModeBlock(Target& target, std::size_t row, std::size_t col,
                    const LayerModes& modes, bool down, Coefficient coefficient) {
    const auto n = layerHarmonicCount(modes);
    const std::size_t offset = down ? 0 : 2;
    if (hasCompactUniformModes(modes)) {
        // All targets are initially zero. Write only the harmonic diagonal.
        for (std::size_t h = 0; h < n; ++h) {
            const auto& block = modes.uniformBlocks[h].values;
            for (std::size_t i = 0; i < 4; ++i) {
                target(row+i*n+h,col+h) = coefficient(block[i*4+offset], h);
                target(row+i*n+h,col+n+h) = coefficient(block[i*4+offset+1], n+h);
            }
        }
        return;
    }
    for (std::size_t r = 0; r < 4*n; ++r) {
        const auto* src = modes.W.data().data() + (4*r+offset)*n;
        for (std::size_t c = 0; c < 2*n; ++c)
            target(row+r,col+c) = coefficient(src[c], c);
    }
}

template<class Target>
void setModeBlock(Target& target, std::size_t row, std::size_t col,
                  const LayerModes& modes, bool down, Complex scale = 1) {
    writeModeBlock(target, row, col, modes, down,
        [scale](Complex value, std::size_t) { return scale * value; });
}

Matrix modeBlockMatrix(const LayerModes& modes, bool down) {
    const std::size_t stateSize = layerStateSize(modes);
    Matrix out(stateSize, stateSize / 2);
    setModeBlock(out, 0, 0, modes, down);
    return out;
}

std::optional<Matrix> applyCompactUniformInverse(const LayerModes& modes,
                                                   const Matrix& rhs) {
    if (!hasCompactUniformModes(modes) || rhs.rows() != layerStateSize(modes)) {
        return std::nullopt;
    }
    for (const auto& block : modes.uniformBlocks) {
        if (!block.inverseReliable) {
            return std::nullopt;
        }
    }

    const std::size_t N = layerHarmonicCount(modes);
    const std::size_t cols = rhs.cols();
    Matrix out(4 * N, cols);
    const auto& src = rhs.data();
    auto& dst = out.data();
    for (std::size_t harmonic = 0; harmonic < N; ++harmonic) {
        const auto& inverse = modes.uniformBlocks[harmonic].inverse;
        for (std::size_t localMode = 0; localMode < 4; ++localMode) {
            const std::size_t outBase = (localMode * N + harmonic) * cols;
            for (std::size_t c = 0; c < cols; ++c) {
                Complex value{};
                for (std::size_t component = 0; component < 4; ++component) {
                    value += inverse[localMode * 4 + component] *
                        src[(component * N + harmonic) * cols + c];
                }
                dst[outBase + c] = value;
            }
        }
    }
    return out;
}

struct CompactTransformedHalves {
    Matrix down;
    Matrix up;
};

std::optional<CompactTransformedHalves> transformModeBlockByCompactInverse(
    const LayerModes& compact,
    const LayerModes& modes,
    bool downBlock) {
    if (!hasCompactUniformModes(compact)) {
        return std::nullopt;
    }
    for (const auto& block : compact.uniformBlocks) {
        if (!block.inverseReliable) {
            return std::nullopt;
        }
    }

    const std::size_t N = layerHarmonicCount(compact);
    const std::size_t stateSize = 4 * N;
    const std::size_t modeCount = 2 * N;
    if (layerStateSize(modes) != stateSize) {
        return std::nullopt;
    }

    CompactTransformedHalves out{
        Matrix(modeCount, modeCount),
        Matrix(modeCount, modeCount),
    };
    const std::size_t sourceOffset = downBlock ? 0 : modeCount;
    auto& downData = out.down.data();
    auto& upData = out.up.data();

    if (!hasCompactUniformModes(modes)) {
        const auto& source = modes.W.data();
        const std::size_t sourceCols = modes.W.cols();
        for (std::size_t harmonic = 0; harmonic < N; ++harmonic) {
            const auto& inverse = compact.uniformBlocks[harmonic].inverse;
            for (std::size_t c = 0; c < modeCount; ++c) {
                std::array<Complex, 4> sourceColumn{};
                for (std::size_t component = 0; component < 4; ++component) {
                    sourceColumn[component] =
                        source[(component * N + harmonic) * sourceCols +
                               sourceOffset + c];
                }
                for (std::size_t localMode = 0; localMode < 4; ++localMode) {
                    Complex value{};
                    for (std::size_t component = 0; component < 4; ++component) {
                        value += inverse[localMode * 4 + component] *
                            sourceColumn[component];
                    }
                    const std::size_t localRow = localMode % 2;
                    const std::size_t row = localRow * N + harmonic;
                    if (localMode < 2) {
                        downData[row * modeCount + c] = value;
                    } else {
                        upData[row * modeCount + c] = value;
                    }
                }
            }
        }
        return out;
    }

    for (std::size_t harmonic = 0; harmonic < N; ++harmonic) {
        const auto& inverse = compact.uniformBlocks[harmonic].inverse;
        for (std::size_t c = 0; c < modeCount; ++c) {
            const std::size_t sourceColumn = sourceOffset + c;
            if (sourceColumn % N != harmonic) {
                continue;
            }
            const std::size_t localColumn = sourceColumn / N;
            const auto& block = modes.uniformBlocks[harmonic].values;
            for (std::size_t localMode = 0; localMode < 4; ++localMode) {
                Complex value{};
                for (std::size_t component = 0; component < 4; ++component) {
                    value += inverse[localMode * 4 + component] *
                        block[component * 4 + localColumn];
                }
                const std::size_t localRow = localMode % 2;
                const std::size_t row = localRow * N + harmonic;
                if (localMode < 2) {
                    downData[row * modeCount + c] = value;
                } else {
                    upData[row * modeCount + c] = value;
                }
            }
        }
    }
    return out;
}

Matrix stackUnknownBlocks(const Matrix& first, const Matrix& second) {
    if (first.rows() != second.rows() || first.cols() != second.cols()) {
        throw std::invalid_argument("coupled interface solution blocks must match");
    }
    Matrix out(first.rows() + second.rows(), first.cols());
    out.setBlock(0, 0, first);
    out.setBlock(first.rows(), 0, second);
    return out;
}

inline constexpr Real schurMinimumReciprocalCondition =
#ifdef RCWA_SINGLE_PRECISION
    Real{1e-6f};
#else
    Real{1e-13};
#endif

std::optional<Matrix> solveInterfaceWithRightCompact(
    const Matrix& leftBlock,
    const LayerModes& right,
    const Matrix& rhs) {
    const auto transformedLeft = applyCompactUniformInverse(right, leftBlock);
    const auto transformedRhs = applyCompactUniformInverse(right, rhs);
    if (!transformedLeft || !transformedRhs) {
        return std::nullopt;
    }
    const std::size_t n = layerStateSize(right) / 2;
    const Matrix downLeft = transformedLeft->block(0, 0, n, n);
    const Matrix upLeft = transformedLeft->block(n, 0, n, n);
    const Matrix downRhs = transformedRhs->block(0, 0, n, rhs.cols());
    const Matrix upRhs = transformedRhs->block(n, 0, n, rhs.cols());
    auto first = trySolveLinearWellConditioned(
        upLeft,
        upRhs,
        schurMinimumReciprocalCondition);
    if (!first) {
        return std::nullopt;
    }
    Matrix second = downRhs;
    for (Complex& value : second.data()) {
        value = -value;
    }
    multiplyAccumulate(second, downLeft, *first);
    return stackUnknownBlocks(*first, second);
}

std::optional<Matrix> solveInterfaceWithLeftCompact(
    const LayerModes& left,
    const Matrix& feedback,
    const Matrix& transmission,
    const LayerModes& right,
    bool includeRightIncidence) {
    const std::size_t n = layerStateSize(left) / 2;
    const bool zeroFeedback = feedback.empty();
    if ((!zeroFeedback && (feedback.rows() != n || feedback.cols() != n)) ||
        transmission.rows() != n || layerStateSize(right) != 2 * n) {
        throw std::invalid_argument("left-compact interface blocks have incompatible shapes");
    }
    const bool useFeedback = !zeroFeedback;

    const auto rightDown =
        transformModeBlockByCompactInverse(left, right, true);
    if (!rightDown) {
        return std::nullopt;
    }
    const Matrix& downCoupling = rightDown->down;
    const Matrix& upCoupling = rightDown->up;
    Matrix schur = downCoupling;
    for (Complex& value : schur.data()) {
        value = -value;
    }
    if (useFeedback) {
        multiplyAccumulate(schur, feedback, upCoupling);
    }

    const std::size_t incidentColumns = transmission.cols();
    const std::size_t totalColumns =
        incidentColumns + (includeRightIncidence ? n : 0);
    Matrix reducedRhs(n, totalColumns);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < incidentColumns; ++column) {
            reducedRhs(row, column) = -transmission(row, column);
        }
    }

    Matrix rightUpUp;
    if (includeRightIncidence) {
        auto transformed =
            transformModeBlockByCompactInverse(left, right, false);
        if (!transformed) {
            return std::nullopt;
        }
        rightUpUp = std::move(transformed->up);
        if (useFeedback) {
            Matrix rightIncident = std::move(transformed->down);
            multiplyAccumulate(
                rightIncident, feedback, rightUpUp, {-1.0, 0.0});
            reducedRhs.setBlock(0, incidentColumns, rightIncident);
        } else {
            reducedRhs.setBlock(0, incidentColumns, transformed->down);
        }
    }

    auto second = trySolveLinearWellConditioned(
        schur,
        reducedRhs,
        schurMinimumReciprocalCondition);
    if (!second) {
        return std::nullopt;
    }
    Matrix first = upCoupling * *second;
    if (includeRightIncidence) {
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = 0; column < n; ++column) {
                first(row, incidentColumns + column) += rightUpUp(row, column);
            }
        }
    }
    return stackUnknownBlocks(first, *second);
}

bool isUniformTmm(const LayerModes& modes) {
    return modes.kind == LayerComputationKind::UniformTmm;
}

using Block2 = std::array<Complex, 4>;

struct LocalSMatrix {
    Block2 S11{};
    Block2 S12{};
    Block2 S21{};
    Block2 S22{};
};

Block2 zeroBlock() {
    return {};
}

Block2 identityBlock() {
    return {Complex{1.0, 0.0}, Complex{}, Complex{}, Complex{1.0, 0.0}};
}

Block2 diagonalBlock(Complex a, Complex b) {
    return {a, Complex{}, Complex{}, b};
}

Block2 blockFromMatrix(const Matrix& m) {
    if (m.rows() != 2 || m.cols() != 2) {
        throw std::invalid_argument("2x2 block extraction expects a 2x2 matrix");
    }
    return {m(0, 0), m(0, 1), m(1, 0), m(1, 1)};
}

Block2 blockFromMatrix(const Matrix& m, std::size_t row, std::size_t col) {
    if (row + 2 > m.rows() || col + 2 > m.cols()) {
        throw std::invalid_argument("2x2 block extraction is outside matrix bounds");
    }
    return {m(row, col), m(row, col + 1), m(row + 1, col), m(row + 1, col + 1)};
}

Matrix matrixFromBlock(const Block2& block) {
    Matrix out(2, 2);
    out(0, 0) = block[0];
    out(0, 1) = block[1];
    out(1, 0) = block[2];
    out(1, 1) = block[3];
    return out;
}

Block2 addBlock(const Block2& a, const Block2& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]};
}

Block2 multiplyBlock(const Block2& a, const Block2& b) {
    return {
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    };
}

Block2 identityMinusProductBlock(const Block2& a, const Block2& b) {
    const Block2 p = multiplyBlock(a, b);
    return {
        Complex{1.0, 0.0} - p[0],
        -p[1],
        -p[2],
        Complex{1.0, 0.0} - p[3],
    };
}

Block2 solveBlock(const Block2& A, const Block2& B) {
    const Real scale = std::max({
        std::abs(A[0]), std::abs(A[1]), std::abs(A[2]), std::abs(A[3])});
    if (!(scale > Real{0}) || !std::isfinite(scale)) {
        return blockFromMatrix(solveLinear(matrixFromBlock(A), matrixFromBlock(B)));
    }
    const Block2 scaledA{
        A[0] / scale, A[1] / scale, A[2] / scale, A[3] / scale};
    const Block2 scaledB{
        B[0] / scale, B[1] / scale, B[2] / scale, B[3] / scale};
    const Complex det =
        scaledA[0] * scaledA[3] - scaledA[1] * scaledA[2];
    const Real determinantFloor = Real{128} *
        std::numeric_limits<Real>::epsilon();
    if (!(std::abs(det) > determinantFloor) ||
        !std::isfinite(std::abs(det))) {
        return blockFromMatrix(solveLinear(matrixFromBlock(A), matrixFromBlock(B)));
    }
    const Block2 solution{
        (scaledA[3] * scaledB[0] - scaledA[1] * scaledB[2]) / det,
        (scaledA[3] * scaledB[1] - scaledA[1] * scaledB[3]) / det,
        (-scaledA[2] * scaledB[0] + scaledA[0] * scaledB[2]) / det,
        (-scaledA[2] * scaledB[1] + scaledA[0] * scaledB[3]) / det,
    };

    const Block2 residual = addBlock(
        multiplyBlock(A, solution),
        {-B[0], -B[1], -B[2], -B[3]});
    const Real residualNorm = std::max({
        std::abs(residual[0]), std::abs(residual[1]),
        std::abs(residual[2]), std::abs(residual[3])});
    const Real rhsNorm = std::max({
        std::abs(B[0]), std::abs(B[1]), std::abs(B[2]), std::abs(B[3])});
    const Real solutionNorm = std::max({
        std::abs(solution[0]), std::abs(solution[1]),
        std::abs(solution[2]), std::abs(solution[3])});
    const Real residualScale = std::max(
        Real{1}, rhsNorm + scale * solutionNorm);
    if (!std::isfinite(residualNorm) ||
        residualNorm > Real{512} * std::numeric_limits<Real>::epsilon() *
            residualScale) {
        return blockFromMatrix(solveLinear(matrixFromBlock(A), matrixFromBlock(B)));
    }
    return solution;
}

LocalSMatrix identityLocalSmatrix() {
    return {
        zeroBlock(),
        identityBlock(),
        identityBlock(),
        zeroBlock(),
    };
}

LocalSMatrix localStarProduct(const LocalSMatrix& left, const LocalSMatrix& right) {
    const Block2 A1 = identityMinusProductBlock(right.S11, left.S22);
    const Block2 D1_R11_L21 = solveBlock(A1, multiplyBlock(right.S11, left.S21));
    const Block2 D1_R12 = solveBlock(A1, right.S12);
    const Block2 D2_L21 = addBlock(left.S21, multiplyBlock(left.S22, D1_R11_L21));
    const Block2 D2_L22_R12 = multiplyBlock(left.S22, D1_R12);

    return {
        addBlock(left.S11, multiplyBlock(left.S12, D1_R11_L21)),
        multiplyBlock(left.S12, D1_R12),
        multiplyBlock(right.S21, D2_L21),
        addBlock(right.S22, multiplyBlock(right.S21, D2_L22_R12)),
    };
}

LocalSMatrix localFromSmatrix(const SMatrix& S) {
    return {
        blockFromMatrix(S.S11),
        blockFromMatrix(S.S12),
        blockFromMatrix(S.S21),
        blockFromMatrix(S.S22),
    };
}

SMatrix smatrixFromLocal(const LocalSMatrix& local) {
    return {
        matrixFromBlock(local.S11),
        matrixFromBlock(local.S12),
        matrixFromBlock(local.S21),
        matrixFromBlock(local.S22),
    };
}

Matrix identityMinusProduct(const Matrix& a, const Matrix& b) {
    if (a.rows() != b.cols()) {
        throw std::invalid_argument("identity-minus product expects a square result");
    }
    const std::size_t n = a.rows();
    Matrix out = Matrix::identity(n);
    multiplyAccumulate(out, a, b, {-1.0, 0.0});
    return out;
}

Matrix addProduct(const Matrix& base,
                  const Matrix& a,
                  const Matrix& b,
                  Complex alpha = {1.0, 0.0}) {
    Matrix out = base;
    multiplyAccumulate(out, a, b, alpha);
    return out;
}

SMatrix fullStarProduct2x2(const SMatrix& left, const SMatrix& right) {
    return smatrixFromLocal(
        localStarProduct(localFromSmatrix(left), localFromSmatrix(right)));
}

// Common Redheffer elimination for square and selected rectangular ports.
// Factor the smaller internal direction and solve both incident sides at once.
template<class Upper>
SMatrix cascadePortBlocks(Upper&& left, const SMatrix& right,
                         bool allowRedundantConstraints, bool topOnly = false) {
    const auto down = left.S21.rows(), up = left.S12.cols();
    if (down == 0 || up == 0)
        return {left.S11, left.S12 * right.S12, right.S21 * left.S21, right.S22};
    const auto& options=computationOptions();
    const auto& memory=options.scatteringMemory;
    const auto extent=std::max({down,up,left.S11.rows(),left.S11.cols(),
                               right.S22.rows(),right.S22.cols()});
    // Conservative live temporary estimate. Do not spill a rank-aware solve:
    // blocked LU alone cannot preserve redundant conductor constraints.
    if (memory.budgetBytes && 16.L*extent*extent*sizeof(Complex)>memory.budgetBytes) {
        if (!allowRedundantConstraints) {
            DiskWorkspace workspace(memory.directory,memory.budgetBytes,memory.blockSize);
            const auto store=[&](const SMatrix& s) -> DiskScattering {
                return {workspace.array(s.S11),workspace.array(s.S12),
                        workspace.array(s.S21),workspace.array(s.S22)};
            };
            const auto upper=store(left),lower=store(right);
            const auto disk=workspace.cascade(upper,lower);
            SMatrix result;
            std::array<Matrix*,4> blocks{&result.S11,&result.S12,&result.S21,&result.S22};
            for (std::size_t i=0;i<4;++i) *blocks[i]=disk[i].read(0,0,disk[i].rows(),disk[i].cols());
            if (options.statistics) ++options.statistics->diskCascades;
            return result;
        }
        if (options.statistics) ++options.statistics->diskCascadeBypasses;
    }
    const auto topInputs = left.S21.cols(), bottomInputs = right.S12.cols();
    const auto solve = [&](const Matrix& a, const Matrix& b) {
        return allowRedundantConstraints ? solveConsistentLinear(a, b) : solveLinear(a, b);
    };
    if (up <= down) {
        // With no lower excitation the second RHS and both reverse blocks vanish.
        if (topOnly || bottomInputs == 0) {
            const auto a = solve(identityMinusProduct(right.S11, left.S22), right.S11 * left.S21);
            // A finished partial stack can donate its two incident blocks.
            Matrix reflected = std::forward<Upper>(left).S11;
            Matrix downGoing = std::forward<Upper>(left).S21;
            multiplyAccumulate(reflected, left.S12, a, {1,0});
            multiplyAccumulate(downGoing, left.S22, a, {1,0});
            return {std::move(reflected), Matrix(left.S12.rows(), 0),
                    right.S21 * downGoing, Matrix(right.S21.rows(), 0)};
        }
        Matrix rhs(up, topInputs + bottomInputs);
        rhs.setBlock(0, 0, right.S11 * left.S21);
        rhs.setBlock(0, topInputs, right.S12);
        const auto x = solve(identityMinusProduct(right.S11, left.S22), rhs);
        const auto a = x.block(0, 0, up, topInputs);
        const auto b = x.block(0, topInputs, up, bottomInputs);
        return {addProduct(left.S11, left.S12, a), left.S12 * b,
                right.S21 * addProduct(left.S21, left.S22, a),
                addProduct(right.S22, right.S21, left.S22 * b)};
    }
    Matrix rhs(down, topInputs + bottomInputs);
    rhs.setBlock(0, 0, left.S21);
    rhs.setBlock(0, topInputs, left.S22 * right.S12);
    const auto x = solve(identityMinusProduct(left.S22, right.S11), rhs);
    const auto a = x.block(0, 0, down, topInputs);
    const auto b = x.block(0, topInputs, down, bottomInputs);
    return {addProduct(left.S11, left.S12, right.S11 * a),
            left.S12 * addProduct(right.S12, right.S11, b), right.S21 * a,
            addProduct(right.S22, right.S21, b)};
}

bool squarePorts(const SMatrix& s, std::size_t n) {
    for (const auto* block : {&s.S11, &s.S12, &s.S21, &s.S22})
        if (block->rows() != n || block->cols() != n) return false;
    return true;
}

SMatrix fullStarProduct(const SMatrix& left, const SMatrix& right, bool allowRedundantConstraints = false) {
    const std::size_t n = left.S11.rows();
    if (!squarePorts(left, n) || !squarePorts(right, n)) {
        throw std::invalid_argument("full star_product expects matching square S-matrix blocks");
    }

    if (n == 2 && !allowRedundantConstraints) {
        return fullStarProduct2x2(left, right);
    }

    return cascadePortBlocks(left, right, allowRedundantConstraints);
}

std::array<std::size_t, 4> localStateRows(std::size_t harmonic, std::size_t N) {
    return {harmonic, N + harmonic, 2 * N + harmonic, 3 * N + harmonic};
}

std::array<std::size_t, 2> localDownCols(std::size_t harmonic, std::size_t N) {
    return {harmonic, N + harmonic};
}

std::array<std::size_t, 2> localUpCols(std::size_t harmonic, std::size_t N) {
    return {2 * N + harmonic, 3 * N + harmonic};
}

std::array<std::size_t, 2> localBlockIndices(std::size_t harmonic, std::size_t N) {
    return {harmonic, N + harmonic};
}

bool localModeBasesEquivalent(const LayerModes& left,
                              const LayerModes& right,
                              std::size_t harmonic) {
    const std::size_t N = layerHarmonicCount(left);
    if (layerHarmonicCount(right) != N || harmonic >= N) {
        return false;
    }
    Real scale = Real{1};
    Real difference = Real{0};
    for (std::size_t component = 0; component < 4; ++component) {
        const std::size_t row = component * N + harmonic;
        for (std::size_t localColumn = 0; localColumn < 4; ++localColumn) {
            const std::size_t column = localColumn * N + harmonic;
            const Complex a = modeStateValue(left, row, column);
            const Complex b = modeStateValue(right, row, column);
            scale = std::max({scale, std::abs(a), std::abs(b)});
            difference = std::max(difference, std::abs(a - b));
        }
    }
    return difference <= Real{128} * std::numeric_limits<Real>::epsilon() * scale;
}

std::optional<LocalSMatrix> localInterfaceFromBerremanBasisChange(
    const LayerModes& left,
    const LayerModes& right,
    std::size_t harmonic) {
    if (!hasCompactUniformModes(left) || !hasCompactUniformModes(right) ||
        harmonic >= left.uniformBlocks.size() ||
        harmonic >= right.uniformBlocks.size()) {
        return std::nullopt;
    }
    const auto& rightBlock = right.uniformBlocks[harmonic];
    if (!rightBlock.inverseReliable) {
        return std::nullopt;
    }

    // Partition the coupled Berreman basis change W_right^-1 W_left into 2x2 port blocks.
    // Each block can mix TE and TM.
    const auto& leftValues = left.uniformBlocks[harmonic].values;
    std::array<Complex, 16> basisChange{};
    for (std::size_t row = 0; row < 4; ++row) {
        for (std::size_t column = 0; column < 4; ++column) {
            Complex value{};
            for (std::size_t inner = 0; inner < 4; ++inner) {
                value += rightBlock.inverse[row * 4 + inner] *
                    leftValues[inner * 4 + column];
            }
            basisChange[row * 4 + column] = value;
        }
    }
    const auto extract = [&](std::size_t row, std::size_t column) {
        return Block2{
            basisChange[row * 4 + column],
            basisChange[row * 4 + column + 1],
            basisChange[(row + 1) * 4 + column],
            basisChange[(row + 1) * 4 + column + 1],
        };
    };
    const Block2 C11 = extract(0, 0);
    const Block2 C12 = extract(0, 2);
    const Block2 C21 = extract(2, 0);
    const Block2 C22 = extract(2, 2);

    try {
        const Block2 inverseC22 = solveBlock(C22, identityBlock());
        const Block2 minusC21{-C21[0], -C21[1], -C21[2], -C21[3]};
        const Block2 S11 = multiplyBlock(inverseC22, minusC21);
        const Block2 S12 = inverseC22;
        const Block2 S21 = addBlock(C11, multiplyBlock(C12, S11));
        const Block2 S22 = multiplyBlock(C12, inverseC22);
        return LocalSMatrix{S11, S12, S21, S22};
    } catch (const std::runtime_error&) {

        return std::nullopt;
    }
}

LocalSMatrix localInterfaceSmatrix(const LayerModes& left,
                                     const LayerModes& right,
    std::size_t harmonic) {
    // Identical modal bases remain transparent at Rayleigh cutoff despite singular amplitude columns.
    if (localModeBasesEquivalent(left, right, harmonic)) {
        return identityLocalSmatrix();
    }
    if (const auto transformed =
            localInterfaceFromBerremanBasisChange(left, right, harmonic)) {
        return *transformed;
    }
    const std::size_t N = layerHarmonicCount(left);
    const auto rows = localStateRows(harmonic, N);
    const auto downCols = localDownCols(harmonic, N);
    const auto upCols = localUpCols(harmonic, N);

    Matrix A(4, 4);
    Matrix B(4, 4);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        for (std::size_t c = 0; c < downCols.size(); ++c) {
            A(r, c) = modeStateValue(left, rows[r], upCols[c]);
            A(r, 2 + c) = -modeStateValue(right, rows[r], downCols[c]);
            B(r, c) = -modeStateValue(left, rows[r], downCols[c]);
            B(r, 2 + c) = modeStateValue(right, rows[r], upCols[c]);
        }
    }

    const Matrix X = solveLinear(A, B);
    return {
        blockFromMatrix(X, 0, 0),
        blockFromMatrix(X, 0, 2),
        blockFromMatrix(X, 2, 0),
        blockFromMatrix(X, 2, 2),
    };
}

LocalSMatrix localPropagationSmatrix(const LayerModes& layer, std::size_t harmonic,
                                    std::size_t N) {
    const auto& phase = propagationPhase(layer);
    if (phase.size() < 4 * N) {
        throw std::invalid_argument("uniform layer propagation phase storage is incomplete");
    }

    const LocalSMatrix oneStep{
        zeroBlock(),
        diagonalBlock(phase[2 * N + harmonic], phase[3 * N + harmonic]),
        diagonalBlock(phase[harmonic], phase[N + harmonic]),
        zeroBlock(),
    };
    if (layer.propagationSubsteps == 0) {
        throw std::invalid_argument("layer propagation substep count must be positive");
    }
    LocalSMatrix result = identityLocalSmatrix();
    for (std::size_t step = 0; step < layer.propagationSubsteps; ++step) {
        result = localStarProduct(result, oneStep);
    }
    return result;
}

LocalSMatrix localPropagationSmatrix(const LayerModes& layer, std::size_t harmonic) {
    return localPropagationSmatrix(layer, harmonic, layerHarmonicCount(layer));
}

void setGlobalBlock(Matrix& target,
                      const Block2& block,
                      std::size_t harmonic,
                      std::size_t N) {
    const auto idx = localBlockIndices(harmonic, N);
    target(idx[0], idx[0]) = block[0];
    target(idx[0], idx[1]) = block[1];
    target(idx[1], idx[0]) = block[2];
    target(idx[1], idx[1]) = block[3];
}

void appendModalPropagation(SMatrix& scattering,const LayerModes& layer) {
    const auto n=scattering.S22.rows();
    if (scattering.S22.cols()!=n || scattering.S12.cols()!=n || scattering.S21.rows()!=n)
        throw std::invalid_argument("propagation requires matching internal modal ports");
    if (layer.propagationSubsteps==0)
        throw std::invalid_argument("layer propagation substep count must be positive");
    const auto& phase=propagationPhase(layer);
    if (phase.size()!=2*n) throw std::invalid_argument("incomplete modal propagation factors");
    std::vector<Complex> full(2*n,Complex{1});
    for (std::size_t i=0;i<2*n;++i) {
        for (std::size_t step=0;step<layer.propagationSubsteps;++step) full[i]*=phase[i];
        if (!isFinite(full[i])) throw std::overflow_error("modal propagation exceeds numeric range");
    }
    // Redheffer composition with a reflection-free diagonal propagation
    // operator is just row/column scaling: no dense product or LU is needed.
    for (std::size_t r=0;r<scattering.S12.rows();++r) for (std::size_t c=0;c<n;++c)
        scattering.S12(r,c)*=full[n+c];
    for (std::size_t r=0;r<n;++r) for (std::size_t c=0;c<scattering.S21.cols();++c)
        scattering.S21(r,c)*=full[r];
    for (std::size_t r=0;r<n;++r) for (std::size_t c=0;c<n;++c) {
        scattering.S22(r,c)=full[r]*scattering.S22(r,c)*full[n+c];
    }
}

SMatrix denseInterfaceSmatrix(const LayerModes& left, const LayerModes& right) {
    const std::size_t stateSize = layerStateSize(left);
    if (layerStateSize(right) != stateSize) {
        throw std::invalid_argument("interface media must have matching modal dimensions");
    }
    const std::size_t modeCount = stateSize / 2;
    Matrix B(stateSize, stateSize);
    setModeBlock(B, 0, 0, left, true, {-1.0, 0.0});
    setModeBlock(B, 0, modeCount, right, false);

    Matrix X;
    if (hasCompactUniformModes(left)) {
        if (auto reduced = solveInterfaceWithLeftCompact(
                left,
                Matrix{},
                Matrix::identity(modeCount),
                right,
                true)) {
            X = std::move(*reduced);
        }
    } else if (hasCompactUniformModes(right)) {
        if (auto reduced = solveInterfaceWithRightCompact(
                modeBlockMatrix(left, false), right, B)) {
            X = std::move(*reduced);
        }
    }
    if (X.empty()) {
        Matrix A(stateSize, stateSize);
        setModeBlock(A, 0, 0, left, false);
        setModeBlock(A, 0, modeCount, right, true, {-1.0, 0.0});
        X = solveLinear(A, B);
    }
    SMatrix S;
    S.S11 = X.block(0, 0, modeCount, modeCount);
    S.S12 = X.block(0, modeCount, modeCount, modeCount);
    S.S21 = X.block(modeCount, 0, modeCount, modeCount);
    S.S22 = X.block(modeCount, modeCount, modeCount, modeCount);
    return S;
}

SMatrix interfaceSmatrix(const LayerModes& left, const LayerModes& right) {
    return denseInterfaceSmatrix(left, right);
}

struct LocalScatteringBlocks {
    std::size_t harmonicCount{};
    std::vector<Block2> S11{};
    std::vector<Block2> S12{};
    std::vector<Block2> S21{};
    std::vector<Block2> S22{};
};

void requireLocalSegmentBlocks(const LocalScatteringBlocks& segment) {
    const std::size_t N = segment.harmonicCount;
    if (segment.S11.size() != N || segment.S12.size() != N ||
        segment.S21.size() != N || segment.S22.size() != N) {
        throw std::invalid_argument("uniform segment block storage is incomplete");
    }
}

void setLocalBlockDiagonal(Matrix& target,
                              std::size_t colOffset,
                              const std::vector<Block2>& blocks) {
    const std::size_t N = blocks.size();
    const std::size_t n = 2 * N;
    if (target.rows() != n || colOffset > target.cols() || target.cols() - colOffset < n) {
        throw std::invalid_argument("local block diagonal write is outside matrix bounds");
    }
    for (std::size_t h = 0; h < N; ++h) {
        const Block2& b = blocks[h];
        const std::size_t te = h;
        const std::size_t tm = N + h;
        target(te, colOffset + te) = b[0];
        target(te, colOffset + tm) = b[1];
        target(tm, colOffset + te) = b[2];
        target(tm, colOffset + tm) = b[3];
    }
}

std::size_t validateUniformSegment(const std::vector<LayerModes>& media,
                                     std::size_t start,
                                     std::size_t end) {
    if (start >= end || end >= media.size()) {
        throw std::invalid_argument("uniform segment requires start < end within media");
    }

    const std::size_t stateSize = layerStateSize(media[start]);
    if (stateSize % 4 != 0) {
        throw std::invalid_argument("uniform segment state matrix must be square 4N x 4N");
    }
    for (std::size_t i = start; i <= end; ++i) {
        if (!isUniformTmm(media[i])) {
            throw std::invalid_argument("uniform segment contains a patterned medium");
        }
        if (layerStateSize(media[i]) != stateSize) {
            throw std::invalid_argument("uniform segment media must have matching dimensions");
        }
    }
    return stateSize / 4;
}

template <typename Fn>
std::size_t forEachUniformSegmentLocal(const std::vector<LayerModes>& media,
                                           std::size_t start,
                                           std::size_t end,
                                           bool includeStartPropagation,
                                           Fn&& fn) {
    const std::size_t N = validateUniformSegment(media, start, end);
    for (std::size_t h = 0; h < N; ++h) {
        LocalSMatrix local =
            includeStartPropagation ? localPropagationSmatrix(media[start], h)
                                      : identityLocalSmatrix();
        for (std::size_t i = start; i < end; ++i) {
            local = localStarProduct(local, localInterfaceSmatrix(media[i], media[i + 1], h));
            if (i + 1 < end) {
                local = localStarProduct(local, localPropagationSmatrix(media[i + 1], h));
            }
        }
        fn(h, N, local);
    }
    return N;
}

LocalScatteringBlocks uniformSegmentBlocks(const std::vector<LayerModes>& media,
                                             std::size_t start,
                                             std::size_t end,
                                             bool includeStartPropagation) {
    LocalScatteringBlocks out;
    const std::size_t N = forEachUniformSegmentLocal(
        media,
        start,
        end,
        includeStartPropagation,
        [&](std::size_t h, std::size_t harmonicCount, const LocalSMatrix& local) {
            if (h == 0) {
                out.S11.resize(harmonicCount);
                out.S12.resize(harmonicCount);
                out.S21.resize(harmonicCount);
                out.S22.resize(harmonicCount);
            }
            out.S11[h] = local.S11;
            out.S12[h] = local.S12;
            out.S21[h] = local.S21;
            out.S22[h] = local.S22;
        });
    out.harmonicCount = N;
    return out;
}

SMatrix uniformSegmentSmatrix(const std::vector<LayerModes>& media,
                                std::size_t start,
                                std::size_t end,
                                bool includeStartPropagation) {
    const LocalScatteringBlocks segment =
        uniformSegmentBlocks(media, start, end, includeStartPropagation);
    requireLocalSegmentBlocks(segment);
    const std::size_t N = segment.harmonicCount;
    const std::size_t block = 2 * N;
    SMatrix out;
    out.S11 = Matrix::zeros(block, block);
    out.S12 = Matrix::zeros(block, block);
    out.S21 = Matrix::zeros(block, block);
    out.S22 = Matrix::zeros(block, block);
    setLocalBlockDiagonal(out.S11, 0, segment.S11);
    setLocalBlockDiagonal(out.S12, 0, segment.S12);
    setLocalBlockDiagonal(out.S21, 0, segment.S21);
    setLocalBlockDiagonal(out.S22, 0, segment.S22);
    return out;
}

[[nodiscard]] std::size_t uniformRunEnd(
    const std::vector<LayerModes>& media,
    std::size_t start) {
    std::size_t end = start;
    while (end + 1 < media.size() && isUniformTmm(media[end + 1])) {
        ++end;
    }
    return end;
}

template <class Append, class Propagate>
void visitScatteringSegments(const std::vector<LayerModes>& media,
                            Append&& append, Propagate&& propagate) {
    const auto last = media.size() - 1;
    std::size_t pos = 0;
    while (pos < last) {
        if (isUniformTmm(media[pos])) {
            const auto end = uniformRunEnd(media, pos);
            if (end > pos) {
                append(uniformSegmentSmatrix(media, pos, end, pos != 0), end == last);
                pos = end;
                continue;
            }
        }
        if (pos != 0) {
            if (media[pos].scattering) append(*media[pos].scattering, false);
            else propagate(media[pos]);
        }
        append(interfaceSmatrix(media[pos], media[pos + 1]), pos + 1 == last);
        ++pos;
    }
}

SMatrix stackToFullSmatrix(const std::vector<LayerModes>& media) {
    if (media.size() < 2) {
        throw std::invalid_argument("full stack S-parameter solve expects at least two media");
    }

    if (std::all_of(media.begin(),media.end(),[](const auto& layer) { return bool(layer.mirrorPorts); })) {
        std::vector<LayerModes> propagation(media.size()-2);
        for (std::size_t i=1; i+1<media.size(); ++i) {
            propagation[i-1].phase=media[i].phase;
            propagation[i-1].propagationSubsteps=media[i].propagationSubsteps;
        }
        return MirrorScatteringPlan(media).evaluate(propagation).scattering;
    }
    SMatrix S;
    const bool conductorStack = std::any_of(media.begin(), media.end(),
        [](const LayerModes& modes) { return static_cast<bool>(modes.conductor); });
    bool initialized = false;
    const auto cascade = [&](const SMatrix& next, bool) {
        if (initialized) {
            S = fullStarProduct(S, next, conductorStack);
        } else {
            S = next;
            initialized = true;
        }
    };

    visitScatteringSegments(media, cascade,
        [&](const LayerModes& layer) { appendModalPropagation(S, layer); });
    if (!initialized) {
        throw std::logic_error("full stack solve did not produce a scattering matrix");
    }
    return S;
}

[[nodiscard]] Real radiativePortWeight(
    const LayerModes& modes,
    std::size_t channel) {
    if (channel >= modes.gamma.size()) {
        throw std::invalid_argument(
            "directional thermal channel is outside exterior gamma storage");
    }
    const Complex gamma = modes.gamma[channel];
    const Real scale = std::max(Real{1.0}, std::abs(gamma));
    if (std::abs(std::imag(gamma)) > Real{1e-10} * scale) {
        return Real{0.0};
    }
    return propagatingFluxWeight(modes, channel);
}

void applyLocalBlocks(const std::vector<Block2>& blocks, const Matrix& input,
                      Matrix& out, bool subtract) {
    const auto n = blocks.size();
    if (input.rows() != 2 * n || out.rows()!=input.rows() || out.cols()!=input.cols())
        throw std::invalid_argument("local scattering product requires two rows per harmonic");
    for (std::size_t h = 0; h < n; ++h) {
        const auto& b = blocks[h];
        if (b == Block2{}) continue;
        for (std::size_t c = 0; c < input.cols(); ++c) {
            const auto x = b[0] * input(h, c) + b[1] * input(n + h, c);
            const auto y = b[2] * input(h, c) + b[3] * input(n + h, c);
            if (subtract) {
                out(h, c) -= x;
                out(n + h, c) -= y;
            } else {
                out(h, c) = x;
                out(n + h, c) = y;
            }
        }
    }
}

Matrix multiplyLocalBlocks(const std::vector<Block2>& blocks, const Matrix& input) {
    Matrix out(input.rows(), input.cols());
    applyLocalBlocks(blocks,input,out,false);
    return out;
}

// Nonthermal observables need only the two central incident columns.
std::optional<SMatrix> singlePatternObservableScattering(
    const std::vector<LayerModes>& media, std::size_t center, bool thermal) {
    if (media.size() < 3) return std::nullopt;
    std::size_t pattern = 0;
    for (std::size_t i = 0; i < media.size(); ++i) {
        if (media[i].conductor || media[i].scattering) return std::nullopt;
        if (!isUniformTmm(media[i])) {
            if (pattern != 0 || i == 0 || i + 1 == media.size()) return std::nullopt;
            pattern = i;
        }
    }
    if (pattern == 0) return std::nullopt;
    const auto n = layerHarmonicCount(media.front()), ports = 2 * n;
    if (center >= n) return std::nullopt;
    auto topDown = transformModeBlockByCompactInverse(media[pattern - 1], media[pattern], true);
    auto topUp = transformModeBlockByCompactInverse(media[pattern - 1], media[pattern], false);
    if (!topDown || !topUp) return std::nullopt;

    LocalScatteringBlocks head{n}, tail{n};
    for (std::size_t h = 0; h < n; ++h) {
        auto a = identityLocalSmatrix();
        for (std::size_t i = 0; i + 1 < pattern; ++i) {
            a = localStarProduct(a, localInterfaceSmatrix(media[i], media[i + 1], h));
            a = localStarProduct(a, localPropagationSmatrix(media[i + 1], h));
        }
        auto b = pattern + 2 < media.size()
            ? localPropagationSmatrix(media[pattern + 1], h) : identityLocalSmatrix();
        for (std::size_t i = pattern + 1; i + 1 < media.size(); ++i) {
            b = localStarProduct(b, localInterfaceSmatrix(media[i], media[i + 1], h));
            if (i + 2 < media.size()) b = localStarProduct(b, localPropagationSmatrix(media[i + 1], h));
        }
        head.S11.push_back(a.S11); head.S12.push_back(a.S12);
        head.S21.push_back(a.S21); head.S22.push_back(a.S22);
        tail.S11.push_back(b.S11); tail.S12.push_back(b.S12);
        tail.S21.push_back(b.S21); tail.S22.push_back(b.S22);
    }
    std::vector<std::size_t> topChannels, bottomChannels;
    for (std::size_t c = 0; c < ports; ++c) {
        if ((thermal && radiativePortWeight(media.front(), c) > 0) || c == center || c == n + center)
            topChannels.push_back(c);
        if (thermal && radiativePortWeight(media.back(), ports + c) > 0) bottomChannels.push_back(c);
    }
    const auto topCount = topChannels.size(), count = topCount + bottomChannels.size();
    Matrix topIncident(ports, count), bottomIncident(ports, count);
    for (std::size_t c = 0; c < topCount; ++c) topIncident(topChannels[c], c) = 1;
    for (std::size_t c = 0; c < bottomChannels.size(); ++c)
        bottomIncident(bottomChannels[c], topCount + c) = 1;
    const auto& layer = media[pattern];
    const auto& phase = propagationPhase(layer);
    if (phase.size() != 2 * ports || layer.propagationSubsteps == 0) return std::nullopt;
    std::vector<Complex> downPhase(ports, Complex{1}), upPhase(ports, Complex{1});
    for (std::size_t c = 0; c < ports; ++c) {
        for (std::size_t step = 0; step < layer.propagationSubsteps; ++step) {
            downPhase[c] *= phase[c]; upPhase[c] *= phase[ports + c];
        }
        if (!isFinite(downPhase[c]) || !isFinite(upPhase[c])) return std::nullopt;
    }
    // Boundary continuity after eliminating the independent uniform tails:
    // L*d + M*u = head21*a, N*d + P*u = tail12*b.
    // d is referenced to the pattern top and u to its bottom, so every
    // propagation factor decays in its physical direction.
    Matrix driven, feedback;
    {
        auto L = std::move(topDown->down);
        auto M = std::move(topUp->down);
        applyLocalBlocks(head.S22, topDown->up, L, true);
        applyLocalBlocks(head.S22, topUp->up, M, true);
        Matrix rhs(ports, count + ports);
        rhs.setBlock(0, 0, multiplyLocalBlocks(head.S21, topIncident));
        for (std::size_t r=0; r<ports; ++r)
            for (std::size_t c=0; c<ports; ++c) rhs(r,count+c)=M(r,c)*upPhase[c];
        auto first = trySolveLinearWellConditioned(L, rhs, schurMinimumReciprocalCondition);
        if (!first) return std::nullopt;
        driven = first->block(0, 0, ports, count);
        feedback = first->block(0, count, ports, ports);
    }
    auto bottomDown = transformModeBlockByCompactInverse(media[pattern + 1], media[pattern], true);
    auto bottomUp = transformModeBlockByCompactInverse(media[pattern + 1], media[pattern], false);
    if (!bottomDown || !bottomUp) return std::nullopt;
    auto& N = bottomDown->up;
    auto& P = bottomUp->up;
    applyLocalBlocks(tail.S11, bottomDown->down, N, true);
    applyLocalBlocks(tail.S11, bottomUp->down, P, true);
    for (std::size_t r=0; r<ports; ++r)
        for (std::size_t c=0; c<ports; ++c) N(r,c)*=downPhase[c];
    multiplyAccumulate(P, N, feedback, {-1,0});
    auto up = trySolveLinearWellConditioned(P, multiplyLocalBlocks(tail.S12, bottomIncident) - N * driven,
        schurMinimumReciprocalCondition);
    if (!up) return std::nullopt;
    const Matrix down = driven - feedback * *up;
    Matrix topOutgoing = multiplyLocalBlocks(head.S11, topIncident) +
        multiplyLocalBlocks(head.S12, topDown->up * down + topUp->up * leftScaleRows(upPhase, *up));
    Matrix bottomOutgoing = multiplyLocalBlocks(tail.S22, bottomIncident) +
        multiplyLocalBlocks(tail.S21, bottomDown->down * leftScaleRows(downPhase, down) + bottomUp->down * *up);
    if (!thermal) return SMatrix{std::move(topOutgoing), {}, std::move(bottomOutgoing), {}};
    SMatrix out{Matrix(ports, ports), Matrix(ports, ports), Matrix(ports, ports), Matrix(ports, ports)};
    for (std::size_t r = 0; r < ports; ++r) {
        for (std::size_t c = 0; c < topCount; ++c) {
            out.S11(r, topChannels[c]) = topOutgoing(r, c);
            out.S21(r, topChannels[c]) = bottomOutgoing(r, c);
        }
        for (std::size_t c = 0; c < bottomChannels.size(); ++c) {
            out.S12(r, bottomChannels[c]) = topOutgoing(r, topCount + c);
            out.S22(r, bottomChannels[c]) = bottomOutgoing(r, topCount + c);
        }
    }
    return out;
}

SMatrix observableScattering(const std::vector<LayerModes>& media,
                            std::size_t center, bool thermal) {
    if (media.size() < 2) throw std::invalid_argument("observable stack requires two exterior media");
    if (auto single = singlePatternObservableScattering(media, center, thermal))
        return std::move(*single);
    // A rejected single-pattern Schur solve must go through the full path:
    // discarded exterior columns can otherwise hide the large coefficients
    // that trigger the established direct-continuity conditioning fallback.
    const auto patterns = std::count_if(media.begin(), media.end(),
        [](const auto& m) { return !isUniformTmm(m); });
    if (patterns == 1 && std::none_of(media.begin(), media.end(),
            [](const auto& m) { return bool(m.conductor) || bool(m.scattering); }))
        return stackToFullSmatrix(media);
    // Keep parity-sector solves when explicitly prepared: their smaller
    // internal systems are usually cheaper than a dense port projection.
    if (std::all_of(media.begin(), media.end(), [](const auto& m) { return bool(m.mirrorPorts); }))
        return stackToFullSmatrix(media);
    const auto n = layerHarmonicCount(media.front()), ports = 2 * n;
    std::vector<std::size_t> all, topIn, bottomIn, topOut, bottomOut;
    for (std::size_t c = 0; c < ports; ++c) {
        all.push_back(c);
        const bool zeroOrder = c == center || c == n + center;
        if (zeroOrder || (thermal && radiativePortWeight(media.front(), c) > 0)) topIn.push_back(c);
        if (thermal && radiativePortWeight(media.back(), ports + c) > 0) bottomIn.push_back(c);
        // Spectrum flux into lossy half-spaces can be nonzero even when a
        // channel is not radiative. Retain it using the spectrum weights.
        if (zeroOrder || propagatingFluxWeight(media.front(), ports + c) > 0) topOut.push_back(c);
        if (zeroOrder || propagatingFluxWeight(media.back(), c) > 0) bottomOut.push_back(c);
    }
    const bool redundant = std::any_of(media.begin(), media.end(),
        [](const auto& m) { return bool(m.conductor); });
    SMatrix selected;
    bool initialized = false, unstable = false;
    visitScatteringSegments(media, [&](const SMatrix& next, bool terminal) {
        if (unstable) return;
        if (requiresStackAmplitudeSolve(next)) { unstable = true; return; }
        if (initialized && !terminal) {
            selected = cascadePortBlocks(selected, next, redundant);
            unstable = requiresStackAmplitudeSolve(selected);
            return;
        }
        // Select only exterior sources/observations. All connected interior
        // ports, including every evanescent mode, remain in the Schur solve.
        auto projected = selectScatteringPorts(next, initialized ? all : topIn,
            terminal ? bottomIn : all, initialized ? all : topOut,
            terminal ? bottomOut : all);
        selected = initialized ? cascadePortBlocks(selected, projected, redundant) : std::move(projected);
        initialized = true;
        unstable = requiresStackAmplitudeSolve(selected);
    }, [&](const LayerModes& layer) { if (!unstable) appendModalPropagation(selected, layer); });
    if (unstable) return stackToFullSmatrix(media);
    const auto columns = thermal ? ports : topIn.size();
    SMatrix result{Matrix(ports, columns), {}, Matrix(ports, columns), {}};
    if (thermal) {
        result.S12 = Matrix(ports, ports);
        result.S22 = Matrix(ports, ports);
    } else {
        topIn = {0,1};
    }
    const auto restore = [](Matrix& target, const Matrix& block, const auto& rows, const auto& columns) {
        for (std::size_t r = 0; r < rows.size(); ++r)
            for (std::size_t c = 0; c < columns.size(); ++c) target(rows[r], columns[c]) = block(r, c);
    };
    restore(result.S11, selected.S11, topOut, topIn);
    restore(result.S21, selected.S21, bottomOut, topIn);
    if (thermal) {
        restore(result.S12, selected.S12, topOut, bottomIn);
        restore(result.S22, selected.S22, bottomOut, bottomIn);
    }
    return result;
}

Real clampThermalDeficit(Real value) {
    if (value < Real{0.0} && value > Real{-1e-10}) {
        return Real{0.0};
    }
    if (value > Real{1.0} && value < Real{1.0 + 1e-10}) {
        return Real{1.0};
    }
    return value;
}

TopDirectionalThermalChannels computeTopDirectionalThermalChannelsImpl(
    const std::vector<LayerModes>& media,
    const SMatrix& S) {
    if (media.size() < 2) {
        throw std::invalid_argument(
            "directional thermal-channel solve expects at least two exterior media");
    }
    const std::size_t stateSize = layerStateSize(media.front());
    if (stateSize == 0 || stateSize % 2 != 0 ||
        layerStateSize(media.back()) != stateSize) {
        throw std::invalid_argument(
            "directional thermal-channel solve expects matching exterior mode dimensions");
    }
    const std::size_t block = stateSize / 2;
    if (!squarePorts(S, block)) {
        throw std::logic_error(
            "directional thermal-channel scattering blocks have inconsistent dimensions");
    }

    TopDirectionalThermalChannels out;
    out.absorptivity.resize(block);
    out.emissivity.resize(block);
    out.incidentScattering.resize(block);
    out.outgoingScattering.resize(block);

    struct Port {
        const Matrix& block;
        std::size_t index;
        Real weight;
    };
    std::vector<Real> topWeights(2 * block);
    std::vector<Port> outgoing, incoming;
    outgoing.reserve(2 * block);
    incoming.reserve(2 * block);
    // Keep the original interleaved accumulation order. Evanescent ports
    // never participate in flux sums or their TE/TM cross terms.
    for (std::size_t i = 0; i < block; ++i) {
        const Real ti = topWeights[i] = radiativePortWeight(media.front(), i);
        const Real to = topWeights[block + i] = radiativePortWeight(media.front(), block + i);
        const Real bo = radiativePortWeight(media.back(), i);
        const Real bi = radiativePortWeight(media.back(), block + i);
        if (to > 0) outgoing.push_back({S.S11, i, to});
        if (bo > 0) outgoing.push_back({S.S21, i, bo});
        if (ti > 0) incoming.push_back({S.S11, i, ti});
        if (bi > 0) incoming.push_back({S.S12, i, bi});
    }
    const auto nan = std::numeric_limits<Real>::quiet_NaN();
    for (std::size_t channel = 0; channel < block; ++channel) {
        const Real incidentWeight = topWeights[channel];
        const Real outgoingWeight = topWeights[block + channel];
        Real incident = incidentWeight == 0 ? nan : Real{0};
        Real emitted = outgoingWeight == 0 ? nan : Real{0};
        if (incidentWeight != 0)
            for (const auto& [s, row, weight] : outgoing)
                incident += std::norm(s(row, channel)) * weight / incidentWeight;
        if (outgoingWeight != 0)
            for (const auto& [s, col, weight] : incoming)
                emitted += std::norm(s(channel, col)) * outgoingWeight / weight;
        out.incidentScattering[channel] = incident;
        out.outgoingScattering[channel] = emitted;
        out.absorptivity[channel] = clampThermalDeficit(Real{1} - incident);
        out.emissivity[channel] = clampThermalDeficit(Real{1} - emitted);
    }

    if (block % 2 != 0) {
        throw std::logic_error(
            "directional thermal channels require paired TE/TM exterior channels");
    }
    const std::size_t harmonicCount = block / 2;
    out.teTmAbsorptivityCoherence.resize(harmonicCount);
    out.teTmEmissivityCoherence.resize(harmonicCount);
    const Complex nanComplex{
        std::numeric_limits<Real>::quiet_NaN(),
        std::numeric_limits<Real>::quiet_NaN()};
    for (std::size_t harmonic = 0; harmonic < harmonicCount; ++harmonic) {
        const std::size_t te = harmonic;
        const std::size_t tm = harmonicCount + harmonic;
        const Real teIncidentWeight = topWeights[te];
        const Real tmIncidentWeight = topWeights[tm];
        if (teIncidentWeight == Real{0.0} || tmIncidentWeight == Real{0.0}) {
            out.teTmAbsorptivityCoherence[harmonic] = nanComplex;
        } else {
            Complex scattering{};
            const Real incidentNormalization =
                std::sqrt(teIncidentWeight * tmIncidentWeight);
            for (const auto& [s, row, weight] : outgoing)
                scattering += std::conj(s(row, te)) * s(row, tm) * weight / incidentNormalization;
            out.teTmAbsorptivityCoherence[harmonic] = -scattering;
        }

        const Real teOutgoingWeight =
            topWeights[block + te];
        const Real tmOutgoingWeight =
            topWeights[block + tm];
        if (teOutgoingWeight == Real{0.0} || tmOutgoingWeight == Real{0.0}) {
            out.teTmEmissivityCoherence[harmonic] = nanComplex;
        } else {
            Complex scattering{};
            const Real outgoingNormalization =
                std::sqrt(teOutgoingWeight * tmOutgoingWeight);
            for (const auto& [s, col, weight] : incoming)
                scattering += s(te, col) * std::conj(s(tm, col)) * outgoingNormalization / weight;
            out.teTmEmissivityCoherence[harmonic] = -scattering;
        }
    }
    return out;
}

template <bool IncludeOrders>
using DiffractionOutput = std::conditional_t<IncludeOrders, DiffractionResult, DiffractionTotals>;

struct IncidentChannelPlan {
    std::array<std::size_t, 2> channels{};
    std::array<Complex, 2> amplitudes{};
    std::size_t count{};
};

struct SpectrumSolvePlan {
    std::vector<IncidentChannelPlan> incidents;
};

struct FluxWeights {
    std::vector<Real> incident;
    std::vector<Real> reflected;
    std::vector<Real> transmitted;
};

[[nodiscard]] std::size_t checkedHarmonicCount(
    int harmonicCount,
    int centerIdx,
    const char* message) {
    if (harmonicCount <= 0 || centerIdx < 0 || centerIdx >= harmonicCount) {
        throw std::invalid_argument(message);
    }
    return static_cast<std::size_t>(harmonicCount);
}

[[nodiscard]] FluxWeights makeFluxWeights(
    const std::vector<LayerModes>& media,
    std::size_t block) {
    FluxWeights out;
    out.incident.resize(block);
    out.reflected.resize(block);
    out.transmitted.resize(block);
    for (std::size_t i = 0; i < block; ++i) {
        out.incident[i] = propagatingFluxWeight(media.front(), i);
        out.reflected[i] = propagatingFluxWeight(media.front(), block + i);
        out.transmitted[i] = propagatingFluxWeight(media.back(), i);
    }
    return out;
}

[[nodiscard]] SpectrumSolvePlan makeSpectrumSolvePlan(
    const std::vector<Polarization>& polarizations,
    std::size_t te0,
    std::size_t tm0) {
    SpectrumSolvePlan plan;
    plan.incidents.reserve(polarizations.size());
    for (const Polarization pol : polarizations) {
        const PolarizationAmplitudes a = polarizationAmplitudes(pol);
        IncidentChannelPlan incident;
        if (std::abs(a.te) > Real{0} && std::abs(a.tm) > Real{0}) {
            incident.channels = {te0, tm0};
            incident.amplitudes = {a.te, a.tm};
            incident.count = 2;
        } else if (std::abs(a.te) > Real{0}) {
            incident.channels = {te0, 0};
            incident.amplitudes = {a.te, {}};
            incident.count = 1;
        } else if (std::abs(a.tm) > Real{0}) {
            incident.channels = {tm0, 0};
            incident.amplitudes = {a.tm, {}};
            incident.count = 1;
        }
        plan.incidents.push_back(incident);
    }
    return plan;
}

struct DiffractionOrderPower { Real R{}; Real T{}; };

struct ScatteringMatrixView {
    const Matrix& R;
    const Matrix& T;
    bool centralColumns{};
    // Compact spectra store only TE/TM incidence and flux-carrying rows.
    std::vector<std::size_t> reflectedRows{}, transmittedRows{};

    [[nodiscard]] DiffractionOrderPower orderPower(
        const IncidentChannelPlan& incident,
        const FluxWeights& weights,
        std::size_t te,
        std::size_t tm,
        Real incidentFlux) const {
        Complex rTe{}, rTm{}, tTe{}, tTm{};
        for (std::size_t i = 0; i < incident.count; ++i) {
            const auto col = centralColumns ? incident.channels[i] / (tm - te) : incident.channels[i];
            const auto amp = incident.amplitudes[i];
            const auto amplitude = [&](const Matrix& block, const auto& rows, std::size_t channel) {
                const auto row = rows.empty() ? channel : rows[channel];
                return row == block.rows() ? Complex{} : block(row, col) * amp;
            };
            rTe += amplitude(R, reflectedRows, te);
            rTm += amplitude(R, reflectedRows, tm);
            tTe += amplitude(T, transmittedRows, te);
            tTm += amplitude(T, transmittedRows, tm);
        }
        return {
            (std::norm(rTe) * weights.reflected[te] +
             std::norm(rTm) * weights.reflected[tm]) / incidentFlux,
            (std::norm(tTe) * weights.transmitted[te] +
             std::norm(tTm) * weights.transmitted[tm]) / incidentFlux};
    }
};

template <bool IncludeOrders>
[[nodiscard]] std::vector<DiffractionOutput<IncludeOrders>> efficienciesFromScattering(
    std::size_t N,
    std::size_t center,
    const std::vector<Polarization>& polarizations,
    const SpectrumSolvePlan& plan,
    const ScatteringMatrixView& scattering,
    const FluxWeights& weights) {
    std::vector<DiffractionOutput<IncludeOrders>> out;
    out.reserve(polarizations.size());
    for (const auto& incident : plan.incidents) {
        Real incidentFlux = 0.0;
        for (std::size_t i = 0; i < incident.count; ++i) {
            incidentFlux += std::norm(incident.amplitudes[i]) *
                weights.incident[incident.channels[i]];
        }
        if (!(incidentFlux > Real{0}) || !std::isfinite(incidentFlux)) {
            throw std::domain_error("diffraction efficiency requires positive finite incident power");
        }
        DiffractionOutput<IncludeOrders> result;
        if constexpr (IncludeOrders) {
            result.R.resize(N);
            result.T.resize(N);
        }
        for (std::size_t order = 0; order < N; ++order) {
            const auto power = scattering.orderPower(
                incident, weights, order, N + order, incidentFlux);
            if constexpr (IncludeOrders) {
                result.R[order] = power.R;
                result.T[order] = power.T;
            }
            result.rTotal += power.R;
            result.tTotal += power.T;
            if (order == center) {
                result.R0 = power.R;
                result.T0 = power.T;
            }
        }
        result.conservation = result.rTotal + result.tTotal;
        out.push_back(std::move(result));
    }
    return out;
}

template <bool IncludeOrders>
[[nodiscard]] std::vector<DiffractionOutput<IncludeOrders>> computeStackEfficienciesImpl(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations,
    const SMatrix* precomputed) {
    if (media.size() < 2) {
        throw std::invalid_argument("efficiency stack solve expects at least two media");
    }
    const std::size_t N = checkedHarmonicCount(
        harmonicCount, centerIdx, "efficiency stack solve received invalid harmonic indices");
    const std::size_t block = 2 * N;
    const SMatrix owned = precomputed != nullptr ? SMatrix{}
        : observableScattering(media, static_cast<std::size_t>(centerIdx), false);
    const SMatrix& S = precomputed != nullptr ? *precomputed : owned;
    const bool compact = !precomputed && S.S12.empty() && S.S22.empty();
    const auto columns = compact ? 2u : block;
    if (S.S11.rows() != block || S.S11.cols() != columns ||
        S.S21.rows() != block || S.S21.cols() != columns ||
        (!compact && (S.S12.rows() != block || S.S12.cols() != block ||
                      S.S22.rows() != block || S.S22.cols() != block))) {
        throw std::invalid_argument("scattering matrix does not match the harmonic basis");
    }
    const FluxWeights weights = makeFluxWeights(media, block);
    const SpectrumSolvePlan plan = makeSpectrumSolvePlan(
        polarizations,
        static_cast<std::size_t>(centerIdx),
        N + static_cast<std::size_t>(centerIdx));
    // If interface elimination overflows, solve the requested columns using full continuity equations.
    if (requiresStackAmplitudeSolve(S)) {
        PreparedStack direct;
        direct.media = media;
        direct.totalHarmonics = static_cast<int>(N);
        direct.centerIdx = centerIdx;
        std::vector<DiffractionOutput<IncludeOrders>> stable;
        stable.reserve(polarizations.size());
        for (const Polarization pol : polarizations) {
            const StackAmplitudes amplitudes = solveStackAmplitudes(direct, pol);
            DiffractionOutput<IncludeOrders> result;
            if constexpr (IncludeOrders) {
                result.R.resize(N);
                result.T.resize(N);
            }
            const PolarizationAmplitudes input = polarizationAmplitudes(pol);
            Real incidentFlux =
                std::norm(input.te) * weights.incident[static_cast<std::size_t>(centerIdx)] +
                std::norm(input.tm) * weights.incident[N + static_cast<std::size_t>(centerIdx)];
            if (!(incidentFlux > Real{0}) || !std::isfinite(incidentFlux)) {
                throw std::domain_error("diffraction efficiency requires positive finite incident power");
            }
            for (std::size_t order = 0; order < N; ++order) {
                const Real R =
                    (std::norm(amplitudes.reflected(order, 0)) * weights.reflected[order] +
                     std::norm(amplitudes.reflected(N + order, 0)) * weights.reflected[N + order]) /
                    incidentFlux;
                const Real T =
                    (std::norm(amplitudes.transmitted(order, 0)) * weights.transmitted[order] +
                     std::norm(amplitudes.transmitted(N + order, 0)) * weights.transmitted[N + order]) /
                    incidentFlux;
                if constexpr (IncludeOrders) {
                    result.R[order] = R;
                    result.T[order] = T;
                }
                result.rTotal += R;
                result.tTotal += T;
                if (order == static_cast<std::size_t>(centerIdx)) {
                    result.R0 = R;
                    result.T0 = T;
                }
            }
            result.conservation = result.rTotal + result.tTotal;
            stable.push_back(std::move(result));
        }
        return stable;
    }
    return efficienciesFromScattering<IncludeOrders>(
        N,
        static_cast<std::size_t>(centerIdx),
        polarizations,
        plan,
        ScatteringMatrixView{S.S11, S.S21, compact},
        weights);
}

}

std::vector<DiffractionResult> detail::selectedEfficiencies(
    const std::vector<LayerModes>& media, int harmonicCount, int centerIdx,
    const std::vector<Polarization>& polarizations, const SMatrix& selected,
    const std::vector<std::size_t>& reflected, const std::vector<std::size_t>& transmitted) {
    const auto n = checkedHarmonicCount(harmonicCount, centerIdx, "invalid selected spectrum basis");
    const auto center = static_cast<std::size_t>(centerIdx);
    const auto rowMap = [n](const Matrix& block, const auto& channels) {
        if (block.cols() != 2 || block.rows() != channels.size())
            throw std::invalid_argument("selected spectrum requires two incident columns and matching output rows");
        std::vector<std::size_t> rows(2*n, block.rows());
        for (std::size_t i = 0; i < channels.size(); ++i) rows.at(channels[i]) = i;
        return rows;
    };
    if (media.size() < 2) throw std::invalid_argument("selected spectrum requires two exterior media");
    const ScatteringMatrixView view{selected.S11, selected.S21, true,
        rowMap(selected.S11, reflected), rowMap(selected.S21, transmitted)};
    return efficienciesFromScattering<true>(n, center, polarizations,
        makeSpectrumSolvePlan(polarizations, center, n + center), view, makeFluxWeights(media, 2*n));
}

bool requiresStackAmplitudeSolve(const SMatrix& smatrix) {
    for (const Matrix* block : {&smatrix.S11, &smatrix.S21}) {
        for (const Complex value : block->data()) {
            // Avoid hypot for the common case without squaring large values.
            if (std::abs(value.real()) <= Real{5e7} && std::abs(value.imag()) <= Real{5e7}) continue;
            if (!isFinite(value) || std::abs(value) > Real{1e8}) return true;
        }
    }
    return false;
}

SMatrix selectScatteringPorts(const SMatrix& s, const std::vector<std::size_t>& topIn,
    const std::vector<std::size_t>& bottomIn, const std::vector<std::size_t>& topOut,
    const std::vector<std::size_t>& bottomOut) {
    const auto select = [](const Matrix& m, const auto& rows, const auto& cols) {
        const auto check = [](const auto& ids, std::size_t size) {
            std::vector<bool> used(size);
            for (auto i : ids) {
                if (i >= size || used[i]) throw std::invalid_argument("port indices must be distinct and in range");
                used[i] = true;
            }
        };
        check(rows,m.rows()); check(cols,m.cols());
        Matrix out(rows.size(),cols.size());
        for (std::size_t r=0;r<rows.size();++r) for (std::size_t c=0;c<cols.size();++c) out(r,c)=m(rows[r],cols[c]);
        return out;
    };
    return {select(s.S11,topOut,topIn),select(s.S12,topOut,bottomIn),
            select(s.S21,bottomOut,topIn),select(s.S22,bottomOut,bottomIn)};
}

SMatrix cascadeSelectedPorts(const SMatrix& a, const SMatrix& b) {
    const auto down = a.S21.rows(), up = a.S12.cols();
    if (a.S22.rows()!=down || a.S22.cols()!=up || b.S11.rows()!=up || b.S11.cols()!=down ||
        b.S21.cols()!=down || b.S12.rows()!=up || a.S11.rows()!=a.S12.rows() ||
        a.S11.cols()!=a.S21.cols() || b.S22.rows()!=b.S21.rows() || b.S22.cols()!=b.S12.cols())
        throw std::invalid_argument("selected scattering ports have incompatible dimensions");
    return cascadePortBlocks(a, b, false);
}

struct ThicknessScatteringPlan::Data {
    struct Interface {
        SMatrix dense;
        std::vector<LocalSMatrix> local;
    };
    Real wavelengthUm{};
    std::size_t harmonics{};
    std::vector<LayerModes> propagation;
    std::vector<LayerModes> conductorMedia;
    std::vector<Interface> interfaces;
    bool checkFullResponse{};
    std::unique_ptr<MirrorScatteringPlan> mirror;
};

ThicknessScatteringPlan::ThicknessScatteringPlan(
    const std::vector<LayerModes>& media, Real wavelengthUm) {
    requirePositive(wavelengthUm, "prepared stack wavelength");
    if (media.size() < 2) {
        throw std::invalid_argument("prepared stack requires two exterior media");
    }
    auto data = std::make_shared<Data>();
    data->wavelengthUm = wavelengthUm;
    data->harmonics = layerHarmonicCount(media.front());
    for (const auto& layer : media) {
        if (layer.scattering && !layer.conductor) {
            throw std::invalid_argument(
                "prepared thickness solves require a thickness model for custom scattering layers");
        }
        if (layerHarmonicCount(layer) != data->harmonics ||
            layer.gamma.size() != 4 * data->harmonics) {
            throw std::invalid_argument("prepared stack modal dimensions must match");
        }
    }
    data->propagation.resize(media.size() - 2);
    for (std::size_t i = 1; i + 1 < media.size(); ++i) {
        data->propagation[i - 1].gamma = media[i].gamma;
    }
    if (std::any_of(media.begin(),media.end(),[](const auto& layer) { return bool(layer.conductor); })) {
        if (media.front().conductor || media.back().conductor)
            throw std::invalid_argument("prepared exterior ports must be ordinary media");
        data->conductorMedia = media;
        // Normalize textures extracted from a different touching run before
        // caching the interfaces of this profile.
        for (auto& layer : data->conductorMedia) if (layer.conductor)
            updateConductorPropagation(layer,layer.conductor->propagationThicknessUm);
        connectConductorLayers(data->conductorMedia);
        data->interfaces.resize(media.size()-1);
        for (std::size_t i=0;i+1<media.size();++i)
            data->interfaces[i].dense = interfaceSmatrix(data->conductorMedia[i],data->conductorMedia[i+1]);
        mData = std::move(data);
        return;
    }
    if (std::all_of(media.begin(),media.end(),[](const auto& layer) { return bool(layer.mirrorPorts); })) {
        data->mirror=std::make_unique<MirrorScatteringPlan>(media);
        mData=std::move(data);
        return;
    }
    data->interfaces.resize(media.size() - 1);
    for (std::size_t i = 0; i + 1 < media.size(); ++i) {
        auto& interface = data->interfaces[i];
        if (isUniformTmm(media[i]) && isUniformTmm(media[i + 1])) {
            interface.local.reserve(data->harmonics);
            for (std::size_t h = 0; h < data->harmonics; ++h) {
                interface.local.push_back(localInterfaceSmatrix(media[i], media[i + 1], h));
            }
        } else {
            interface.dense = interfaceSmatrix(media[i], media[i + 1]);
            if (requiresStackAmplitudeSolve(interface.dense)) data->checkFullResponse = true;
        }
    }
    mData = std::move(data);
}

std::size_t ThicknessScatteringPlan::layerCount() const noexcept {
    return mData->propagation.size();
}

TruncatedScattering ThicknessScatteringPlan::evaluateTruncated(const std::vector<Real>& heights, Real cutoff) const {
    const auto& data=*mData;
    if (heights.size()!=layerCount() || !std::isfinite(cutoff) || cutoff<0 || cutoff>=1)
        throw std::invalid_argument("truncation needs matching thicknesses and 0 <= cutoff < 1");
    if (!data.conductorMedia.empty()) {
        if (cutoff != 0)
            throw std::invalid_argument("conductor aperture truncation requires Cutoff=0");
        return {evaluate(heights), std::vector<std::size_t>(layerCount(),2*data.harmonics),
            std::vector<std::size_t>(layerCount(),2*data.harmonics), cutoff};
    }
    if (data.mirror) {
        auto propagation=data.propagation;
        for (std::size_t i=0; i<heights.size(); ++i) updateLayerPropagation(propagation[i],heights[i],data.wavelengthUm);
        return data.mirror->evaluate(propagation,cutoff);
    }
    const auto n=2*data.harmonics, count=heights.size()+2;
    std::vector<std::vector<std::size_t>> down(count),up(count);
    std::vector<std::vector<Complex>> phases(count);
    for(std::size_t i=0;i<count;++i) {
        if(i>0 && i+1<count) {
            if(!std::isfinite(heights[i-1]) || heights[i-1]<0) throw std::invalid_argument("invalid thickness");
            phases[i].resize(2*n);
            for(std::size_t j=0;j<2*n;++j) {
                phases[i][j]=boundedExp(iu*twoPi/data.wavelengthUm*heights[i-1]*
                    (j<n?data.propagation[i-1].gamma[j]:-data.propagation[i-1].gamma[j]));
                if(cutoff==0 || std::abs(phases[i][j])>=cutoff) (j<n?down[i]:up[i]).push_back(j%n);
            }
        } else for(std::size_t j=0;j<n;++j) {down[i].push_back(j);up[i].push_back(j);}
    }
    TruncatedScattering out; out.cutoff=cutoff;
    for(std::size_t i=1;i+1<count;++i) {out.retainedDown.push_back(down[i].size());out.retainedUp.push_back(up[i].size());}
    for(std::size_t i=0;i+1<count;++i) {
        const auto& entry=data.interfaces[i];
        SMatrix dense=entry.dense;
        if(!entry.local.empty()) {
            dense={Matrix(n,n),Matrix(n,n),Matrix(n,n),Matrix(n,n)};
            for(std::size_t h=0;h<data.harmonics;++h) {
                setGlobalBlock(dense.S11,entry.local[h].S11,h,data.harmonics);
                setGlobalBlock(dense.S12,entry.local[h].S12,h,data.harmonics);
                setGlobalBlock(dense.S21,entry.local[h].S21,h,data.harmonics);
                setGlobalBlock(dense.S22,entry.local[h].S22,h,data.harmonics);
            }
        }
        auto next=selectScatteringPorts(dense,down[i],up[i+1],up[i],down[i+1]);
        out.scattering=i==0?std::move(next):cascadeSelectedPorts(out.scattering,next);
        if(i+2<count) {
            auto& s=out.scattering;
            for(std::size_t c=0;c<s.S12.cols();++c) for(std::size_t r=0;r<s.S12.rows();++r) s.S12(r,c)*=phases[i+1][n+up[i+1][c]];
            for(std::size_t r=0;r<s.S21.rows();++r) for(std::size_t c=0;c<s.S21.cols();++c) s.S21(r,c)*=phases[i+1][down[i+1][r]];
            for(std::size_t r=0;r<s.S22.rows();++r) for(std::size_t c=0;c<s.S22.cols();++c)
                s.S22(r,c)*=phases[i+1][down[i+1][r]]*phases[i+1][n+up[i+1][c]];
        }
    }
    return out;
}

SMatrix ThicknessScatteringPlan::evaluate(const std::vector<Real>& thicknessesUm) const {
    std::vector<Complex> heights;
    heights.reserve(thicknessesUm.size());
    for (const Real h : thicknessesUm) {
        if (!std::isfinite(h) || h < 0) throw std::invalid_argument("thickness must be finite and nonnegative");
        heights.emplace_back(h);
    }
    return evaluateComplex(heights);
}

SMatrix ThicknessScatteringPlan::evaluateComplex(const std::vector<Complex>& thicknessesUm) const {
    return std::move(*evaluateImpl(thicknessesUm,nullptr));
}

std::optional<SMatrix> ThicknessScatteringPlan::tryEvaluateSelected(const std::vector<Real>& thicknessesUm,
    const std::vector<std::size_t>& topIn,const std::vector<std::size_t>& bottomIn,
    const std::vector<std::size_t>& topOut,const std::vector<std::size_t>& bottomOut) const {
    std::vector<Complex> heights;
    heights.reserve(thicknessesUm.size());
    for (const auto h:thicknessesUm) {
        if (!std::isfinite(h) || h<0) throw std::invalid_argument("thickness must be finite and nonnegative");
        heights.emplace_back(h);
    }
    const std::array<const std::vector<std::size_t>*,4> selection{&topIn,&bottomIn,&topOut,&bottomOut};
    for (const auto* indices:selection) {
        std::vector<bool> used(2*mData->harmonics);
        for (const auto i:*indices) {
            if (i>=used.size() || used[i]) throw std::invalid_argument("port indices must be distinct and in range");
            used[i]=true;
        }
    }
    return evaluateImpl(heights,&selection);
}

std::optional<SMatrix> ThicknessScatteringPlan::evaluateImpl(const std::vector<Complex>& thicknessesUm,
    const std::array<const std::vector<std::size_t>*,4>* selection) const {
    const auto& data = *mData;
    if (thicknessesUm.size() != layerCount()) {
        throw std::invalid_argument("thickness vector must match the prepared finite-layer count");
    }
    const auto project=[&](SMatrix result) -> std::optional<SMatrix> {
        if (!selection) return result;
        if (requiresStackAmplitudeSolve(result)) return std::nullopt;
        return selectScatteringPorts(result,*(*selection)[0],*(*selection)[1],*(*selection)[2],*(*selection)[3]);
    };
    if (!data.conductorMedia.empty()) {
        auto media = data.conductorMedia;
        for (std::size_t i=0;i<thicknessesUm.size();++i) {
            requireFinite(thicknessesUm[i], "complex thickness");
            auto& layer = media[i+1];
            if (layer.conductor) updateConductorPropagation(layer,thicknessesUm[i]);
            else {
                for (auto& gamma : layer.gamma) gamma *= thicknessesUm[i];
                updateLayerPropagation(layer,Real{1},data.wavelengthUm);
            }
        }
        connectConductorLayers(media);
        SMatrix result = data.interfaces.front().dense;
        for (std::size_t i=1;i+1<media.size();++i) {
            if (media[i].scattering) result = fullStarProduct(result,*media[i].scattering,true);
            else appendModalPropagation(result,media[i]);
            result = fullStarProduct(result,data.interfaces[i].dense,true);
        }
        return project(std::move(result));
    }
    auto propagation = data.propagation; // gamma only, no dense eigenvector copies
    for (std::size_t i = 0; i < propagation.size(); ++i) {
        if (!isFinite(thicknessesUm[i])) throw std::invalid_argument("complex thickness must be finite");
        for (auto& gamma : propagation[i].gamma) gamma *= thicknessesUm[i];
        updateLayerPropagation(propagation[i], Real{1}, data.wavelengthUm);
    }
    if (data.mirror) return project(data.mirror->evaluate(propagation).scattering);
    if (selection && std::all_of(data.interfaces.begin(),data.interfaces.end(),
            [](const auto& interface) {return !interface.local.empty();})) {
        const auto& ti=*(*selection)[0];const auto& bi=*(*selection)[1];
        const auto& to=*(*selection)[2];const auto& bo=*(*selection)[3];
        SMatrix selected{Matrix(to.size(),ti.size()),Matrix(to.size(),bi.size()),
            Matrix(bo.size(),ti.size()),Matrix(bo.size(),bi.size())};
        const auto n=data.harmonics;
        std::vector<bool> active(n);
        for (auto c:ti) active[c%n]=true;
        for (auto c:bi) active[c%n]=true;
        for (std::size_t h=0;h<n;++h) if (active[h]) {
            auto local=data.interfaces.front().local[h];
            for (std::size_t i=1;i<data.interfaces.size();++i) {
                local=localStarProduct(local,localPropagationSmatrix(propagation[i-1],h,n));
                local=localStarProduct(local,data.interfaces[i].local[h]);
            }
            for (const auto* block:{&local.S11,&local.S12,&local.S21,&local.S22})
                for (auto value:*block) if (!isFinite(value) || std::abs(value)>Real{1e8}) return std::nullopt;
            const auto store=[&](Matrix& target,const Block2& block,const auto& rows,const auto& columns) {
                for (std::size_t r=0;r<rows.size();++r) if (rows[r]%n==h)
                    for (std::size_t c=0;c<columns.size();++c) if (columns[c]%n==h)
                        target(r,c)=block[2*(rows[r]/n)+columns[c]/n];
            };
            store(selected.S11,local.S11,to,ti);store(selected.S12,local.S12,to,bi);
            store(selected.S21,local.S21,bo,ti);store(selected.S22,local.S22,bo,bi);
        }
        return selected;
    }
    SMatrix result;
    bool initialized = false,unstable=false;
    // Large fixed interface coefficients require checking all incident columns
    // of S11 and S21 before projecting. S12/S22 never feed back after the last join.
    const bool full = selection && data.checkFullResponse;
    std::vector<std::size_t> all;
    if (selection && !full) for (std::size_t i=0;i<2*data.harmonics;++i) all.push_back(i);
    const auto append = [&](const SMatrix& next,bool terminal,bool local) {
        if (unstable) return;
        if (selection && terminal && initialized && (*selection)[1]->empty() &&
            (full || !computationOptions().scatteringMemory.budgetBytes)) {
            if (!full && local && requiresStackAmplitudeSolve(next)) {unstable=true;return;}
            // No incident columns from below. Keep the last interface by reference
            // and restrict its transmitted rows only after the internal solve.
            result = cascadePortBlocks(std::move(result),next,false,true);
            if (!full) {
                const auto& rows=*(*selection)[3];
                Matrix transmitted(rows.size(),result.S21.cols());
                for (std::size_t r=0; r<rows.size(); ++r)
                    for (std::size_t c=0; c<transmitted.cols(); ++c)
                        transmitted(r,c)=result.S21(rows[r],c);
                result.S21=std::move(transmitted);
                result.S22=Matrix(rows.size(),0);
                unstable=requiresStackAmplitudeSolve(result);
            }
        } else if (!selection || full) {
            result = initialized ? fullStarProduct(result,next) : next;
        } else {
            if (local && requiresStackAmplitudeSolve(next)) {unstable=true;return;}
            if (initialized && !terminal) result=cascadePortBlocks(result,next,false);
            else {
                auto projected=selectScatteringPorts(next,initialized?all:*(*selection)[0],
                    terminal?*(*selection)[1]:all,initialized?all:*(*selection)[2],terminal?*(*selection)[3]:all);
                result=initialized?cascadePortBlocks(result,projected,false):std::move(projected);
            }
            unstable=requiresStackAmplitudeSolve(result);
        }
        initialized = true;
    };
    const std::size_t N = data.harmonics;
    for (std::size_t pos = 0; pos < data.interfaces.size();) {
        if (data.interfaces[pos].local.empty()) {
            if (pos != 0 && !unstable) appendModalPropagation(result, propagation[pos - 1]);
            append(data.interfaces[pos].dense,pos+1==data.interfaces.size(),false);
            ++pos;
            continue;
        }
        std::size_t end = pos + 1;
        while (end < data.interfaces.size() && !data.interfaces[end].local.empty()) ++end;
        SMatrix segment{Matrix(2*N, 2*N), Matrix(2*N, 2*N),
                        Matrix(2*N, 2*N), Matrix(2*N, 2*N)};
        for (std::size_t h = 0; h < N; ++h) {
            auto local = pos == 0 ? identityLocalSmatrix()
                : localPropagationSmatrix(propagation[pos - 1], h, N);
            for (std::size_t i = pos; i < end; ++i) {
                local = localStarProduct(local, data.interfaces[i].local[h]);
                if (i + 1 < end) {
                    local = localStarProduct(local, localPropagationSmatrix(propagation[i], h, N));
                }
            }
            setGlobalBlock(segment.S11, local.S11, h, N);
            setGlobalBlock(segment.S12, local.S12, h, N);
            setGlobalBlock(segment.S21, local.S21, h, N);
            setGlobalBlock(segment.S22, local.S22, h, N);
        }
        append(segment,end==data.interfaces.size(),true);
        pos = end;
    }
    if (unstable) return std::nullopt;
    if (full) return project(std::move(result));
    return result;
}

SMatrix cascadeSMatrix(const SMatrix& upper, const SMatrix& lower) {
    return fullStarProduct(upper, lower, true);
}

SMatrix repeatSMatrix(SMatrix cell, std::uint64_t repetitions) {
    const auto n = cell.S11.rows();
    for (const auto* block : {&cell.S11, &cell.S12, &cell.S21, &cell.S22}) {
        if (n == 0 || block->rows() != n || block->cols() != n)
            throw std::invalid_argument("repeated cell requires matching nonempty square S blocks");
        for (const auto value : block->data()) requireFinite(value, "S matrix entry");
    }
    if (repetitions == 0) return {Matrix(n,n), Matrix::identity(n), Matrix::identity(n), Matrix(n,n)};
    if (repetitions == 1) return cell;
    auto result = cell;
    for (auto bit = std::bit_floor(repetitions) >> 1; bit; bit >>= 1) {
        result = cascadeSMatrix(result, result);
        if (repetitions & bit) result = cascadeSMatrix(result, cell);
    }
    return result;
}

GMatrix sMatrixToGMatrix(const SMatrix& smatrix) {
    for (const Matrix* block : {&smatrix.S11, &smatrix.S12, &smatrix.S21, &smatrix.S22})
        for (const auto value : block->data()) requireFinite(value, "S matrix entry");
    const std::size_t n3 = smatrix.S11.rows();
    const std::size_t n1 = smatrix.S11.cols();
    if (smatrix.S12.rows() != n3 || smatrix.S21.cols() != n1 ||
        smatrix.S22.rows() != smatrix.S21.rows() ||
        smatrix.S22.cols() != smatrix.S12.cols()) {
        throw std::invalid_argument("S matrix block dimensions are inconsistent");
    }
    const std::size_t n2 = smatrix.S12.cols();
    const std::size_t n4 = smatrix.S21.rows();
    GMatrix out;
    out.n1 = n1;
    out.n2 = n2;
    out.n3 = n3;
    out.n4 = n4;
    out.G1 = Matrix::zeros(n3 + n4, n1 + n4);
    out.G2 = Matrix::zeros(n3 + n4, n3 + n2);
    // G1 = [ S(:,1:n1), [0; -I] ]
    out.G1.setBlock(0, 0, smatrix.S11);
    out.G1.setBlock(n3, 0, smatrix.S21);
    out.G1.setBlock(n3, n1, Matrix::scaledIdentity(n4, {-1.0, 0.0}));
    // G2 = [ [I; 0], -S(:,n1+1:n1+n2) ]
    out.G2.setBlock(0, 0, Matrix::scaledIdentity(n3, {1.0, 0.0}));
    out.G2.setBlock(0, n3, scale({-1.0, 0.0}, smatrix.S12));
    out.G2.setBlock(n3, n3, scale({-1.0, 0.0}, smatrix.S22));
    return out;
}

namespace {

void validateGMatrix(const GMatrix& g) {
    if (g.G1.rows() != g.G2.rows() || g.n1 > g.G1.cols() ||
        g.n4 != g.G1.cols() - g.n1 || g.n3 > g.G2.cols() ||
        g.n2 != g.G2.cols() - g.n3) {
        throw std::invalid_argument("G matrix dimensions do not match metadata");
    }
    for (const Matrix* block : {&g.G1, &g.G2})
        for (const auto value : block->data()) requireFinite(value, "G matrix entry");
}

std::vector<Complex> translationPhases(const std::vector<HarmonicIndex>& orders,
    Vec2 shift, Vec2 period, std::size_t channels) {
    requirePositive(period.x, "translation period_x");
    requirePositive(period.y, "translation period_y");
    if (!std::isfinite(shift.x) || !std::isfinite(shift.y))
        throw std::invalid_argument("translation displacement must be finite");
    if (orders.empty() || channels == 0 || channels % orders.size() != 0 ||
        channels / orders.size() > 2)
        throw std::invalid_argument("translation requires N scalar or 2N polarization channels on a common harmonic basis");
    // Reduce physical displacements before dividing, avoiding overflow and
    // making a whole-period translation exactly the identity.
    const Real dx = std::remainder(shift.x, period.x) / period.x;
    const Real dy = std::remainder(shift.y, period.y) / period.y;
    std::set<std::pair<int,int>> unique;
    std::vector<Complex> phases(channels);
    for (std::size_t i = 0; i < orders.size(); ++i) {
        const auto h = orders[i];
        if (!unique.emplace(h.m,h.n).second)
            throw std::invalid_argument("translation harmonic orders must be distinct");
        phases[i] = std::exp(iu * twoPi * (Real(h.m) * dx + Real(h.n) * dy));
    }
    for (std::size_t i = orders.size(); i < channels; ++i) phases[i] = phases[i-orders.size()];
    return phases;
}

void equilibrateConstraints(std::initializer_list<Matrix*> blocks) {
    for (std::size_t r = 0; r < (*blocks.begin())->rows(); ++r) {
        Real largest{};
        for (const Matrix* block : blocks) {
            for (std::size_t c = 0; c < block->cols(); ++c) {
                const auto value = (*block)(r, c);
                largest = std::max({largest, std::abs(value.real()), std::abs(value.imag())});
            }
        }
        if (largest == 0) continue;
        for (Matrix* block : blocks)
            for (std::size_t c = 0; c < block->cols(); ++c) (*block)(r, c) /= largest;
    }
}

}

SMatrix translateSMatrix(SMatrix scattering,
    const std::vector<HarmonicIndex>& orders, Vec2 shiftUm, Vec2 periodUm) {
    const auto channels = scattering.S11.rows();
    const auto phases = translationPhases(orders, shiftUm, periodUm, channels);
    const std::array<Matrix*,4> blocks{&scattering.S11, &scattering.S12, &scattering.S21, &scattering.S22};
    for (const auto* block : blocks)
        if (block->rows() != channels || block->cols() != channels)
            throw std::invalid_argument("translation requires equal complete Fourier ports in all S blocks");
    for (std::size_t r = 0; r < channels; ++r)
        for (std::size_t c = 0; c < channels; ++c) {
            // V10 rettr: the four S blocks share the same D^-1 S D factor.
            const auto phase = std::conj(phases[r]) * phases[c];
            for (auto* block : blocks) {
                auto& value = block->data()[r * channels + c];
                requireFinite(value, "S matrix entry");
                value *= phase;
            }
        }
    return scattering;
}

GMatrix translateGMatrix(GMatrix constraints,
    const std::vector<HarmonicIndex>& orders, Vec2 shiftUm, Vec2 periodUm) {
    validateGMatrix(constraints);
    if (constraints.n1 != constraints.n2 || constraints.n1 != constraints.n3 ||
        constraints.n1 != constraints.n4)
        throw std::invalid_argument("translation requires equal complete Fourier ports in G constraints");
    const auto phases = translationPhases(orders, shiftUm, periodUm, constraints.n1);
    // G1 [top_in;bottom_out] = G2 [top_out;bottom_in]. Multiplying
    // columns by D preserves redundant/singular constraints without G->S.
    for (auto* block : {&constraints.G1, &constraints.G2})
        for (std::size_t r = 0; r < block->rows(); ++r) {
            auto* row = block->data().data() + r * block->cols();
            for (std::size_t c = 0; c < phases.size(); ++c) {
                row[c] *= phases[c];
                row[c + phases.size()] *= phases[c];
            }
        }
    return constraints;
}

GMatrix cascadeGMatrix(const GMatrix& upper, const GMatrix& lower) {
    validateGMatrix(upper);
    validateGMatrix(lower);
    if (upper.n4 != lower.n1 || upper.n2 != lower.n3)
        throw std::invalid_argument("G cascade requires matching internal port bases");
    const auto ru = upper.G1.rows(), rl = lower.G1.rows(), rows = ru + rl;
    Matrix internal(rows, upper.n4 + upper.n2);
    internal.setBlock(0, 0, upper.G1.block(0, upper.n1, ru, upper.n4));
    internal.setBlock(0, upper.n4, -upper.G2.block(0, upper.n3, ru, upper.n2));
    internal.setBlock(ru, 0, lower.G1.block(0, 0, rl, lower.n1));
    internal.setBlock(ru, upper.n4, -lower.G2.block(0, 0, rl, lower.n3));
    Matrix first(rows, upper.n1 + lower.n4), second(rows, upper.n3 + lower.n2);
    first.setBlock(0, 0, upper.G1.block(0, 0, ru, upper.n1));
    first.setBlock(ru, upper.n1, lower.G1.block(0, lower.n1, rl, lower.n4));
    second.setBlock(0, 0, upper.G2.block(0, 0, ru, upper.n3));
    second.setBlock(ru, upper.n3, lower.G2.block(0, lower.n3, rl, lower.n2));
    // Row equilibration preserves constraints and avoids arbitrary equation
    // units determining the numerical rank of the internal elimination.
    equilibrateConstraints({&internal, &first, &second});
    const Matrix eliminate = leftNullspace(internal);
    return {eliminate * first, eliminate * second, upper.n1, lower.n2, upper.n3, lower.n4};
}

SMatrix gMatrixToSMatrix(const GMatrix& gmatrix) {
    validateGMatrix(gmatrix);
    const std::size_t n1 = gmatrix.n1;
    const std::size_t n2 = gmatrix.n2;
    const std::size_t n3 = gmatrix.n3;
    const std::size_t n4 = gmatrix.n4;
    const std::size_t rows = gmatrix.G1.rows();

    Matrix left(rows, n3 + n4);
    left.setBlock(0, 0, gmatrix.G2.block(0, 0, rows, n3));
    left.setBlock(
        0,
        n3,
        scale({-1.0, 0.0}, gmatrix.G1.block(0, n1, rows, n4)));
    Matrix right(rows, n1 + n2);
    right.setBlock(0, 0, gmatrix.G1.block(0, 0, rows, n1));
    right.setBlock(
        0,
        n1,
        scale({-1.0, 0.0}, gmatrix.G2.block(0, n3, rows, n2)));
    if (!left.cols()) {
        if (maxAbs(right) != 0) throw std::runtime_error("G constraints restrict incident amplitudes");
        return {Matrix(n3, n1), Matrix(n3, n2), Matrix(n4, n1), Matrix(n4, n2)};
    }
    if (!rows) throw std::runtime_error("G constraints leave outgoing amplitudes undetermined");
    equilibrateConstraints({&left, &right});
    // Even with no incident columns, require a unique homogeneous solution.
    const auto solution = leastSquares(left, right.cols() ? right : Matrix(rows, 1));
    const Real tolerance = Real{256} * std::numeric_limits<Real>::epsilon() * std::max(rows, left.cols());
    if (solution.rank != left.cols() || solution.relativeResidual > tolerance)
        throw std::runtime_error("G constraints do not define a unique consistent scattering matrix");
    const Matrix& full = solution.coefficients;
    SMatrix out;
    out.S11 = full.block(0, 0, n3, n1);
    out.S12 = full.block(0, n1, n3, n2);
    out.S21 = full.block(n3, 0, n4, n1);
    out.S22 = full.block(n3, n1, n4, n2);
    return out;
}

Matrix sMatrixToTransferMatrix(const SMatrix& smatrix) {
    const std::size_t n = smatrix.S11.rows();
    if (n == 0 || !squarePorts(smatrix, n)) {
        throw std::invalid_argument(
            "S-to-transfer conversion requires non-empty square 2-port blocks");
    }
    // [a_bottom;b_bottom] = T [a_top;b_top]. Transmission S12,
    // rather than reflection S22, is the required pivot.
    const Matrix inverseTransmission=solveLinear(smatrix.S12,Matrix::identity(n));
    const Matrix lowerLeft=-(inverseTransmission*smatrix.S11);
    Matrix out(2*n,2*n);
    out.setBlock(0,0,smatrix.S21+smatrix.S22*lowerLeft);
    out.setBlock(0,n,smatrix.S22*inverseTransmission);
    out.setBlock(n,0,lowerLeft);out.setBlock(n,n,inverseTransmission);
    return out;
}

SMatrix transferMatrixToSMatrix(const Matrix& transfer) {
    if (transfer.rows() == 0 || transfer.rows() != transfer.cols() ||
        transfer.rows() % 2 != 0) {
        throw std::invalid_argument(
            "transfer-to-S conversion requires a non-empty even square matrix");
    }
    const std::size_t n = transfer.rows() / 2;
    const Matrix inverse22=solveLinear(transfer.block(n,n,n,n),Matrix::identity(n));
    const Matrix reflection=-(inverse22*transfer.block(n,0,n,n));
    return {reflection,inverse22,
        transfer.block(0,0,n,n)+transfer.block(0,n,n,n)*reflection,
        transfer.block(0,n,n,n)*inverse22};
}

BlochModeResult computeBlochModes(const SMatrix& cell) {
    const auto n=cell.S11.rows();
    if(!n) throw std::invalid_argument("empty Bloch cell");
    for(const Matrix* m:{&cell.S11,&cell.S12,&cell.S21,&cell.S22})
        if(m->rows()!=n||m->cols()!=n) throw std::invalid_argument("inconsistent Bloch cell ports");
    Matrix a(2*n,2*n),b(2*n,2*n);
    a.setBlock(0,0,cell.S21);a.setBlock(n,0,-cell.S11);a.setBlock(n,n,Matrix::identity(n));
    b.setBlock(0,0,Matrix::identity(n));b.setBlock(0,n,-cell.S22);b.setBlock(n,n,cell.S12);
    auto er=generalizedEig(a,b);
    BlochModeResult out;out.vectors=std::move(er.vectors);out.alpha=std::move(er.alpha);out.beta=std::move(er.beta);
    const Matrix av=a*out.vectors,bv=b*out.vectors;
    const Real normA=maxAbs(a)*Real(2*n),normB=maxAbs(b)*Real(2*n);
    for(std::size_t c=0;c<2*n;++c) {
        Real norm=0,residual=0;
        for(std::size_t r=0;r<2*n;++r) {
            norm+=std::norm(out.vectors(r,c));
            residual+=std::norm(out.beta[c]*av(r,c)-out.alpha[c]*bv(r,c));
        }
        const Real scale=(std::abs(out.beta[c])*normA+std::abs(out.alpha[c])*normB)*std::sqrt(norm);
        out.residuals.push_back(scale>0?std::sqrt(residual)/scale:std::numeric_limits<Real>::infinity());
        out.multipliers.push_back(out.beta[c]!=Complex{}?out.alpha[c]/out.beta[c]:Complex{std::numeric_limits<Real>::infinity(),0});
    }
    return out;
}

Matrix computePerfectBoundaryReflection(const LayerModes& terminatingLayer,
                                        PerfectBoundary boundary) {
    const std::size_t stateSize = layerStateSize(terminatingLayer);
    if (stateSize == 0 || stateSize % 2 != 0) {
        throw std::invalid_argument(
            "perfect-boundary termination requires an even nonzero state size");
    }
    const std::size_t modeCount = stateSize / 2;
    const Matrix modes = materializeModeMatrix(terminatingLayer);
    if (modes.rows() != stateSize || modes.cols() != stateSize) {
        throw std::invalid_argument(
            "terminating layer modal matrix has an incompatible shape");
    }
    std::size_t tangentialOffset{};
    switch (boundary) {
    case PerfectBoundary::PEC:
        tangentialOffset = 0;
        break;
    case PerfectBoundary::PMC:
        tangentialOffset = stateSize / 2;
        break;
    default:
        throw std::invalid_argument("unsupported perfect boundary type");
    }
    const Matrix down = modes.block(tangentialOffset, 0, modeCount, modeCount);
    const Matrix up = modes.block(
        tangentialOffset, modeCount, modeCount, modeCount);
    return solveLinear(up, scale({-1.0, 0.0}, down));
}

Matrix terminateSMatrixAtBottom(const SMatrix& smatrix,
                                const Matrix& bottomReflection) {
    const std::size_t n = smatrix.S11.rows();
    if (n == 0 || !squarePorts(smatrix, n) ||
        bottomReflection.rows() != n || bottomReflection.cols() != n) {
        throw std::invalid_argument(
            "bottom termination requires matching square S-matrix ports");
    }
    // c = R (S21 a + S22 c), hence
    // b = S11 a + S12 (I - R S22)^(-1) R S21 a.
    const Matrix feedback = Matrix::identity(n) - bottomReflection * smatrix.S22;
    const Matrix injected = bottomReflection * smatrix.S21;
    const Matrix bottomResponse = solveLinear(feedback, injected);
    return smatrix.S11 + smatrix.S12 * bottomResponse;
}

SMatrix computeStackSmatrix(const std::vector<LayerModes>& media) {
    return stackToFullSmatrix(media);
}

std::vector<DiffractionResult> computeStackEfficienciesForPolarizations(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations) {
    return computeStackEfficienciesImpl<true>(
        media, harmonicCount, centerIdx, polarizations, nullptr);
}

std::vector<DiffractionResult> computeStackEfficienciesForPolarizations(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations,
    const SMatrix& smatrix) {
    return computeStackEfficienciesImpl<true>(
        media, harmonicCount, centerIdx, polarizations, &smatrix);
}

std::vector<DiffractionTotals> computeStackTotalsForPolarizations(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations) {
    return computeStackEfficienciesImpl<false>(
        media, harmonicCount, centerIdx, polarizations, nullptr);
}

std::vector<DiffractionTotals> computeStackTotalsForPolarizations(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations,
    const SMatrix& smatrix) {
    return computeStackEfficienciesImpl<false>(
        media, harmonicCount, centerIdx, polarizations, &smatrix);
}

SpectrumThermalChannels computeStackTotalsAndTopDirectionalThermalChannels(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx,
    const std::vector<Polarization>& polarizations) {
    const auto harmonics = checkedHarmonicCount(harmonicCount, centerIdx,
        "combined spectrum/thermal solve received invalid harmonic indices");
    if (media.size() < 2 || layerHarmonicCount(media.front()) != harmonics)
        throw std::invalid_argument("combined spectrum/thermal stack dimensions do not match harmonics");
    const SMatrix smatrix = observableScattering(media, static_cast<std::size_t>(centerIdx), true);
    return {
        computeStackTotalsForPolarizations(
            media, harmonicCount, centerIdx, polarizations, smatrix),
        computeTopDirectionalThermalChannelsImpl(media, smatrix)};
}

ZeroOrderAmplitudes computeZeroOrderAmplitudes(
    const std::vector<LayerModes>& media,
    int harmonicCount,
    int centerIdx) {
    const std::size_t N = checkedHarmonicCount(
        harmonicCount, centerIdx,
        "zero-order amplitude solve received invalid harmonic indices");
    const SMatrix S = observableScattering(media, static_cast<std::size_t>(centerIdx), false);
    const std::size_t te0 = static_cast<std::size_t>(centerIdx);
    const std::size_t tm0 = N + te0;
    const bool compact = S.S12.empty() && S.S22.empty();
    const auto lastColumn = compact ? 1u : tm0;
    if (S.S11.rows() <= tm0 || S.S21.rows() <= tm0 ||
        S.S11.cols() <= lastColumn || S.S21.cols() <= lastColumn) {
        throw std::invalid_argument("zero-order amplitude basis does not match the stack");
    }
    ZeroOrderAmplitudes out;
    out.R = Matrix(2, 2);
    out.T = Matrix(2, 2);
    const std::array<std::size_t, 2> rows{te0, tm0};
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 2; ++c) {
            const auto col = compact ? c : rows[c];
            out.R(r, c) = S.S11(rows[r], col);
            out.T(r, c) = S.S21(rows[r], col);
        }
    }
    return out;
}

TopDirectionalThermalChannels computeTopDirectionalThermalChannels(
    const std::vector<LayerModes>& media,
    const SMatrix& smatrix) {
    return computeTopDirectionalThermalChannelsImpl(media, smatrix);
}

namespace {
Matrix interpolateTable(const std::vector<Real> &x, const Matrix &v, const std::vector<Real> &points,
                        const std::string &method) {
    const auto n = x.size();
    std::vector<Real> h(n - 1);
    bool uniform = true;
    for (std::size_t j = 0; j + 1 < n; ++j) {
        h[j] = x[j + 1] - x[j];
        if (std::abs(h[j] - h[0]) > Real{1e-12} * std::abs(h[0]))
            uniform = false;
    }
    const bool cubic = method == "cubic" && uniform && n >= 3;
    const bool spline = (method == "spline" || (method == "cubic" && !uniform)) && n >= 3;
    const bool pchip = method == "pchip";
    const bool nearest = method == "nearest" || method == "nearest-up";
    const bool nearestLower = method == "nearest";
    const bool previous = method == "previous" || method == "zero";
    const bool next = method == "next";
    Matrix derivative;
    if (spline) {
        derivative = Matrix(n, v.cols());
        if (n == 3) {
            for (std::size_t c = 0; c < v.cols(); ++c) {
                const auto second =
                    Real{2} * ((v(2, c) - v(1, c)) / h[1] - (v(1, c) - v(0, c)) / h[0]) / (h[0] + h[1]);
                for (std::size_t j = 0; j < n; ++j)
                    derivative(j, c) = second;
            }
        } else {
            BandMatrix system(n, 2, 2);
            Matrix rhs(n, v.cols());
            system(0, 0) = -h[1];
            system(0, 1) = h[0] + h[1];
            system(0, 2) = -h[0];
            system(n - 1, n - 3) = -h[n - 2];
            system(n - 1, n - 2) = h[n - 3] + h[n - 2];
            system(n - 1, n - 1) = -h[n - 3];
            for (std::size_t j = 1; j + 1 < n; ++j) {
                system(j, j - 1) = h[j - 1];
                system(j, j) = 2 * (h[j - 1] + h[j]);
                system(j, j + 1) = h[j];
                for (std::size_t c = 0; c < v.cols(); ++c)
                    rhs(j, c) =
                        Real{6} * ((v(j + 1, c) - v(j, c)) / h[j] - (v(j, c) - v(j - 1, c)) / h[j - 1]);
            }
            derivative = solveLinear(system, rhs);
        }
    } else if (pchip) {
        derivative = Matrix(n, v.cols());
        const auto endpoint = [](Real a, Real b, Real da, Real db) {
            Real d = ((2 * a + b) * da - a * db) / (a + b);
            if (d * da <= 0)
                return Real{0};
            if (da * db < 0 && std::abs(d) > 3 * std::abs(da))
                return 3 * da;
            return d;
        };
        std::vector<Real> slope(n - 1), d(n);
        for (std::size_t c = 0; c < v.cols(); ++c)
            for (int part = 0; part < 2; ++part) {
                for (std::size_t j = 0; j + 1 < n; ++j) {
                    auto z = (v(j + 1, c) - v(j, c)) / h[j];
                    slope[j] = part ? z.imag() : z.real();
                }
                if (n == 2)
                    d[0] = d[1] = slope[0];
                else {
                    d[0] = endpoint(h[0], h[1], slope[0], slope[1]);
                    d[n - 1] = endpoint(h[n - 2], h[n - 3], slope[n - 2], slope[n - 3]);
                    for (std::size_t j = 1; j + 1 < n; ++j) {
                        if (slope[j - 1] * slope[j] <= 0)
                            d[j] = 0;
                        else {
                            const Real w1 = 2 * h[j] + h[j - 1], w2 = h[j] + 2 * h[j - 1];
                            d[j] = (w1 + w2) / (w1 / slope[j - 1] + w2 / slope[j]);
                        }
                    }
                }
                for (std::size_t j = 0; j < n; ++j)
                    if (part)
                        derivative(j, c).imag(d[j]);
                    else
                        derivative(j, c).real(d[j]);
            }
    }
    Matrix out(points.size(), v.cols());
    for (std::size_t p = 0; p < points.size(); ++p) {
        const auto upper = std::upper_bound(x.begin(), x.end(), points[p]) - x.begin();
        const auto j = std::min<std::size_t>(upper ? upper - 1 : 0, n - 2);
        const Real t = (points[p] - x[j]) / h[j], u = 1 - t;
        for (std::size_t c = 0; c < v.cols(); ++c) {
            const auto y1 = v(j, c), y2 = v(j + 1, c);
            Complex result;
            if (cubic) {
                const auto y0 = j ? v(j - 1, c) : Real{3} * v(0, c) - Real{3} * v(1, c) + v(2, c),
                           y3 = j + 2 < n ? v(j + 2, c)
                                          : Real{3} * v(n - 1, c) - Real{3} * v(n - 2, c) + v(n - 3, c);
                result = Real{.5} * ((-y0 + Real{3} * y1 - Real{3} * y2 + y3) * t * t * t +
                                     (Real{2} * y0 - Real{5} * y1 + Real{4} * y2 - y3) * t * t +
                                     (-y0 + y2) * t + Real{2} * y1);
            } else if (spline)
                result = u * y1 + t * y2 +
                         ((u * u * u - u) * derivative(j, c) + (t * t * t - t) * derivative(j + 1, c)) *
                             h[j] * h[j] / Real{6};
            else if (pchip)
                result = (2 * t * t * t - 3 * t * t + 1) * y1 +
                         (t * t * t - 2 * t * t + t) * h[j] * derivative(j, c) +
                         (-2 * t * t * t + 3 * t * t) * y2 +
                         (t * t * t - t * t) * h[j] * derivative(j + 1, c);
            else if (nearest)
                result = (nearestLower ? t <= .5 : t < .5) ? y1 : y2;
            else if (previous)
                result = t == 1 ? y2 : y1;
            else if (next)
                result = t == 0 ? y1 : y2;
            else
                result = u * y1 + t * y2;
            out(p, c) = result;
        }
    }
    return out;
}
}
Matrix interpolateScattering(const std::vector<Real> &x, const Matrix &table,
                             const std::vector<Real> &points, std::size_t rows, std::size_t columns,
                             const std::string &method, const std::string &representation,
                             std::optional<std::size_t> reference) {
    if (x.size() < 2 || table.rows() != x.size() || !rows || !columns || !table.cols() ||
        table.cols() % checkedProduct(rows, columns, "S dimensions"))
        throw std::invalid_argument("invalid scattering interpolation table");
    for (std::size_t j = 0; j < x.size(); ++j) {
        requireFinite(x[j], "sample coordinate");
        if (j && x[j] <= x[j - 1])
            throw std::invalid_argument("sample coordinates must increase");
    }
    for (auto p : points) {
        requireFinite(p, "interpolation point");
        if (p < x.front() || p > x.back())
            throw std::invalid_argument("interpolation points outside interval");
    }
    for (auto z : table.data())
        requireFinite(z, "scattering table");
    if (method != "linear" && method != "slinear" && method != "cubic" && method != "pchip" &&
        method != "spline" && method != "nearest" && method != "nearest-up" && method != "previous" &&
        method != "next" && method != "zero")
        throw std::invalid_argument("unsupported interpolation method");
    if (representation == "phase") {
        Matrix amplitude = table, phase = table;
        for (std::size_t c = 0; c < table.cols(); ++c) {
            Real last = 0, unwrapped = 0;
            for (std::size_t j = 0; j < x.size(); ++j) {
                const Real angle = std::arg(table(j, c));
                if (j) {
                    Real step = std::remainder(angle - last, twoPi);
                    if (step == -pi && angle - last > 0)
                        step = pi;
                    unwrapped += step;
                } else
                    unwrapped = angle;
                last = angle;
                amplitude(j, c) = std::abs(table(j, c));
                phase(j, c) = unwrapped;
            }
        }
        auto a = interpolateTable(x, amplitude, points, method),
             p = interpolateTable(x, phase, points, method);
        for (std::size_t j = 0; j < a.size(); ++j)
            a.data()[j] *= std::exp(iu * p.data()[j]);
        return a;
    }
    if (representation != "reciprocal" || rows != 2 || columns != 2)
        throw std::invalid_argument("reciprocal interpolation requires 2x2 S");
    const auto ref = reference.value_or(x.size() / 2);
    if (ref >= x.size())
        throw std::invalid_argument("reference index outside table");
    const auto groups = table.cols() / 4;
    Matrix transformed(x.size(), groups * 3);
    for (std::size_t c = 0; c < groups; ++c) {
        const auto t0 = table(ref, 4 * c + 2);
        for (std::size_t j = 0; j < x.size(); ++j) {
            const auto t = table(j, 4 * c + 2);
            if (std::abs(t - table(j, 4 * c + 1)) > Real{1e-13} + Real{1e-10} * std::abs(t))
                throw std::invalid_argument("reciprocal interpolation requires equal transmissions");
            if (std::abs(t) < Real{1e-14})
                throw std::invalid_argument("zero transmission in reciprocal interpolation");
            transformed(j, 3 * c) = t0 / t;
            transformed(j, 3 * c + 1) = t0 * table(j, 4 * c) / t;
            transformed(j, 3 * c + 2) = t0 * table(j, 4 * c + 3) / t;
        }
    }
    auto v = interpolateTable(x, transformed, points, method);
    Matrix out(points.size(), table.cols());
    for (std::size_t p = 0; p < points.size(); ++p)
        for (std::size_t c = 0; c < groups; ++c) {
            const auto denominator = v(p, 3 * c);
            if (std::abs(denominator) < Real{1e-14})
                throw std::invalid_argument("interpolated pole lies on requested point");
            out(p, 4 * c + 1) = out(p, 4 * c + 2) = table(ref, 4 * c + 2) / denominator;
            out(p, 4 * c) = v(p, 3 * c + 1) / denominator;
            out(p, 4 * c + 3) = v(p, 3 * c + 2) / denominator;
        }
    return out;
}

namespace {

class StackAmplitudeSolver {
public:
    explicit StackAmplitudeSolver(const PreparedStack& stack,
        const std::vector<ConductiveSheet>* sheets=nullptr);

    [[nodiscard]] StackAmplitudes solve(const Matrix& incidentAmplitudes,
        const Matrix& bottom = {}, const std::vector<Matrix>& jumps = {}) const;
    [[nodiscard]] StackAmplitudes solve(Polarization pol) const;

private:
    template <class MatrixType>
    void setLayerFace(MatrixType& target, std::size_t row, std::size_t layerIndex,
                      bool bottom, Complex scale = {1, 0}) const;
    [[nodiscard]] Matrix modeBlockProduct(const LayerModes& modes,
                                            bool down,
                                            const Matrix& rhs,
                                            Complex scale = {1.0, 0.0}) const;
    [[nodiscard]] std::size_t layerDownOffset(std::size_t layerIndex) const;
    [[nodiscard]] std::size_t layerUpOffset(std::size_t layerIndex) const;
    [[nodiscard]] StackAmplitudes solveIndependentOrders(
        const Matrix& top, const Matrix& bottom, const std::vector<Matrix>& jumps) const;
    template <class MatrixType>
    void setPropagatedModeBlock(MatrixType& target,
                                   std::size_t row,
                                   std::size_t col,
                                   const LayerModes& modes,
                                   bool down,
                                   Complex scale = {1.0, 0.0}) const;

    const PreparedStack& mStack;
    const std::vector<ConductiveSheet>* mSheets;
    std::size_t mLayerCount{};
    std::size_t mStateSize{};
    std::size_t mModeCount{};
};

StackAmplitudeSolver::StackAmplitudeSolver(const PreparedStack& stack,
    const std::vector<ConductiveSheet>* sheets)
    : mStack(stack),mSheets(sheets) {
    if (stack.media.size()<2) throw std::invalid_argument("stack amplitudes require two exterior media");
    mLayerCount=stack.media.size()-2;
    mStateSize=layerStateSize(stack.media.front());
    if (mStateSize==0 || mStateSize%4!=0 ||
        std::any_of(stack.media.begin(),stack.media.end(),[&](const LayerModes& modes) {
            return layerStateSize(modes)!=mStateSize;
        })) throw std::invalid_argument("stack modal dimensions must match");
    mModeCount=mStateSize/2;
}

Matrix StackAmplitudeSolver::modeBlockProduct(const LayerModes& modes,
                                                bool down,
                                                const Matrix& rhs,
                                                Complex scale) const {
    if (rhs.rows() != mModeCount) {
        throw std::invalid_argument("mode block product rhs row count must match mode count");
    }
    const std::size_t sourceOffset = down ? 0 : mModeCount;
    if (!hasCompactUniformModes(modes))
        return scale*multiplyColumnBlock(modes.W,sourceOffset,mModeCount,rhs);
    Matrix out(mStateSize, rhs.cols());
    const std::size_t n=mModeCount/2,offset=down?0:2;
    for (std::size_t h=0;h<n;++h) {
        const auto& values=modes.uniformBlocks[h].values;
        for (std::size_t component=0;component<4;++component) {
            for (std::size_t c=0;c<rhs.cols();++c) {
                out(component*n+h,c)=scale*(values[4*component+offset]*rhs(h,c)+
                    values[4*component+offset+1]*rhs(n+h,c));
            }
        }
    }
    return out;
}

std::size_t StackAmplitudeSolver::layerDownOffset(std::size_t layerIndex) const {
    return mModeCount + 2 * layerIndex * mModeCount;
}

std::size_t StackAmplitudeSolver::layerUpOffset(std::size_t layerIndex) const {
    return mModeCount + (2 * layerIndex + 1) * mModeCount;
}

template <class MatrixType>
void StackAmplitudeSolver::setPropagatedModeBlock(MatrixType& target,
                                                     std::size_t row,
                                                     std::size_t col,
                                                     const LayerModes& modes,
                                                     bool down,
                                                     Complex scale) const {
    const auto& phase = propagationPhase(modes);
    const std::size_t sourceOffset = down ? 0 : mModeCount;
    if (sourceOffset + mModeCount > phase.size()) {
        throw std::invalid_argument("propagation phase block is outside layer mode storage");
    }
    if (modes.propagationSubsteps == 0) {
        throw std::invalid_argument("layer propagation substep count must be positive");
    }
    std::vector<Complex> fullPhase(mModeCount, Complex{1.0, 0.0});
    for (std::size_t c = 0; c < mModeCount; ++c) {
        for (std::size_t step = 0; step < modes.propagationSubsteps; ++step) {
            fullPhase[c] *= phase[sourceOffset + c];
        }
        if (!isFinite(fullPhase[c])) {
            throw std::overflow_error(
                "field reconstruction overflowed the full layer propagation phase");
        }
    }
    writeModeBlock(target, row, col, modes, down,
        [&](Complex value, std::size_t c) { return scale * value * fullPhase[c]; });
}

template <class MatrixType>
void StackAmplitudeSolver::setLayerFace(MatrixType& target, std::size_t row,
    std::size_t layerIndex, bool bottom, Complex scale) const {
    const auto& modes = mStack.media[layerIndex + 1];
    const std::size_t down = layerDownOffset(layerIndex), up = layerUpOffset(layerIndex);
    if (!modes.scattering) {
        if (bottom) {
            setPropagatedModeBlock(target, row, down, modes, true, scale);
            setModeBlock(target, row, up, modes, false, scale);
        } else {
            setModeBlock(target, row, down, modes, true, scale);
            setPropagatedModeBlock(target, row, up, modes, false, scale);
        }
        return;
    }
    const auto& s = *modes.scattering;
    const Matrix w = materializeModeMatrix(modes);
    const Matrix wd = w.block(0, 0, mStateSize, mModeCount);
    const Matrix wu = w.block(0, mModeCount, mStateSize, mModeCount);
    target.setBlock(row, down, scale * (bottom ? wd * s.S21 : wd + wu * s.S11));
    target.setBlock(row, up, scale * (bottom ? wd * s.S22 + wu : wu * s.S12));
}

namespace {
class DiskEquationMatrix {
  public:
    DiskEquationMatrix(std::size_t size, const ScatteringMemoryOptions& options)
        : workspace(options.directory,options.budgetBytes,options.blockSize),
          matrix(workspace.empty(size,size)), columns(size),
          tile(std::min(size,std::max<std::size_t>(1,options.budgetBytes/(8*sizeof(Complex))))) {}
    Complex& operator()(std::size_t r,std::size_t c) {
        const auto start=c/tile*tile;
        if (r!=row || start!=column) {
            flush(); row=r; column=start;
            buffer=matrix.read(row,column,1,std::min(tile,columns-column));
        }
        dirty=true;
        return buffer(0,c-column);
    }
    void setBlock(std::size_t r,std::size_t c,const Matrix& values) {
        flush(); row=std::numeric_limits<std::size_t>::max();
        matrix.write(r,c,values);
    }
    Matrix solve(const Matrix& rhs) {
        flush(); buffer=Matrix{};
        const auto result=workspace.solve(matrix,workspace.array(rhs));
        return result.read(0,0,columns,rhs.cols());
    }
  private:
    void flush() {
        if (dirty) { matrix.write(row,column,buffer); dirty=false; }
    }
    DiskWorkspace workspace;
    DiskMatrix matrix;
    std::size_t columns,tile,row{std::numeric_limits<std::size_t>::max()},column{};
    Matrix buffer;
    bool dirty{};
};
}

StackAmplitudes StackAmplitudeSolver::solveIndependentOrders(
    const Matrix& top, const Matrix& bottom, const std::vector<Matrix>& jumps) const {
    // Compact, uncoupled layers yield a direct sum of independent 4(L+1)
    // systems. Reuse the single-order solver, including its band and disk paths.
    const auto n = mStateSize / 4, columns = top.cols();
    PreparedStack local;
    local.media.resize(mStack.media.size());
    for (std::size_t j = 0; j < local.media.size(); ++j) {
        auto& dst = local.media[j];
        dst.uniformBlocks.resize(1);
        dst.propagationSubsteps = mStack.media[j].propagationSubsteps;
        if (j && j <= mLayerCount) {
            if (propagationPhase(mStack.media[j]).size() < mStateSize)
                throw std::invalid_argument("propagation phase block is outside layer mode storage");
            dst.phase.resize(4);
        }
    }
    const StackAmplitudeSolver solver(local,mSheets);
    StackAmplitudes result;
    result.reflected = Matrix(mModeCount, columns);
    result.transmitted = Matrix(mModeCount, columns);
    for (std::size_t j = 0; j < mLayerCount; ++j) {
        result.layerDownTop.emplace_back(mModeCount, columns);
        result.layerUpBottom.emplace_back(mModeCount, columns);
    }
    Matrix upper, lower;
    std::vector<Matrix> sources(jumps.size());
    for (std::size_t h = 0; h < n; ++h) {
        for (std::size_t j = 0; j < local.media.size(); ++j) {
            auto& dst = local.media[j];
            const auto& src = mStack.media[j];
            dst.uniformBlocks[0] = src.uniformBlocks[h];
            for (std::size_t i = 0; i < dst.phase.size(); ++i) dst.phase[i] = src.phase[i*n+h];
        }
        const auto gather = [&](Matrix& dst, const Matrix& src) {
            if (src.empty()) return;
            dst.resizeForOverwrite(src.rows()/n, columns);
            for (std::size_t i = 0; i < dst.rows(); ++i)
                std::copy_n(&src(i*n+h,0), columns, &dst(i,0));
        };
        gather(upper, top);
        gather(lower, bottom);
        for (std::size_t i = 0; i < jumps.size(); ++i) gather(sources[i], jumps[i]);
        const auto solved = solver.solve(upper, lower, sources);
        const auto scatter = [&](Matrix& dst, const Matrix& src) {
            for (std::size_t i = 0; i < src.rows(); ++i)
                std::copy_n(&src(i,0), columns, &dst(i*n+h,0));
        };
        scatter(result.reflected, solved.reflected);
        scatter(result.transmitted, solved.transmitted);
        for (std::size_t j = 0; j < mLayerCount; ++j) {
            scatter(result.layerDownTop[j], solved.layerDownTop[j]);
            scatter(result.layerUpBottom[j], solved.layerUpBottom[j]);
        }
    }
    return result;
}

StackAmplitudes StackAmplitudeSolver::solve(const Matrix& inc, const Matrix& bottom,
                                           const std::vector<Matrix>& jumps) const {
    if (inc.rows() != mModeCount || inc.cols() == 0) {
        throw std::invalid_argument(
            "incident amplitude vector size must match modal channel count");
    }
    if (!bottom.empty() && (bottom.rows()!=mModeCount || bottom.cols()!=inc.cols()))
        throw std::invalid_argument("bottom incident amplitudes have incorrect dimensions");
    if (!jumps.empty() && jumps.size()!=mLayerCount+1)
        throw std::invalid_argument("source jumps must match stack interfaces");
    for (const auto& jump : jumps)
        if (!jump.empty() && (jump.rows()!=mStateSize || jump.cols()!=inc.cols()))
            throw std::invalid_argument("source jump has incorrect dimensions");
    const std::size_t equationCount = checkedProduct(mLayerCount+1,mStateSize,"stack equations");
    const bool conductorStack = std::any_of(mStack.media.begin(), mStack.media.end(),
        [](const LayerModes& modes) { return static_cast<bool>(modes.conductor); });
    const auto assembleAndSolve = [&](auto A) {
        Matrix rhs(equationCount, inc.cols());

        setModeBlock(A, 0, 0, mStack.media.front(), false);

        if (mLayerCount == 0) {
            setModeBlock(A, 0, mModeCount, mStack.media[1], true, {-1.0, 0.0});
        } else {
            setLayerFace(A, 0, 0, false, {-1, 0});
        }
        rhs.setBlock(0, 0, modeBlockProduct(mStack.media.front(), true, inc, {-1.0, 0.0}));

        for (std::size_t layer = 0; layer + 1 < mLayerCount; ++layer) {
            const std::size_t row = (layer + 1) * mStateSize;
            setLayerFace(A, row, layer, true);
            setLayerFace(A, row, layer + 1, false, {-1, 0});
        }

        if (mLayerCount > 0) {
            const std::size_t row = mLayerCount * mStateSize;
            const LayerModes& substrate = mStack.media.back();
            const std::size_t tOffset = mModeCount + 2 * mLayerCount * mModeCount;
            setLayerFace(A, row, mLayerCount - 1, true);
            setModeBlock(A, row, tOffset, substrate, true, {-1.0, 0.0});
        }

        // Apply the sheet transfer to the upper trace only. The upper
        // incident field is already negated in rhs; add lower incidence later.
        if (mSheets) for(const auto& sheet:*mSheets) {
            const auto b=sheet.interfaceIndex,row=b*mStateSize,n=mStateSize/4;
            const auto first=b?layerDownOffset(b-1):0;
            const auto last=first+(b?mStateSize:mModeCount);
            const auto& s=sheet.sigma;
            // +z points down: delta(hx,hy) = Z0 (Jy,-Jx).
            const auto apply=[&](auto& matrix,std::size_t begin,std::size_t end) {
                for(std::size_t h=0;h<n;++h) for(std::size_t j=begin;j<end;++j) {
                    const Complex ex=matrix(row+h,j), ey=matrix(row+n+h,j);
                    matrix(row+2*n+h,j)+=sheetImpedanceScale*(s[2]*ex+s[3]*ey);
                    matrix(row+3*n+h,j)-=sheetImpedanceScale*(s[0]*ex+s[1]*ey);
                }
            };
            apply(A,first,last);
            if(b==0) apply(rhs,0,inc.cols());
        }

        if (!bottom.empty()) {
            const auto incoming = modeBlockProduct(mStack.media.back(),false,bottom);
            auto* last = &rhs(mLayerCount*mStateSize,0);
            for (std::size_t j=0; j<incoming.size(); ++j) last[j] += incoming.data()[j];
        }
        for (std::size_t i=0; i<jumps.size(); ++i) {
            auto* row = &rhs(i*mStateSize,0);
            for (std::size_t j=0; j<jumps[i].size(); ++j) row[j] -= jumps[i].data()[j];
        }
        if constexpr (std::is_same_v<decltype(A),DiskEquationMatrix>) {
            return A.solve(rhs);
        } else {
            if constexpr (std::is_same_v<decltype(A),Matrix>) {
                if (conductorStack) return solveConsistentLinear(A,rhs);
            }
            return solveLinear(A,rhs);
        }
    };
    // Only adjacent layers couple. Preserve the exact continuity equations
    // but factor their band in O(L*N^3), instead of a global O((L*N)^3) LU.
    // Conductor groups retain the rank-aware dense consistency solve.
    // Interface i occupies rows [2iM,2(i+1)M); adjacent layer columns span
    // [(2i-1)M,(2i+3)M), clipped at the exterior ports. Half-band: 3M-1.
    const std::size_t bandwidth=3*mModeCount-1;
    const auto& options=computationOptions();
    const auto& memory=options.fieldMemory;
    const long double workspaceBytes=sizeof(Complex)*static_cast<long double>(equationCount)*
        (!conductorStack && mLayerCount>=4 ? 3*static_cast<long double>(bandwidth)+1 : equationCount);
    const bool spill=memory.budgetBytes && workspaceBytes>memory.budgetBytes;
    // Apply the configured disk policy to the full continuity system first.
    if (!spill && !conductorStack && mStateSize > 4 &&
        std::all_of(mStack.media.begin(), mStack.media.end(), [](const LayerModes& m) {
            return hasCompactUniformModes(m) && !m.scattering;
        }))
        return solveIndependentOrders(inc, bottom, jumps);
    Matrix x;
    if (spill && !conductorStack) {
        x=assembleAndSolve(DiskEquationMatrix(equationCount,memory));
        if (options.statistics) ++options.statistics->diskFieldSolves;
    } else {
        if (spill && options.statistics) ++options.statistics->diskFieldBypasses;
        x=!conductorStack && mLayerCount>=4
            ? assembleAndSolve(BandMatrix(equationCount,bandwidth,bandwidth))
            : assembleAndSolve(Matrix(equationCount,equationCount));
    }
    StackAmplitudes out;
    out.reflected = x.block(0, 0, mModeCount, inc.cols());
    const std::size_t tOffset = mModeCount + 2 * mLayerCount * mModeCount;
    out.transmitted = x.block(tOffset, 0, mModeCount, inc.cols());
    out.layerDownTop.reserve(mLayerCount);
    out.layerUpBottom.reserve(mLayerCount);
    for (std::size_t layer = 0; layer < mLayerCount; ++layer) {
        out.layerDownTop.push_back(
            x.block(layerDownOffset(layer), 0, mModeCount, inc.cols()));
        out.layerUpBottom.push_back(
            x.block(layerUpOffset(layer), 0, mModeCount, inc.cols()));
    }
    return out;
}

StackAmplitudes StackAmplitudeSolver::solve(Polarization pol) const {
    return solve(makeIncidentAmplitudes(
        static_cast<std::size_t>(mStack.totalHarmonics),
        mStack.centerIdx,
        pol));
}

}

StackAmplitudes solveStackAmplitudes(const PreparedStack& stack,
                                       const Matrix& inc) {
    return StackAmplitudeSolver(stack).solve(inc);
}

StackAmplitudes solveStackAmplitudes(const PreparedStack& stack, Polarization pol) {
    return StackAmplitudeSolver(stack).solve(pol);
}

namespace {
StackAmplitudes solveApertureSourceStack(const PreparedStack& stack, const Matrix& top,
    const Matrix& bottom, const std::vector<Matrix>& jumps) {
    const auto d = layerStateSize(stack.media.front()), p = d/2, layers = stack.media.size()-2;
    if (top.rows()!=p || !top.cols() || bottom.rows()!=p || bottom.cols()!=top.cols() || jumps.size()!=layers+1)
        throw std::invalid_argument("aperture source port/jump dimensions do not match stack");
    std::size_t size = checkedProduct(layers+1,d,"source interfaces");
    std::vector<std::size_t> offsets;
    for (std::size_t i=0;i<layers;++i) {
        offsets.push_back(size);
        const auto& mode=stack.media[i+1];
        size += mode.conductor ? 2*mode.conductor->modes.size() : d;
    }
    const auto exterior=size;
    size += d;
    Matrix a(size,size), rhs(size,top.cols());
    const auto wt=materializeModeMatrix(stack.media.front()), wb=materializeModeMatrix(stack.media.back());
    a.setBlock(0,0,Matrix::identity(d));
    a.setBlock(0,exterior,-wt.block(0,p,d,p));
    rhs.setBlock(0,0,wt.block(0,0,d,p)*top);
    std::size_t row=d;
    for (const auto& jump:jumps) if (!jump.empty() && (jump.rows()!=d || jump.cols()!=top.cols()))
        throw std::invalid_argument("aperture source jump has incorrect dimensions");
    for (std::size_t i=0;i<layers;++i) {
        const auto& modes=stack.media[i+1];
        for (const bool lower:{false,true}) {
            Matrix c,v;
            if (modes.conductor) {
                std::tie(c,v)=conductorFaceConstraints(*modes.conductor,lower);
            } else {
                c=Matrix::identity(d);
                v=materializeModeMatrix(modes);
                const auto& phase=propagationPhase(modes);
                for (std::size_t j=0;j<p;++j) {
                    const auto column=(lower ? 0 : p)+j;
                    Complex full{1};
                    for (std::size_t step=0;step<modes.propagationSubsteps;++step) full*=phase[column];
                    for (std::size_t r=0;r<d;++r) v(r,column)*=full;
                }
            }
            const auto boundary=i+(lower?1:0);
            a.setBlock(row,d*boundary,c);
            a.setBlock(row,offsets[i],-v);
            if (!lower && !jumps[boundary].empty()) rhs.setBlock(row,0,-c*jumps[boundary]);
            row += c.rows();
        }
    }
    a.setBlock(row,layers*d,Matrix::identity(d));
    a.setBlock(row,exterior+p,-wb.block(0,0,d,p));
    rhs.setBlock(row,0,wb.block(0,p,d,p)*bottom);
    if (!jumps.back().empty()) rhs.setBlock(row,0,rhs.block(row,0,d,top.cols())-jumps.back());
    const auto x=solveConsistentLinear(a,rhs);
    StackAmplitudes out;
    out.reflected=x.block(exterior,0,p,top.cols());
    out.transmitted=x.block(exterior+p,0,p,top.cols());
    out.aperture.resize(layers);
    for (std::size_t i=0;i<layers;++i) {
        const auto& modes=stack.media[i+1];
        if (modes.conductor) {
            out.aperture[i]=x.block(offsets[i],0,2*modes.conductor->modes.size(),top.cols());
            out.layerDownTop.emplace_back(p,top.cols());
            out.layerUpBottom.emplace_back(p,top.cols());
        } else {
            out.layerDownTop.push_back(x.block(offsets[i],0,p,top.cols()));
            out.layerUpBottom.push_back(x.block(offsets[i]+p,0,p,top.cols()));
        }
    }
    for (std::size_t i=0;i<=layers;++i) {
        out.interfaceAbove.push_back(x.block(i*d,0,d,top.cols()));
        out.interfaceBelow.push_back(jumps[i].empty() ? out.interfaceAbove.back() : out.interfaceAbove.back()+jumps[i]);
    }
    return out;
}
}

StackAmplitudes solveStackAmplitudes(const PreparedStack& stack, const Matrix& top,
    const Matrix& bottom, const std::vector<Matrix>& jumps) {
    for (std::size_t i=1;i<jumps.size() && i+1<stack.media.size();++i)
        if (!jumps[i].empty() && stack.media[i].conductor && stack.media[i+1].conductor)
            return solveApertureSourceStack(stack,top,bottom,jumps);
    return StackAmplitudeSolver(stack).solve(top,bottom,jumps);
}

StackAmplitudes solveSheetAmplitudes(const PreparedStack& stack,const Matrix& top,
    const Matrix& bottom,const std::vector<ConductiveSheet>& sheets,SMatrix* scattering) {
    if(stack.media.size()<2 || sheets.empty())
        throw std::invalid_argument("sheet solve requires exterior media and at least one sheet");
    for(const auto& medium:stack.media) if(medium.conductor || medium.scattering)
        throw std::invalid_argument("conductive sheets require ordinary modal layers without conductor apertures");
    std::vector<bool> used(stack.media.size()-1);
    for(const auto& sheet:sheets) {
        if(sheet.interfaceIndex>=used.size() || used[sheet.interfaceIndex])
            throw std::invalid_argument("sheet interfaces must be distinct indices in [0,L]");
        used[sheet.interfaceIndex]=true;
        for(auto v:sheet.sigma) requireFinite(v,"sheet conductivity");
    }
    const StackAmplitudeSolver solver(stack,&sheets);
    if(!scattering) return solver.solve(top,bottom);
    const auto p=top.rows(),k=top.cols();
    if(!k || bottom.rows()!=p || bottom.cols()!=k)
        throw std::invalid_argument("sheet port matrices must have matching, nonempty shapes");
    Matrix upper(p,k+2*p),lower(p,k+2*p);
    upper.setBlock(0,0,top);lower.setBlock(0,0,bottom);
    for(std::size_t i=0;i<p;++i) {upper(i,k+i)=1;lower(i,k+p+i)=1;}
    auto solved=solver.solve(upper,lower);
    *scattering={solved.reflected.block(0,k,p,p),solved.reflected.block(0,k+p,p,p),
                 solved.transmitted.block(0,k,p,p),solved.transmitted.block(0,k+p,p,p)};
    const auto trim=[&](Matrix& a){a=a.block(0,0,p,k);};
    trim(solved.reflected);trim(solved.transmitted);
    for(auto& a:solved.layerDownTop) trim(a);
    for(auto& a:solved.layerUpBottom) trim(a);
    return solved;
}

std::array<ThermalChannelPower, 4> projectThermalChannels(
    const TopDirectionalThermalChannels& channel, std::size_t harmonicCount,
    std::size_t centerIndex) {
    if (centerIndex >= harmonicCount)
        throw std::invalid_argument("thermal center index outside harmonic basis");
    const std::size_t N = harmonicCount;
    const std::size_t te0 = centerIndex;
    const std::size_t tm0 = N + te0;
    if (tm0 >= channel.absorptivity.size() ||
        channel.absorptivity.size() != channel.emissivity.size() ||
        channel.emissivity.size() != channel.incidentScattering.size() ||
        channel.emissivity.size() != channel.outgoingScattering.size() ||
        channel.teTmAbsorptivityCoherence.size() != N ||
        channel.teTmEmissivityCoherence.size() != N) {
        throw std::logic_error(
            "directional thermal-channel result does not match the retained harmonic basis");
    }

    // For a Jones vector (E_TE + s*i E_TM)/sqrt(2), the absorption power is
    // 1/2*(A_TE+A_TM) + s*Im(C_TE,TM).  LCP uses s=-1 for the exp(-iwt)
    // convention; RCP uses s=+1.  The same quadratic form applies to the
    // emissivity row deficiency I-S*S^H.
    const auto circularProjection = [](Real te,
                                       Real tm,
                                       Complex teTm,
                                       bool lcp) {
        const Real helicityTerm = std::imag(teTm);
        return clampThermalDeficit(
            Real{0.5} * (te + tm) + (lcp ? -helicityTerm : helicityTerm));
    };
    const Real lcpAbsorptivity = circularProjection(
        channel.absorptivity[te0],
        channel.absorptivity[tm0],
        channel.teTmAbsorptivityCoherence[te0],
        true);
    const Real rcpAbsorptivity = circularProjection(
        channel.absorptivity[te0],
        channel.absorptivity[tm0],
        channel.teTmAbsorptivityCoherence[te0],
        false);
    const Real lcpEmissivity = circularProjection(
        channel.emissivity[te0],
        channel.emissivity[tm0],
        channel.teTmEmissivityCoherence[te0],
        true);
    const Real rcpEmissivity = circularProjection(
        channel.emissivity[te0],
        channel.emissivity[tm0],
        channel.teTmEmissivityCoherence[te0],
        false);

    return {{{channel.absorptivity[te0], channel.emissivity[te0],
               channel.incidentScattering[te0], channel.outgoingScattering[te0]},
             {channel.absorptivity[tm0], channel.emissivity[tm0],
               channel.incidentScattering[tm0], channel.outgoingScattering[tm0]},
             {lcpAbsorptivity, lcpEmissivity, 1-lcpAbsorptivity, 1-lcpEmissivity},
             {rcpAbsorptivity, rcpEmissivity, 1-rcpAbsorptivity, 1-rcpEmissivity}}};
}

}
