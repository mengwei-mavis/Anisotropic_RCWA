#include "rcwa/modes.hpp"
#include "rcwa/solver.hpp"
#include "rcwa/fourier.hpp"
#include <set>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <map>

namespace rcwa {
namespace {
PreparedStack prepare(const SolverState &s, Vec2 period, Complex bx, Complex by,
                      PeriodicTensorCache &cache) {
    const StackBuilder builder = makeStackBuilder(s, period);
    // Identical reference ports close a cell periodically; exterior materials
    // are not part of the infinite medium. Avoid artificial reference cutoffs.
    const Complex eps{1, Real{0.123}};
    const auto reference = Material::constant("Bloch reference", eps);
    cache = builder.makePeriodicTensorCache(s.wavelengthUm);
    return builder.prepare(s.wavelengthUm, 0, 0, reference, reference, cache.empty() ? nullptr : &cache,
                           true, nullptr, bx, by);
}
void normalize(ModeSolution &out) {
    const auto count = out.tangentialModes.cols();
    out.fluxes.resize(count);
    out.directions.resize(count);
    for (std::size_t c = 0; c < count; ++c) {
        Real norm = 0, best = 0;
        std::size_t pivot = 0;
        for (std::size_t r = 0; r < out.tangentialModes.rows(); ++r) {
            const auto z = out.tangentialModes(r, c);
            norm += std::norm(z);
            const Real magnitude = std::abs(z);
            if (magnitude > best) {
                best = magnitude;
                pivot = r;
            }
        }
        if (!(norm > 0) || !std::isfinite(norm))
            throw std::runtime_error("invalid Bloch mode normalization");
        const Complex scale = std::conj(out.tangentialModes(pivot, c)) / best / std::sqrt(norm);
        for (std::size_t r = 0; r < out.tangentialModes.rows(); ++r)
            out.tangentialModes(r, c) *= scale;
        for (std::size_t r = 0; r < out.portModes.rows(); ++r)
            out.portModes(r, c) *= scale;
    }
    const auto n = out.basis.size();
    Matrix weightedHx, weightedHy;
    const bool complexBloch =
        out.stack.Kx[out.stack.centerIdx].imag() != 0 || out.stack.Ky[out.stack.centerIdx].imag() != 0;
    if (complexBloch) {
        Matrix overlap(n, n);
        const auto sinc = [](Complex z) {
            return std::abs(z) < Real{1e-5} ? Complex{1} - z * z / Real{6} + z * z * z * z / Real{120}
                                            : std::sin(z) / z;
        };
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                overlap(i, j) = sinc(pi / out.wavelengthUm * out.stack.lattice.periodXUm *
                                     (out.stack.Kx[j] - std::conj(out.stack.Kx[i]))) *
                                sinc(pi / out.wavelengthUm * out.stack.lattice.periodYUm *
                                     (out.stack.Ky[j] - std::conj(out.stack.Ky[i])));
        weightedHx = overlap * out.tangentialModes.block(2 * n, 0, n, count);
        weightedHy = overlap * out.tangentialModes.block(3 * n, 0, n, count);
    }
    for (std::size_t c = 0; c < count; ++c) {
        if (complexBloch) {
            Complex flux{};
            for (std::size_t h = 0; h < n; ++h)
                flux += std::conj(out.tangentialModes(h, c)) * weightedHy(h, c) -
                        std::conj(out.tangentialModes(n + h, c)) * weightedHx(h, c);
            out.fluxes[c] = Real{.5} * flux.real();
        } else out.fluxes[c] = Real{.5} * stateFluxZ(out.tangentialModes, c);
        const auto gamma = out.effectiveIndices[c];
        const Real tolerance =
            Real{256} * std::numeric_limits<Real>::epsilon() * std::max(Real{1}, std::abs(gamma));
        out.directions[c] = !out.finite[c]                        ? 0
                            : std::abs(gamma.imag()) > tolerance  ? (gamma.imag() > 0 ? 1 : -1)
                            : std::abs(out.fluxes[c]) > tolerance ? (out.fluxes[c] > 0 ? 1 : -1)
                                                                  : 0;
    }
}
void materialOperators(ModeSolution &out, const PeriodicTensorCache &cache) {
    out.tensors.reserve(out.layers.size());
    for (std::size_t i = 0; i < out.layers.size(); ++i) {
        const auto &layer = out.layers[i];
        if (std::holds_alternative<ConductorLayer>(layer))
            out.tensors.emplace_back();
        else if (!cache.empty() && cache[i])
            out.tensors.push_back(*cache[i]);
        else
            out.tensors.push_back(tensorMatricesForLayer(layer, out.basis, out.wavelengthUm));
    }
}
} // namespace
ModeSolution solveLayerEigenmodes(const SolverState &state, std::size_t layer, Vec2 period, Complex bx,
                                  Complex by) {
    const ComputationScope scope(state.computation);
    if (layer >= state.layers.size())
        throw std::out_of_range("layer mode index out of range");
    if (std::holds_alternative<ConductorLayer>(state.layers[layer]))
        throw std::invalid_argument("use layerModes for conductor waveguide eigenvalues; "
                                    "reference-port columns are not aperture eigenmodes");
    SolverState isolated = state;
    isolated.layers = {state.layers[layer]};
    ModeSolution out;
    out.wavelengthUm = state.wavelengthUm;
    out.layers = isolated.layers;
    out.fieldReconstruction = state.fieldReconstruction;
    PeriodicTensorCache cache;
    out.stack = prepare(isolated, period, bx, by, cache);
    out.basis = out.stack.basis;
    const auto &modes = out.stack.media[1];
    out.tangentialModes = materializeModeMatrix(modes);
    out.effectiveIndices = modes.gamma;
    out.finite.assign(modes.gamma.size(), true);

    normalize(out);
    materialOperators(out, cache);
    return out;
}
ModeSolution solveCellBlochModes(const SolverState &state, Vec2 period, Complex bx, Complex by,
                                 int branch, bool fieldData, bool derivatives) {
    const ComputationScope scope(state.computation);
    ModeSolution out;
    out.wavelengthUm = state.wavelengthUm;
    out.layers = state.layers;
    out.repeatedCell = true;
    out.fieldReconstruction = state.fieldReconstruction;
    for (auto h : finiteLayerThicknesses(state.layers))
        out.periodZUm += h;
    requirePositive(out.periodZUm, "Bloch cell height");
    PeriodicTensorCache cache;
    out.stack = prepare(state, period, bx, by, cache);
    out.basis = out.stack.basis;
    auto modes = computeBlochModes(computeStackSmatrix(out.stack.media), derivatives);
    out.leftPortModes = std::move(modes.leftVectors);
    out.pencilA = std::move(modes.pencilA);
    out.pencilB = std::move(modes.pencilB);
    out.portModes = std::move(modes.vectors);
    out.multipliers = std::move(modes.multipliers);
    out.residuals = std::move(modes.residuals);
    out.tangentialModes = materializeModeMatrix(out.stack.media.front()) * out.portModes;
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    out.finite.reserve(out.multipliers.size());
    out.effectiveIndices.reserve(out.multipliers.size());
    for (std::size_t c = 0; c < out.multipliers.size(); ++c) {
        const bool valid =
            isFinite(modes.alpha[c]) && isFinite(modes.beta[c]) && std::abs(modes.alpha[c]) > 0 &&
            std::abs(modes.beta[c]) > 0 &&
            out.residuals[c] < std::max(Real{1e-8}, Real{512} * std::numeric_limits<Real>::epsilon());
        out.finite.push_back(valid);
        // log(alpha)-log(beta) avoids under/overflow in their quotient.
        if (valid) {
            const Real phase = std::remainder(std::arg(modes.alpha[c]) - std::arg(modes.beta[c]), twoPi);
            const Real decay = std::log(std::abs(modes.beta[c])) - std::log(std::abs(modes.alpha[c]));
            out.effectiveIndices.push_back(Complex{phase + twoPi * branch, decay} * state.wavelengthUm /
                                           (twoPi * out.periodZUm));
        } else
            out.effectiveIndices.push_back({nan, nan});
    }
    normalize(out);
    if (fieldData)
        materialOperators(out, cache);
    return out;
}
std::pair<Matrix, Matrix> cellBlochPencil(const SolverState &state, Vec2 period, Complex bx, Complex by,
                                          const LayerModes *referencePorts) {
    const ComputationScope scope(state.computation);
    PeriodicTensorCache cache;
    auto stack = prepare(state, period, bx, by, cache);
    // Auxiliary zero-thickness ports may use any nonsingular field basis.
    // Hold it fixed for differentiation, including at normal incidence where
    // a physical TE/TM basis rotates discontinuously with transverse k.
    if (referencePorts) {
        stack.media.front() = *referencePorts;
        stack.media.back() = *referencePorts;
    }
    return blochPencil(computeStackSmatrix(stack.media));
}

namespace {
Real sincMap(Real x) {
    return x == 0 ? Real{1} : std::sin(pi * x) / (pi * x);
}
Real periodic(Real x, Real d) {
    Real r = std::fmod(x, d);
    return r < 0 ? r + d : r;
}
Real normMatrix(const Matrix &a) {
    Real n = 0;
    for (auto z : a.data())
        n = std::hypot(n, std::abs(z));
    return n;
}
Real eigenResidual(const Matrix &a, const Eigensystem &e) {
    return normMatrix(a * e.vectors - rightScaleColumns(e.vectors, e.values)) /
           std::max(Real{1}, normMatrix(a) * normMatrix(e.vectors));
}
SMatrix modalInterface(const Matrix &left, const Matrix &right) {
    if (left.rows() != left.cols() || right.rows() != left.rows() || right.cols() != left.cols() ||
        left.rows() % 2)
        throw std::invalid_argument("modal interfaces need matching even square bases");
    const auto n = left.rows() / 2;
    Matrix a(2 * n, 2 * n), b(2 * n, 2 * n);
    a.setBlock(0, 0, left.block(0, n, 2 * n, n));
    a.setBlock(0, n, -right.block(0, 0, 2 * n, n));
    b.setBlock(0, 0, -left.block(0, 0, 2 * n, n));
    b.setBlock(0, n, right.block(0, n, 2 * n, n));
    auto x = solveLinear(a, b);
    return {x.block(0, 0, n, n), x.block(0, n, n, n), x.block(n, 0, n, n), x.block(n, n, n, n)};
}
Eigensystem splitModes(const Matrix &op, bool vectorial) {
    auto e = eig(op);
    const auto count = e.values.size(), half = count / 2, n = count / 4;
    Real scale = 1;
    for (auto z : e.values)
        scale = std::max(scale, std::abs(z));
    const Real tol = Real{1e-10} * scale;
    std::vector<std::size_t> down, up;
    for (std::size_t j = 0; j < count; ++j) {
        const auto g = e.values[j];
        bool forward;
        if (vectorial) {
            Real flux = 0;
            for (std::size_t h = 0; h < n; ++h)
                flux += std::real(e.vectors(h, j) * std::conj(e.vectors(3 * n + h, j)) -
                                  e.vectors(n + h, j) * std::conj(e.vectors(2 * n + h, j)));
            forward = g.imag() > tol || (std::abs(g.imag()) <= tol && flux > 0);
        } else
            forward = g.real() < -tol || (std::abs(g.real()) <= tol && g.imag() > 0);
        (forward ? down : up).push_back(j);
    }
    if (down.size() != half || up.size() != half)
        throw std::invalid_argument("ambiguous modal direction split; check cutoffs and gain");
    down.insert(down.end(), up.begin(), up.end());
    Eigensystem out;
    out.vectors = Matrix(count, count);
    for (std::size_t c = 0; c < count; ++c) {
        out.values.push_back(e.values[down[c]]);
        for (std::size_t r = 0; r < count; ++r)
            out.vectors(r, c) = e.vectors(r, down[c]);
    }
    return out;
}
void propagateMapped(SMatrix &s, const std::vector<Complex> &gamma, Complex scale) {
    const auto n = gamma.size() / 2;
    std::vector<Complex> down(n), up(n);
    for (std::size_t j = 0; j < n; ++j) {
        down[j] = boundedExp(scale * gamma[j]);
        up[j] = boundedExp(-scale * gamma[n + j]);
    }
    s.S12 = rightScaleColumns(s.S12, up);
    s.S21 = leftScaleRows(down, s.S21);
    s.S22 = leftScaleRows(down, rightScaleColumns(s.S22, up));
}
} // namespace
CoordinateMap::CoordinateMap(Real d, Real c, Real w, Real s)
    : period(d), center(c), width(w), strength(s) {
    requirePositive(d, "period");
    requireFinite(c, "center");
    requireFinite(w, "width");
    requireFinite(s, "strength");
    if (w < 0 || w > d)
        throw std::invalid_argument("map width must lie between zero and period");
}
Complex CoordinateMap::coefficient(Real p) const {
    requireFinite(p, "difference");
    const Real length = width / period, a = length * p;
    const Complex g = (Complex{1} - Complex{1} / (Complex{1} + iu * strength)) / Real{4};
    return -Real{.25} * length * std::exp(-iu * twoPi * p * center / period) *
               (-g * sincMap(a - 2) + sincMap(a - 1) + Real{2} * (Complex{1} + g) * sincMap(a) +
                sincMap(a + 1) - g * sincMap(a + 2)) +
           Complex{p == 0 ? Real{1} : Real{0}};
}
Matrix CoordinateMap::derivative(const std::vector<Complex> &beta, bool apodize) const {
    const auto n = beta.size();
    if (!n)
        throw std::invalid_argument("empty wavevectors");
    for (std::size_t j = 0; j < n; ++j) {
        requireFinite(beta[j], "wavevector");
        if (j && std::abs(beta[j] - beta[j - 1] - twoPi / period) > Real{1e-12} * (1 + twoPi / period))
            throw std::invalid_argument("coordinate derivative requires consecutive Fourier orders");
    }
    std::vector<Complex> coeff(2 * n - 1);
    for (std::size_t j = 0; j < coeff.size(); ++j)
        coeff[j] = coefficient(static_cast<Real>(j) - static_cast<Real>(n - 1));
    Matrix c(n, n);
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t col = 0; col < n; ++col)
            c(r, col) = coeff[r + n - 1 - col];
    if (apodize) {
        for (std::size_t j = 0; j < n; ++j)
            c(j, j) -= 1;
        std::vector<Real> mask(n, 1);
        if (n < 100) {
            const auto ramp =
                std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(Real(n) * Real(n) / 1500)));
            std::vector<Real> start(n, 1);
            for (std::size_t j = 0; j < ramp; ++j) {
                const Real t = Real(j + 1) / Real(ramp);
                start[j] = (3 - 2 * t) * t * t;
            }
            Real maximum = 0;
            for (std::size_t j = 0; j < n; ++j) {
                mask[j] = start[j] * start[n - 1 - j];
                maximum = std::max(maximum, mask[j]);
            }
            for (auto &v : mask)
                v /= maximum;
        } else {
            coeff[n - 1] -= 1;
            Real sum = 0;
            for (auto v : coeff)
                sum += std::norm(v);
            for (std::size_t r = 0; r < n; ++r) {
                mask[r] = -sum;
                for (std::size_t col = 0; col < n; ++col)
                    mask[r] += std::norm(c(r, col));
            }
            for (int step = 0; step < 5; ++step) {
                auto previous = mask;
                for (std::size_t j = 0; j < n; ++j)
                    mask[j] = (previous[j ? j - 1 : 0] + previous[std::min(j + 1, n - 1)]) / 2;
            }
            for (auto &v : mask)
                v = std::pow(Real{10}, -Real{20} * std::sqrt(std::abs(v)));
        }
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t col = 0; col < n; ++col)
                c(r, col) *= mask[r];
            c(r, r) += 1;
        }
    }
    return rightScaleColumns(c, beta);
}
Complex CoordinateMap::physical(Real x) const {
    requireFinite(x, "numerical coordinate");
    const Real c = periodic(center, period), y = periodic(x - c, period);
    if (width == 0)
        return periodic(x, period);
    const auto tangent = [&](Real angle) {
        const Real t = std::tan(angle);
        const Complex a = std::sqrt(Complex{1} + iu * strength);
        return (Complex{1} + iu * strength) * (t - iu * strength / a * std::atan(t / a));
    };
    if (y > period - width / 2)
        return periodic(c - width / 2, period) +
               width / pi * tangent((y - period + width / 2) * pi / width);
    if (y < width / 2)
        return periodic(c + width / 2, period) + width / pi * tangent((y - width / 2) * pi / width);
    return periodic(x, period);
}
Real CoordinateMap::numerical(Real x) const {
    requireFinite(x, "physical coordinate");
    if (strength != 0)
        throw std::invalid_argument("inverse requires a real map");
    const Real c = periodic(center, period);
    if (width == 0)
        return periodic(x > c || x < c - period ? c : x, period);
    const Real hi = c - width / 2, lo = c + width / 2 - period;
    return periodic(x > hi   ? hi + width / pi * std::atan((x - hi) * pi / width)
                    : x < lo ? lo + width / pi * std::atan((x - lo) * pi / width)
                             : x,
                    period);
}
Real CoordinateMap::numericalDerivative(Real x) const {
    requireFinite(x,"physical coordinate");
    if (width==0) return 1;
    if (strength!=0) throw std::invalid_argument("inverse derivative requires a real map");
    const auto c=periodic(center,period), hi=c-width/2, lo=c+width/2-period;
    const auto distance=x>hi ? x-hi : x<lo ? x-lo : 0;
    const auto t=distance*pi/width;
    return 1/(1+t*t);
}
std::pair<Matrix, std::vector<Complex>> invariantOperator(const InvariantLayer &l) {
    requirePositive(l.wavelength, "wavelength");
    requirePositive(l.period, "period");
    requireFinite(l.bloch, "Bloch");
    requireFinite(l.angleDeg, "tilt");
    if (std::abs(l.angleDeg) >= 90 || (l.mapping && (l.angleDeg != 0 || l.mapping->period != l.period)))
        throw std::invalid_argument("invalid tilt or map period");
    auto e = l.epsilon, x = l.muX, z = l.muZ;
    const Real k0 = twoPi / l.wavelength;
    for (auto &v : x) {
        requireFinite(v, "mu_x");
        if (v == Complex{})
            throw std::invalid_argument("zero mu_x");
        v = Complex{1} / (k0 * v);
    }
    for (auto &v : z) {
        requireFinite(v, "mu_z");
        if (v == Complex{})
            throw std::invalid_argument("zero mu_z");
        v *= k0;
    }
    for (auto &v : e)
        v *= k0;
    auto amu = inverse(piecewiseConvolution(l.boundaries, z, l.order, l.period));
    auto ammu = piecewiseConvolution(l.boundaries, x, l.order, l.period);
    auto ep = piecewiseConvolution(l.boundaries, e, l.order, l.period);
    const auto n = ep.rows();
    std::vector<Complex> beta(n);
    for (std::size_t j = 0; j < n; ++j)
        beta[j] = twoPi / l.period * (Complex{Real(j) - l.order} + l.bloch);
    auto k = l.mapping ? l.mapping->derivative(beta) : Matrix::diagonal(beta);
    const Real t = degToRad(l.angleDeg), ct = std::cos(t), st = std::sin(t);
    auto m1 = Complex{ct * ct} * amu + Complex{st * st} * ammu;
    auto m2 = inverse(Complex{st * st} * amu + Complex{ct * ct} * ammu);
    auto m0 = Complex{st * ct} * (ammu - amu);
    Matrix op(2 * n, 2 * n);
    op.setBlock(0, 0, iu * std::tan(t) * k - iu * (m2 * m0 * k));
    op.setBlock(0, n, m2);
    op.setBlock(n, 0, k * (m1 - m0 * m2 * m0) * k - ep);
    op.setBlock(n, n, -iu * (k * m0 * m2) + iu * std::tan(t) * k);
    return {std::move(op), std::move(beta)};
}
InvariantScattering invariantScattering(const InvariantLayer &l, Real height, std::array<Complex, 2> top,
                                        std::array<Complex, 2> bottom) {
    requireFinite(height, "thickness");
    if (height < 0)
        throw std::invalid_argument("negative thickness");
    auto [op, beta] = invariantOperator(l);
    auto mode = splitModes(op, false);
    const auto n = beta.size();
    const auto exterior = [&](std::array<Complex, 2> material) {
        requireFinite(material[0], "exterior epsilon");
        requireFinite(material[1], "exterior mu");
        if (material[1] == Complex{})
            throw std::invalid_argument("zero exterior permeability");
        if (l.mapping) {
            auto uniform = l;
            uniform.boundaries = {-l.period / 2, l.period / 2};
            uniform.epsilon = {material[0]};
            uniform.muX = uniform.muZ = {material[1]};
            uniform.angleDeg = 0;
            return splitModes(invariantOperator(uniform).first, false).vectors;
        }
        Matrix w(2 * n, 2 * n);
        const Real k0 = twoPi / l.wavelength;
        for (std::size_t j = 0; j < n; ++j) {
            auto kz = std::sqrt(k0 * k0 * material[0] * material[1] - beta[j] * beta[j]);
            if (kz.imag() < 0 || (kz.imag() == 0 && kz.real() < 0))
                kz = -kz;
            w(j, j) = w(j, n + j) = 1;
            w(n + j, j) = iu * kz / (k0 * material[1]);
            w(n + j, n + j) = -w(n + j, j);
        }
        return w;
    };
    InvariantScattering out;
    out.topModes = exterior(top);
    out.bottomModes = exterior(bottom);
    out.eigenvalues = mode.values;
    out.beta = beta;
    out.eigenResidual = eigenResidual(op, mode);
    auto first = modalInterface(out.topModes, mode.vectors);
    propagateMapped(first, mode.values, height);
    std::vector<Complex> shift(2 * n);
    for (std::size_t j = 0; j < 2 * n; ++j)
        shift[j] = boundedExp(-iu * beta[j % n] * height * std::tan(degToRad(l.angleDeg)));
    out.scattering =
        cascadeSelectedPorts(first, modalInterface(leftScaleRows(shift, mode.vectors), out.bottomModes));
    return out;
}
std::pair<Matrix, Matrix> mappedWavevectors(const std::vector<HarmonicIndex> &orders, Vec2 period,
                                            Real wavelength, std::array<Complex, 2> bloch,
                                            const CoordinateMaps &maps) {
    requirePositive(period.x, "period x");
    requirePositive(period.y, "period y");
    requirePositive(wavelength, "wavelength");
    requireFinite(bloch[0], "Bloch x");
    requireFinite(bloch[1], "Bloch y");
    std::set<std::pair<int, int>> unique;
    for (auto h : orders)
        unique.emplace(h.m, h.n);
    if (orders.empty() || unique.size() != orders.size())
        throw std::invalid_argument("orders must be nonempty and distinct");
    std::array<Matrix, 2> out;
    for (int axis = 0; axis < 2; ++axis) {
        const Real d = axis ? period.y : period.x;
        int lo = axis ? orders[0].n : orders[0].m, hi = lo;
        for (auto h : orders) {
            const int i = axis ? h.n : h.m;
            lo = std::min(lo, i);
            hi = std::max(hi, i);
        }
        if (maps[axis] && maps[axis]->period != d)
            throw std::invalid_argument("map period differs from lattice");
        const auto span = static_cast<std::size_t>(static_cast<long long>(hi) - lo + 1);
        std::vector<Complex> beta(span);
        for (std::size_t j = 0; j < span; ++j)
            beta[j] = twoPi / d * (Complex{Real(lo) + Real(j)} + bloch[axis]);
        const auto derivative = maps[axis] ? maps[axis]->derivative(beta) : Matrix::diagonal(beta);
        out[axis] = Matrix(orders.size(), orders.size());
        for (std::size_t r = 0; r < orders.size(); ++r)
            for (std::size_t c = 0; c < orders.size(); ++c) {
                const auto a = orders[r], b = orders[c];
                if ((axis ? a.m == b.m : a.n == b.n))
                    out[axis](r, c) = derivative((axis ? a.n : a.m) - lo, (axis ? b.n : b.m) - lo) *
                                      wavelength / twoPi;
            }
    }
    return {std::move(out[0]), std::move(out[1])};
}
namespace {
std::pair<Matrix, Matrix> mappedLongitudinalOperators(
    const TensorFourierMatrices& t, const Matrix& kx, const Matrix& ky) {
    const auto n = kx.rows();
    if (!n || kx.cols() != n || ky.rows() != n || ky.cols() != n)
        throw std::invalid_argument("wavevectors must be matching nonempty square matrices");
    const auto &e = t.liEpsQ;
    const auto &m = t.liMuQ;
    for (const auto *blocks : {&e, &m})
        for (const auto &row : *blocks)
            for (const auto &b : row)
                if (b.rows() != n || b.cols() != n)
                    throw std::invalid_argument("Li tensor dimensions differ");
    for (const auto* inverse : {&t.liEpsQZzInverse, &t.liMuQZzInverse})
        if (inverse->rows() != n || inverse->cols() != n)
            throw std::invalid_argument("Li longitudinal inverse dimensions differ");
    Matrix ez(n, 4 * n), hz(n, 4 * n);
    ez.setBlock(0, 0, -e[2][0]);
    ez.setBlock(0, n, -e[2][1]);
    ez.setBlock(0, 2 * n, ky);
    ez.setBlock(0, 3 * n, -kx);
    hz.setBlock(0, 0, -ky);
    hz.setBlock(0, n, kx);
    hz.setBlock(0, 2 * n, -m[2][0]);
    hz.setBlock(0, 3 * n, -m[2][1]);
    ez = t.liEpsQZzInverse * ez;
    hz = t.liMuQZzInverse * hz;
    return {std::move(ez), std::move(hz)};
}
} // namespace
Matrix mappedMaxwellOperator(const TensorFourierMatrices &t, const Matrix &kx, const Matrix &ky) {
    const auto n = kx.rows();
    const auto& e = t.liEpsQ;
    const auto& m = t.liMuQ;
    auto [ez, hz] = mappedLongitudinalOperators(t, kx, ky);
    Matrix op(4 * n, 4 * n), r0 = kx * ez + m[1][2] * hz, r1 = ky * ez - m[0][2] * hz,
                             r2 = kx * hz - e[1][2] * ez, r3 = ky * hz + e[0][2] * ez;
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c) {
            r0(r, 2 * n + c) += m[1][0](r, c);
            r0(r, 3 * n + c) += m[1][1](r, c);
            r1(r, 2 * n + c) -= m[0][0](r, c);
            r1(r, 3 * n + c) -= m[0][1](r, c);
            r2(r, c) -= e[1][0](r, c);
            r2(r, n + c) -= e[1][1](r, c);
            r3(r, c) += e[0][0](r, c);
            r3(r, n + c) += e[0][1](r, c);
        }
    op.setBlock(0, 0, r0);
    op.setBlock(n, 0, r1);
    op.setBlock(2 * n, 0, r2);
    op.setBlock(3 * n, 0, r3);
    for (auto v : op.data())
        requireFinite(v, "mapped operator");
    return op;
}
MappedModes mappedModes(const TensorFourierMatrices &t, const Matrix &kx, const Matrix &ky) {
    auto op = mappedMaxwellOperator(t, kx, ky);
    auto e = splitModes(op, true);
    const auto residual = eigenResidual(op, e);
    return {std::move(e.values), std::move(e.vectors), residual};
}
struct MappedStackData {
    Real wavelength;
    Vec2 period;
    Vec2 tilt;
    std::array<Complex, 2> bloch;
    CoordinateMaps maps;
    std::vector<HarmonicIndex> orders;
    std::vector<MappedModes> modes;
    std::vector<Matrix> longitudinalModes;
    std::vector<SMatrix> interfaces;
    Matrix kx, ky;
    std::vector<std::shared_ptr<const PiecewiseMaterialGrid>> materials;
    std::vector<std::optional<FourierFieldRecovery>> recovery;

    Vec2 numerical(Vec2 xy, bool physical, Real z = 0) const {
        if (physical) {
            if (maps[0] && maps[0]->width!=0) xy.x=maps[0]->numerical(xy.x);
            if (maps[1] && maps[1]->width!=0) xy.y=maps[1]->numerical(xy.y);
        }
        return {xy.x-tilt.x*z,xy.y-tilt.y*z};
    }

    void validateThicknesses(const std::vector<Real>& heights) const {
        if (heights.size() + 2 != modes.size())
            throw std::invalid_argument("thickness count differs from interior layer count");
        Real total = 0;
        for (auto h : heights) {
            requireFinite(h, "thickness");
            if (h < 0) throw std::invalid_argument("negative thickness");
            total += h;
        }
        requireFinite(total, "total thickness");
    }
    void requireRealCoordinates() const {
        for (const auto& map : maps)
            if (map && map->width != 0 && map->strength != 0)
                throw std::invalid_argument(
                    "physical coordinates and power require real maps; complex maps expose numerical fields only");
    }
};
MappedStack::MappedStack(const std::vector<TensorFourierMatrices> &tensors,
                         const std::vector<HarmonicIndex> &orders, Vec2 period, Real wavelength,
                         std::array<Complex, 2> bloch, const CoordinateMaps &maps,
                         FieldReconstruction reconstruction, Vec2 tilt) {
    if (tensors.size() < 2)
        throw std::invalid_argument("two exterior media required");
    auto data = std::make_shared<MappedStackData>();
    data->wavelength = wavelength;
    data->period = period;
    requireFinite(tilt.x,"tilt dx/dz"); requireFinite(tilt.y,"tilt dy/dz");
    data->tilt=tilt;
    if (tilt.x!=0 || tilt.y!=0) {
        // The existing local Li recovery assumes vertical material interfaces;
        // tilted normals mix longitudinal and transverse physical components.
        if (reconstruction==FieldReconstruction::Continuous)
            throw std::invalid_argument("tilted propagation currently requires Fourier field reconstruction");
        if (bloch[0].imag()!=0 || bloch[1].imag()!=0)
            throw std::invalid_argument("tilted propagation requires real transverse Bloch parameters");
        for (const auto& map : maps) if (map && map->width!=0)
            throw std::invalid_argument("tilted propagation cannot be combined with coordinate compactification");
    }
    data->bloch = bloch;
    data->maps = maps;
    data->orders = orders;
    auto [kx, ky] = mappedWavevectors(orders, period, wavelength, bloch, maps);
    data->kx=kx; data->ky=ky;
    for (const auto &t : tensors) {
        if (tilt.x!=0 || tilt.y!=0) {
            auto op=mappedMaxwellOperator(t,kx,ky);
            const auto shift=Complex{tilt.x}*kx+Complex{tilt.y}*ky;
            const auto n=orders.size();
            for (std::size_t c=0;c<4;++c)
                op.setBlock(c*n,c*n,op.block(c*n,c*n,n,n)+shift);
            auto modes=splitModes(op,true);
            const auto residual=eigenResidual(op,modes);
            data->modes.push_back({std::move(modes.values),std::move(modes.vectors),residual});
        } else data->modes.push_back(mappedModes(t, kx, ky));
        auto [ez, hz] = mappedLongitudinalOperators(t, kx, ky);
        Matrix longitudinal(2 * orders.size(), 4 * orders.size());
        longitudinal.setBlock(0, 0, ez * data->modes.back().vectors);
        longitudinal.setBlock(orders.size(), 0, hz * data->modes.back().vectors);
        data->longitudinalModes.push_back(std::move(longitudinal));
        auto grid=t.fieldGrid;
        if (grid) validateMaterialGrid(*grid);
        data->materials.push_back(grid);
        data->recovery.emplace_back();
        if (reconstruction==FieldReconstruction::Continuous) {
            auto recoveryTensors=t;
            recoveryTensors.fieldGrid=grid;
            HarmonicBasis basis; basis.orders=orders;
            data->recovery.back().emplace(recoveryTensors,basis,period);
        }
    }
    for (std::size_t j = 1; j < data->modes.size(); ++j)
        data->interfaces.push_back(modalInterface(data->modes[j - 1].vectors, data->modes[j].vectors));
    mData = std::move(data);
}
const std::vector<MappedModes>& MappedStack::modes() const {
    return mData->modes;
}
LeastSquaresResult MappedStack::projectCurrents(const std::vector<Vec2>& points,
    const Matrix& currents, bool physical, const std::vector<Real>& weights, Real referenceZ) const {
    requireFinite(referenceZ,"reference z");
    if (currents.cols()!=4 && currents.cols()!=6)
        throw std::invalid_argument("current samples must have 4 or 6 columns");
    if (physical) mData->requireRealCoordinates();
    auto xy=points;
    for (auto& p : xy) p=mData->numerical(p,physical,referenceZ);
    return projectFieldSamples(xy,currents,mData->orders,mData->period,mData->bloch,weights,false);
}
LeastSquaresResult MappedStack::projectIncident(const std::vector<Vec2>& points,
    const Matrix& fields, bool bottom, bool physical, const std::vector<Real>& weights, Real referenceZ) const {
    requireFinite(referenceZ,"reference z");
    if (physical) mData->requireRealCoordinates();
    if (points.empty() || fields.rows()!=points.size() || fields.cols()!=4 ||
        (!weights.empty() && weights.size()!=points.size()))
        throw std::invalid_argument("incident samples require (P,4) Ex,Ey,Hx,Hy and matching positive weights");
    const auto n=mData->orders.size(), half=2*n;
    const auto& modes=bottom ? mData->modes.back() : mData->modes.front();
    Matrix a(4*points.size(),half), b(4*points.size(),1);
    for (std::size_t p=0;p<points.size();++p) {
        const auto xy=mData->numerical(points[p],physical,referenceZ);
        requireFinite(xy.x,"sample x"); requireFinite(xy.y,"sample y");
        const Real w=weights.empty() ? 1 : weights[p];
        requirePositive(w,"projection weight");
        for (std::size_t c=0;c<4;++c) {
            requireFinite(fields(p,c),"incident sample"); b(4*p+c,0)=std::sqrt(w)*fields(p,c);
        }
        for (std::size_t h=0;h<n;++h) {
            const auto order=mData->orders[h];
            const auto phase=std::sqrt(w)*boundedExp(iu*twoPi*((Real(order.m)+mData->bloch[0])*xy.x/mData->period.x+
                                                             (Real(order.n)+mData->bloch[1])*xy.y/mData->period.y));
            for (std::size_t c=0;c<4;++c) for (std::size_t j=0;j<half;++j)
                a(4*p+c,j)+=phase*modes.vectors(c*n+h,j+(bottom ? half : 0));
        }
    }
    auto result=leastSquares(a,b);
    if (result.rank<half) throw std::invalid_argument("samples do not resolve the incident modal space");
    return result;
}
MappedCurrentSheet MappedStack::pointSheet(Vec3 position, const std::array<Complex,6>& current,
    bool physical, Real apodization, std::optional<std::pair<Tensor3,Tensor3>> host) const {
    requireFinite(position.x,"source x"); requireFinite(position.y,"source y"); requireFinite(position.z,"source z");
    requireFinite(apodization,"apodization");
    if (apodization<0) throw std::invalid_argument("apodization must be nonnegative");
    for (auto v : current) requireFinite(v,"point current");
    if (physical) mData->requireRealCoordinates();
    const auto xy=mData->numerical({position.x,position.y},physical,position.z);
    Real weight=1/(mData->period.x*mData->period.y);
    if (physical) {
        if (mData->maps[0]) weight*=mData->maps[0]->numericalDerivative(position.x);
        if (mData->maps[1]) weight*=mData->maps[1]->numericalDerivative(position.y);
    }
    MappedCurrentSheet result{position.z,Matrix(mData->orders.size(),6),std::move(host)};
    Real maxX=1,maxY=1;
    for (auto h : mData->orders) { maxX=std::max(maxX,std::abs(Real(h.m))); maxY=std::max(maxY,std::abs(Real(h.n))); }
    for (std::size_t h=0;h<mData->orders.size();++h) {
        const auto order=mData->orders[h];
        const Real normalizedX=Real(order.m)/maxX, normalizedY=Real(order.n)/maxY;
        const auto factor=weight*boundedExp(-iu*twoPi*((Real(order.m)+mData->bloch[0])*xy.x/mData->period.x+
                                                       (Real(order.n)+mData->bloch[1])*xy.y/mData->period.y)-
            apodization*(normalizedX*normalizedX+normalizedY*normalizedY));
        for (std::size_t c=0;c<6;++c) result.currents(h,c)=factor*current[c];
    }
    return result;
}
SMatrix MappedStack::scattering(const std::vector<Real> &heights) const {
    mData->validateThicknesses(heights);
    auto out = mData->interfaces.front();
    for (std::size_t j = 0; j < heights.size(); ++j) {
        propagateMapped(out, mData->modes[j + 1].gamma, iu * twoPi / mData->wavelength * heights[j]);
        out = cascadeSelectedPorts(out, mData->interfaces[j + 1]);
    }
    return out;
}

MappedFieldSolution MappedStack::solve(const std::vector<Real>& heights,
    const std::vector<Complex>& top, const std::vector<Complex>& bottom,
    const std::vector<MappedCurrentSheet>& sheets) const {
    mData->validateThicknesses(heights);
    const auto count = 2 * mData->orders.size();
    const auto incident = [&](const std::vector<Complex>& input) {
        if (!input.empty() && input.size() != count)
            throw std::invalid_argument("mapped incident amplitudes must have 2N entries");
        Matrix result(count, 1);
        for (std::size_t i = 0; i < input.size(); ++i) {
            requireFinite(input[i], "mapped incident amplitude");
            result(i, 0) = input[i];
        }
        return result;
    };
    MappedFieldSolution result;
    result.mTop = incident(top);
    result.mBottom = incident(bottom);
    result.mData = mData;
    std::vector<Real> boundaries{0};
    for (auto h : heights) boundaries.push_back(boundaries.back() + h);
    // Coalesce coincident interfaces, including zero-thickness layers. Each
    // new source plane splits propagation only; the eigensystems are reused.
    std::map<Real, Matrix> planes;
    for (auto z : boundaries) planes.try_emplace(z);
    const auto n = mData->orders.size();
    for (const auto& sheet : sheets) {
        requireFinite(sheet.z, "mapped sheet z");
        if (sheet.z < 0 || sheet.z > boundaries.back())
            throw std::invalid_argument("mapped sheet z must lie within the finite stack or on its boundaries");
        const bool full=sheet.currents.cols()==6;
        if (sheet.currents.rows() != n || (!full && sheet.currents.cols() != 4))
            throw std::invalid_argument("mapped sheet currents must have shape (N,4) or (N,6)");
        for (auto value : sheet.currents.data()) requireFinite(value, "mapped sheet current");
        auto& jump = planes[sheet.z];
        if (jump.empty()) jump = Matrix(4 * n, 1);
        bool normal=false;
        if (full) for (std::size_t j=0;j<n;++j)
            normal=normal || sheet.currents(j,2)!=Complex{} || sheet.currents(j,5)!=Complex{};
        Matrix jz(n,1),mz(n,1);
        if (normal) {
            if (!sheet.host) throw std::invalid_argument("normal mapped currents require explicit host epsilon and mu");
            const auto& [eps,mu]=*sheet.host;
            for (const auto* tensor : {&eps,&mu}) for (auto v : tensor->v) requireFinite(v,"source host");
            if (eps(2,2)==Complex{} || mu(2,2)==Complex{})
                throw std::invalid_argument("source host zz components must be nonzero");
            for (std::size_t j=0;j<n;++j) {
                jz(j,0)=sheet.currents(j,2)/eps(2,2); mz(j,0)=sheet.currents(j,5)/mu(2,2);
            }
            const auto dxj=mData->kx*jz, dyj=mData->ky*jz, dxm=mData->kx*mz, dym=mData->ky*mz;
            for (std::size_t j=0;j<n;++j) {
                jump(j,0)+=dxj(j,0)+mu(1,2)*mz(j,0);
                jump(n+j,0)+=dyj(j,0)-mu(0,2)*mz(j,0);
                jump(2*n+j,0)+=dxm(j,0)-eps(1,2)*jz(j,0);
                jump(3*n+j,0)+=dym(j,0)+eps(0,2)*jz(j,0);
            }
        }
        for (std::size_t j = 0; j < n; ++j) {
            jump(j, 0) -= sheet.currents(j, full ? 4 : 3);
            jump(n + j, 0) += sheet.currents(j, full ? 3 : 2);
            jump(2 * n + j, 0) += sheet.currents(j, 1);
            jump(3 * n + j, 0) -= sheet.currents(j, 0);
        }
    }
    std::vector<Matrix> jumps;
    for (auto& [z, jump] : planes) {
        for (auto value : jump.data()) requireFinite(value, "summed mapped sheet jump");
        if (!jump.empty() && maxAbs(jump)>0) result.mSourceDepths.push_back(z);
        result.mBoundaries.push_back(z);
        jumps.push_back(std::move(jump));
    }
    result.mMedia.push_back(0);
    for (std::size_t j = 0; j + 1 < result.mBoundaries.size(); ++j)
        result.mMedia.push_back(static_cast<std::size_t>(
            std::upper_bound(boundaries.begin(), boundaries.end(), result.mBoundaries[j]) - boundaries.begin()));
    result.mMedia.push_back(mData->modes.size() - 1);
    PreparedStack stack;
    stack.totalHarmonics = static_cast<int>(mData->orders.size());
    stack.media.reserve(result.mMedia.size());
    for (std::size_t i = 0; i < result.mMedia.size(); ++i) {
        const auto& modes = mData->modes[result.mMedia[i]];
        LayerModes layer;
        layer.W = modes.vectors;
        layer.gamma = modes.gamma;
        layer.kind = LayerComputationKind::PatternedRcwa;
        const auto height = i > 0 && i + 1 < result.mMedia.size() ?
            result.mBoundaries[i] - result.mBoundaries[i - 1] : 0;
        updateLayerPropagation(layer, height, mData->wavelength);
        stack.media.push_back(std::move(layer));
    }
    result.mAmplitudes = solveStackAmplitudes(stack, result.mTop, result.mBottom, jumps);
    return result;
}

Matrix MappedFieldSolution::fields(const std::vector<Vec3>& points, bool physicalCoordinates, bool upperTrace) const {
    if (physicalCoordinates) mData->requireRealCoordinates();
    const auto n = mData->orders.size(), half = 2 * n;
    const auto& boundaries = mBoundaries;
    Matrix out(points.size(), 6);
    // Group depths without retaining O(points * harmonics) Fourier vectors.
    std::map<Real, std::vector<std::size_t>> depths;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto p = points[i];
        requireFinite(p.x, "field x");
        requireFinite(p.y, "field y");
        requireFinite(p.z, "field z");
        depths[p.z].push_back(i);
    }
    for (const auto& [z, indices] : depths) {
        const auto plane = upperTrace ? std::lower_bound(boundaries.begin(), boundaries.end(), z) :
                                        std::upper_bound(boundaries.begin(), boundaries.end(), z);
        const auto region = static_cast<std::size_t>(plane - boundaries.begin());
        const auto medium = mMedia[region];
        const auto& modes = mData->modes[medium];
        const bool substrate = region + 1 == mMedia.size();
        const Matrix& down = region == 0 ? mTop : substrate ?
            mAmplitudes.transmitted : mAmplitudes.layerDownTop[region - 1];
        const Matrix& up = region == 0 ? mAmplitudes.reflected : substrate ?
            mBottom : mAmplitudes.layerUpBottom[region - 1];
        const Real downDistance = z - (region == 0 ? 0 : boundaries[region - 1]);
        const Real upDistance = z - (substrate ? boundaries.back() : boundaries[region]);
        Matrix amplitudes(4 * n, 1);
        const Complex scale = iu * twoPi / mData->wavelength;
        for (std::size_t j = 0; j < half; ++j) {
            // Do not exponentiate a growing, unexcited evanescent input.
            if (down(j, 0) != Complex{})
                amplitudes(j, 0) = down(j, 0) * boundedExp(scale * modes.gamma[j] * downDistance);
            if (up(j, 0) != Complex{})
                amplitudes(half + j, 0) = up(j, 0) * boundedExp(scale * modes.gamma[half + j] * upDistance);
        }
        const auto transverse = modes.vectors * amplitudes;
        const auto longitudinal = mData->longitudinalModes[medium] * amplitudes;
        Matrix values(n, 6);
        for (std::size_t j = 0; j < n; ++j) {
            values(j, 0) = transverse(j, 0);
            values(j, 1) = transverse(n + j, 0);
            values(j, 2) = longitudinal(j, 0);
            values(j, 3) = transverse(2 * n + j, 0);
            values(j, 4) = transverse(3 * n + j, 0);
            values(j, 5) = longitudinal(n + j, 0);
        }
        if (mData->recovery[medium]) {
            std::vector<Vec2> xy;
            xy.reserve(indices.size());
            for (auto i : indices) xy.push_back(mData->numerical({points[i].x,points[i].y},physicalCoordinates,z));
            const auto recovered=mData->recovery[medium]->sample(values,xy,mData->bloch);
            for (std::size_t i=0;i<indices.size();++i)
                for (std::size_t c=0;c<6;++c) out(indices[i],c)=recovered(i,c);
            continue;
        }
        for (const auto i : indices) {
            const auto p = points[i];
            const auto xy=mData->numerical({p.x,p.y},physicalCoordinates,z);
            for (std::size_t j = 0; j < n; ++j) {
                const auto h = mData->orders[j];
                const auto phase = boundedExp(iu * twoPi * (
                    (Real(h.m) + mData->bloch[0]) * xy.x / mData->period.x +
                    (Real(h.n) + mData->bloch[1]) * xy.y / mData->period.y));
                for (std::size_t c = 0; c < 6; ++c) out(i, c) += phase * values(j, c);
            }
            for (std::size_t c = 0; c < 6; ++c) requireFinite(out(i, c), "mapped field");
        }
    }
    return out;
}
std::vector<PowerDensity> MappedFieldSolution::powerDensity(const std::vector<Vec3>& points,
    bool physicalCoordinates, bool upperTrace) const {
    mData->requireRealCoordinates();
    const auto f=fields(points,physicalCoordinates,upperTrace);
    std::vector<PowerDensity> out;
    out.reserve(points.size());
    for (std::size_t i=0;i<points.size();++i) {
        const auto p=points[i];
        const auto plane=upperTrace ? std::lower_bound(mBoundaries.begin(),mBoundaries.end(),p.z) :
                                     std::upper_bound(mBoundaries.begin(),mBoundaries.end(),p.z);
        const auto& grid=mData->materials[mMedia[plane-mBoundaries.begin()]];
        if (!grid) throw std::invalid_argument("mapped material loss requires a material grid");
        const auto xy=mData->numerical({p.x,p.y},physicalCoordinates,p.z);
        const auto interval=[](const std::vector<Real>& axis,Real coordinate) {
            coordinate-=std::floor(coordinate+Real{.5});
            return static_cast<std::size_t>(std::upper_bound(axis.begin(),axis.end(),coordinate)-axis.begin()-1);
        };
        const auto x=interval(grid->x,xy.x/mData->period.x-grid->originFraction.x);
        const auto y=interval(grid->y,xy.y/mData->period.y-grid->originFraction.y);
        const auto cell=y*(grid->x.size()-1)+x;
        out.push_back(fieldPowerDensity({f(i,0),f(i,1),f(i,2),f(i,3),f(i,4),f(i,5)},
            {grid->epsilon[cell],grid->mu[cell]},mData->wavelength));
        requireFinite(out.back().electricLoss,"electric loss");
        requireFinite(out.back().magneticLoss,"magnetic loss");
    }
    return out;
}
std::vector<std::array<Real,3>> MappedFieldSolution::poynting(
    const std::vector<Vec3>& points, bool physicalCoordinates, bool upperTrace) const {
    mData->requireRealCoordinates();
    const auto f=fields(points,physicalCoordinates,upperTrace);
    std::vector<std::array<Real,3>> out(points.size());
    for (std::size_t i=0; i<points.size(); ++i)
        for (std::size_t a=0; a<3; ++a) {
            const auto b=(a+1)%3, c=(a+2)%3;
            out[i][a]=Real{.5}*std::real(f(i,b)*std::conj(f(i,3+c))-f(i,c)*std::conj(f(i,3+b)));
            requireFinite(out[i][a], "mapped Poynting vector");
        }
    return out;
}
Real MappedFieldSolution::flux(const std::vector<Vec3>& points, const std::vector<Real>& weights,
                              Vec3 normal, bool physicalCoordinates, bool upperTrace) const {
    if (weights.size()!=points.size())
        throw std::invalid_argument("surface quadrature weights must match points");
    requireFinite(normal.x,"surface normal x");
    requireFinite(normal.y,"surface normal y");
    requireFinite(normal.z,"surface normal z");
    const Real length=std::hypot(normal.x,normal.y,normal.z);
    if (!(length>0) || !std::isfinite(length))
        throw std::invalid_argument("surface normal must be finite and nonzero");
    for (auto w:weights) {
        requireFinite(w,"surface quadrature weight");
        if (w<0) throw std::invalid_argument("surface quadrature weights must be nonnegative");
    }
    const auto p=poynting(points,physicalCoordinates,upperTrace);
    Real result=0;
    for (std::size_t i=0; i<points.size(); ++i)
        result += weights[i]*(p[i][0]*(normal.x/length)+p[i][1]*(normal.y/length)+p[i][2]*(normal.z/length));
    requireFinite(result,"surface flux");
    return result;
}

namespace {
std::pair<std::vector<Real>, std::vector<Real>> gaussRule(int order) {
    std::vector<Real> nodes(order), weights(order);
    for (int i=0; i<(order+1)/2; ++i) {
        Real root=std::cos(pi*(i+Real{.75})/(order+Real{.5}));
        Real derivative{};
        for (int iteration=0; iteration<32; ++iteration) {
            Real p0=1, p1=root;
            for (int j=2; j<=order; ++j) {
                const Real next=((2*j-1)*root*p1-(j-1)*p0)/j;
                p0=p1; p1=next;
            }
            if (order==1) { p0=1; p1=root; }
            derivative=order*(root*p1-p0)/(root*root-1);
            const Real change=p1/derivative;
            root-=change;
            if (std::abs(change)<Real{8}*std::numeric_limits<Real>::epsilon()) break;
            if (iteration==31) throw std::runtime_error("Gauss-Legendre quadrature did not converge");
        }
        const Real weight=Real{2}/((Real{1}-root*root)*derivative*derivative);
        nodes[i]=-root; nodes[order-1-i]=root;
        weights[i]=weights[order-1-i]=weight;
    }
    return {std::move(nodes),std::move(weights)};
}
} // namespace

MappedBalanceResult MappedFieldSolution::balance(
    const std::array<std::array<Real,2>,3>& bounds, std::array<int,3> order,
    const std::array<std::vector<Real>,3>& splits) const {
    mData->requireRealCoordinates();
    for (int axis=0; axis<3; ++axis) {
        if (order[axis]<1 || order[axis]>256)
            throw std::invalid_argument("balance quadrature orders must be in 1..256");
        for (Real edge:bounds[axis]) requireFinite(edge,"balance bound");
        if (bounds[axis][1]<=bounds[axis][0])
            throw std::invalid_argument("balance bounds must increase");
        for (Real cut:splits[axis]) requireFinite(cut,"balance split");
    }
    std::array<std::vector<Real>,3> edges, nodes, weights;
    for (int axis=0; axis<3; ++axis) {
        edges[axis]={bounds[axis][0],bounds[axis][1]};
        edges[axis].insert(edges[axis].end(),splits[axis].begin(),splits[axis].end());
        if (axis==2) {
            edges[axis].insert(edges[axis].end(),mBoundaries.begin(),mBoundaries.end());
            edges[axis].insert(edges[axis].end(),mSourceDepths.begin(),mSourceDepths.end());
        }
        auto& e=edges[axis];
        e.erase(std::remove_if(e.begin(),e.end(),[&](Real value) {
            return value<bounds[axis][0] || value>bounds[axis][1];
        }),e.end());
        std::sort(e.begin(),e.end());e.erase(std::unique(e.begin(),e.end()),e.end());
        const auto [root,weight]=gaussRule(order[axis]);
        for (std::size_t segment=1; segment<e.size(); ++segment) {
            const Real center=(e[segment-1]+e[segment])/2;
            const Real half=(e[segment]-e[segment-1])/2;
            for (int j=0; j<order[axis]; ++j) {
                nodes[axis].push_back(center+half*root[j]);
                weights[axis].push_back(half*weight[j]);
            }
        }
    }
    const auto xy=checkedProduct(nodes[0].size(),nodes[1].size(),"balance plane");
    if (xy>1000000) throw std::invalid_argument("balance plane exceeds one million quadrature samples");
    const auto plane=[&](Real z) {
        std::vector<Vec3> points;
        std::vector<Real> area;
        points.reserve(xy);area.reserve(xy);
        for (std::size_t y=0;y<nodes[1].size();++y)
            for (std::size_t x=0;x<nodes[0].size();++x) {
                points.push_back({nodes[0][x],nodes[1][y],z});
                area.push_back(weights[0][x]*weights[1][y]);
            }
        return std::pair{std::move(points),std::move(area)};
    };
    MappedBalanceResult result;
    for (std::size_t segment=1;segment<edges[2].size();++segment) {
        MappedBalanceInterval interval{{edges[2][segment-1],edges[2][segment]}};
        for (int j=0;j<order[2];++j) {
            const auto k=(segment-1)*order[2]+j;
            const auto [points,area]=plane(nodes[2][k]);
            const auto density=powerDensity(points,true);
            for (std::size_t p=0;p<density.size();++p) {
                const Real weight=weights[2][k]*area[p];
                interval.electric+=weight*density[p].electricLoss;
                interval.magnetic+=weight*density[p].magneticLoss;
            }
        }
        result.electric+=interval.electric;
        result.magnetic+=interval.magnetic;
        result.intervals.push_back(interval);
    }
    for (int axis=0;axis<3;++axis) for (int side=0;side<2;++side) {
        Vec3 normal{};
        (axis==0?normal.x:axis==1?normal.y:normal.z)=side?Real{1}:Real{-1};
        Real fluxSum{};
        if (axis==2) {
            const auto [points,area]=plane(bounds[2][side]);
            fluxSum=flux(points,area,normal,true,side==1);
        } else {
            const int free=axis==0?1:0;
            for (std::size_t z=0;z<nodes[2].size();++z) {
                std::vector<Vec3> points;
                std::vector<Real> area;
                points.reserve(nodes[free].size());area.reserve(nodes[free].size());
                for (std::size_t j=0;j<nodes[free].size();++j) {
                    points.push_back(axis==0 ? Vec3{bounds[0][side],nodes[1][j],nodes[2][z]} :
                                               Vec3{nodes[0][j],bounds[1][side],nodes[2][z]});
                    area.push_back(weights[free][j]*weights[2][z]);
                }
                fluxSum+=flux(points,area,normal,true);
            }
        }
        result.faceFlux[2*axis+side]=fluxSum;
        result.outward+=fluxSum;
    }
    for (Real depth:mSourceDepths) if (bounds[2][0]<depth && depth<bounds[2][1]) {
        const auto [points,area]=plane(depth);
        const Real supplied=flux(points,area,{0,0,1},true)-
                            flux(points,area,{0,0,1},true,true);
        result.sources.push_back({depth,supplied});
        result.supplied+=supplied;
    }
    result.absorbed=result.electric+result.magnetic;
    result.residual=result.supplied-result.outward-result.absorbed;
    for (Real value:{result.electric,result.magnetic,result.outward,result.supplied,result.residual})
        requireFinite(value,"mapped balance");
    return result;
}

struct ResonanceData {
    std::vector<ResonanceProblem::Layer> layers;
    std::vector<std::pair<std::size_t,Real>> segments;
    std::vector<Real> boundaries;
    std::vector<HarmonicIndex> orders;
    Vec2 period;
    Real referenceK0{};
    std::array<ComplexFunction,2> top,bottom;
    std::array<Complex,2> bloch;
    std::vector<std::array<Complex,2>> transverse;
    std::array<std::vector<Complex>,2> referenceQ;
    Matrix kx,ky;
};
struct ResonanceModeData {
    std::shared_ptr<const ResonanceData> problem;
    std::vector<Matrix> states,operators;
    std::vector<TensorFourierMatrices> tensors;
    Matrix right,left;
};

namespace {
Real frobenius(const Matrix& a) {
    Real sum{};
    for (Complex value:a.data()) sum+=std::norm(value);
    return std::sqrt(sum);
}
std::pair<Matrix,Real> analyticDerivative(const std::function<Matrix(Complex)>& function,
                                         Complex point,std::optional<Real> step={}) {
    Real h=step.value_or(Real{1e-4}*std::max(Real{1},std::abs(point)));
    if (!std::isfinite(h) || h<=0) throw std::invalid_argument("derivative step must be positive and finite");
    // A pole can be analytic while the initial stencil crosses a nearby
    // radiation threshold. Refine automatic steps; preserve explicit steps
    // and the independent real/imaginary-direction analyticity check.
    const int attempts=step?1:12;
    for (int attempt=0;attempt<attempts;++attempt,h/=2) {
        try {
            const Matrix coarse=(function(point+h)-function(point-h))*Complex{1/(2*h)};
            const Matrix fine=(function(point+h/2)-function(point-h/2))*Complex{1/h};
            const Matrix result=(Real{4}*fine-coarse)*Complex{Real{1}/3};
            const Matrix vertical=(function(point+iu*(h/2))-function(point-iu*(h/2)))*(Real{1}/(iu*h));
            const Real scale=std::max(frobenius(result),std::numeric_limits<Real>::min());
            const Real error=std::max(frobenius(result-fine),frobenius(result-vertical))/scale;
            if (std::isfinite(error) && error<=Real{2e-5}) return {result,error};
        } catch (const std::invalid_argument&) {
            if (attempt+1==attempts) throw;
        }
    }
    throw std::invalid_argument("matching/material derivative is not converged or analytic");
}
void checkFrequency(Complex k) {
    requireFinite(k,"complex frequency");
    if (k==Complex{}) throw std::invalid_argument("complex frequency must be nonzero");
}
TensorFourierMatrices scaledTensors(TensorFourierMatrices t,Complex factor) {
    for (auto* blocks:{&t.liEpsQ,&t.liMuQ})
        for (auto& row:*blocks) for (auto& block:row) block=factor*block;
    t.liEpsQZzInverse=(Complex{1}/factor)*t.liEpsQZzInverse;
    t.liMuQZzInverse=(Complex{1}/factor)*t.liMuQZzInverse;
    return t;
}
std::pair<Matrix,Matrix> resonanceComponents(const Matrix& state,
                                             const TensorFourierMatrices& tensor,
                                             const ResonanceData& p) {
    const auto n=p.orders.size();
    const Matrix ex=state.block(0,0,n,1),ey=state.block(n,0,n,1);
    const Matrix hx=state.block(2*n,0,n,1),hy=state.block(3*n,0,n,1);
    const Matrix ez=tensor.liEpsQZzInverse*(p.ky*hx-p.kx*hy-
        tensor.liEpsQ[2][0]*ex-tensor.liEpsQ[2][1]*ey);
    const Matrix hz=tensor.liMuQZzInverse*(p.kx*ey-p.ky*ex-
        tensor.liMuQ[2][0]*hx-tensor.liMuQ[2][1]*hy);
    Matrix e(3*n,1),h(3*n,1);
    e.setBlock(0,0,ex);e.setBlock(n,0,ey);e.setBlock(2*n,0,ez);
    h.setBlock(0,0,hx);h.setBlock(n,0,hy);h.setBlock(2*n,0,hz);
    return {std::move(e),std::move(h)};
}
Matrix constitutiveBlock(const TensorFourierMatrices& t,bool electric) {
    const auto& blocks=electric?t.liEpsQ:t.liMuQ;
    const auto n=blocks[0][0].rows();
    Matrix out(3*n,3*n);
    for (std::size_t r=0;r<3;++r) for (std::size_t c=0;c<3;++c)
        out.setBlock(r*n,c*n,blocks[r][c]);
    return out;
}
Complex radiationRadicand(Complex epsMuK2,Complex x,Complex y) {
    const Complex value=epsMuK2-x*x-y*y;
    const Real scale=std::abs(epsMuK2)+std::norm(x)+std::norm(y);
    // Test before taking a square root: cancellation at a grazing order
    // otherwise turns roundoff into an apparently nonzero longitudinal k.
    if (std::abs(value)<=Real{64}*std::numeric_limits<Real>::epsilon()*scale)
        throw std::invalid_argument("outgoing basis reached a Rayleigh threshold");
    return value;
}
Matrix outgoingPort(const ResonanceData& p,Complex k,bool top) {
    const auto& models=top?p.top:p.bottom;
    const int side=top?0:1;
    const Complex eps=models[0](k),mu=models[1](k);
    requireFinite(eps,"exterior epsilon");requireFinite(mu,"exterior mu");
    if (eps==Complex{} || mu==Complex{}) throw std::invalid_argument("zero exterior constitutive value");
    const auto n=p.orders.size();
    Matrix w(4*n,2*n);
    for (std::size_t j=0;j<n;++j) {
        const auto [x,y]=p.transverse[j];
        const Complex q0=p.referenceQ[side][j];
        const Complex ratio=radiationRadicand(eps*mu*k*k,x,y)/(q0*q0);
        if (ratio.real()<=0 && std::abs(ratio.imag())<Real{1e-12})
            throw std::invalid_argument("frequency crossed outgoing radiation branch cut");
        Complex q=q0*std::sqrt(ratio);
        if (std::abs(q)<Real{1e-12}*p.referenceK0)
            throw std::invalid_argument("outgoing basis reached a Rayleigh threshold");
        if (top) q=-q;
        w(j,j)=w(n+j,n+j)=1;
        w(2*n+j,j)=-x*y/(q*k*mu);
        w(2*n+j,n+j)=-(q*q+y*y)/(q*k*mu);
        w(3*n+j,j)=(q*q+x*x)/(q*k*mu);
        w(3*n+j,n+j)=x*y/(q*k*mu);
    }
    return w;
}
struct ResonanceAssembly {
    Matrix matching,top,bottom;
    std::vector<Matrix> operators;
    std::vector<TensorFourierMatrices> tensors;
};
ResonanceAssembly assembleResonance(const ResonanceData& p,Complex k) {
    checkFrequency(k);
    ResonanceAssembly out;
    out.top=outgoingPort(p,k,true);out.bottom=outgoingPort(p,k,false);
    for (const auto& layer:p.layers) {
        auto tensor=scaledTensors(layer(k),k/p.referenceK0);
        out.operators.push_back(mappedMaxwellOperator(tensor,p.kx,p.ky));
        out.tensors.push_back(std::move(tensor));
    }
    const auto count=p.segments.size(),d=4*p.orders.size(),half=d/2;
    out.matching=Matrix(d*count,d*count);
    for (std::size_t segment=0;segment<count;++segment) {
        const auto [layer,height]=p.segments[segment];
        const Matrix prop=matrixExponential(iu*p.referenceK0*height*out.operators[layer]);
        if (segment==0) out.matching.setBlock(0,0,prop*out.top);
        else out.matching.setBlock(d*segment,half+d*(segment-1),prop);
        if (segment+1==count) out.matching.setBlock(d*segment,d*count-half,-out.bottom);
        else out.matching.setBlock(d*segment,half+d*segment,-Matrix::identity(d));
    }
    return out;
}
} // namespace

ResonanceProblem::ResonanceProblem(std::vector<Layer> layers,std::vector<Real> thicknesses,
    std::vector<HarmonicIndex> orders,Vec2 period,Real referenceK0,
    std::array<ComplexFunction,2> top,std::array<ComplexFunction,2> bottom,
    std::array<Complex,2> bloch,std::vector<int> subdivisions) {
    if (layers.empty() || layers.size()!=thicknesses.size() || orders.empty() ||
        !std::isfinite(referenceK0) || referenceK0<=0 ||
        !std::isfinite(period.x) || !std::isfinite(period.y) || period.x<=0 || period.y<=0)
        throw std::invalid_argument("invalid resonance layers, basis, reference frequency or period");
    if (subdivisions.empty()) subdivisions.assign(layers.size(),1);
    if (subdivisions.size()!=layers.size()) throw std::invalid_argument("subdivisions must match layers");
    std::set<std::pair<int,int>> unique;
    for (auto order:orders) if (!unique.emplace(order.m,order.n).second)
        throw std::invalid_argument("resonance Fourier orders must be unique");
    for (Complex b:bloch) requireFinite(b,"resonance Bloch coordinate");
    auto data=std::make_shared<ResonanceData>();
    data->layers=std::move(layers);data->orders=std::move(orders);
    data->period=period;data->referenceK0=referenceK0;data->bloch=bloch;
    data->top=std::move(top);data->bottom=std::move(bottom);
    data->boundaries.push_back(0);
    for (std::size_t j=0;j<thicknesses.size();++j) {
        requireFinite(thicknesses[j],"resonance layer thickness");
        if (thicknesses[j]<=0 || subdivisions[j]<1)
            throw std::invalid_argument("resonance thickness/subdivisions must be positive");
        const Real step=thicknesses[j]/subdivisions[j];
        for (int q=0;q<subdivisions[j];++q) {
            data->segments.emplace_back(j,step);
            data->boundaries.push_back(data->boundaries.back()+step);
        }
    }
    const auto k=mappedWavevectors(data->orders,period,twoPi/referenceK0,bloch);
    data->kx=k.first;data->ky=k.second;
    for (auto order:data->orders)
        data->transverse.push_back({twoPi*(Real(order.m)+bloch[0])/period.x,
                                    twoPi*(Real(order.n)+bloch[1])/period.y});
    for (int side=0;side<2;++side) {
        const auto& models=side==0?data->top:data->bottom;
        const Complex eps=models[0](referenceK0),mu=models[1](referenceK0);
        requireFinite(eps,"reference exterior epsilon");requireFinite(mu,"reference exterior mu");
        if (eps.real()<=0 || mu.real()<=0 ||
            std::abs(eps.imag())+std::abs(mu.imag())>Real{1e-13})
            throw std::invalid_argument("radiation anchor requires positive lossless isotropic ports");
        for (const auto& [x,y]:data->transverse) {
            const Complex q=std::sqrt(radiationRadicand(eps*mu*referenceK0*referenceK0,x,y));
            if (std::abs(q)<Real{1e-12}*referenceK0)
                throw std::invalid_argument("radiation anchor is at a Rayleigh threshold");
            data->referenceQ[side].push_back(q);
        }
    }
    mData=std::move(data);
}
Matrix ResonanceProblem::matrix(Complex k0) const { return assembleResonance(*mData,k0).matching; }

std::vector<ResonanceMode> ResonanceProblem::solveModes(Complex initial,RootOptions options,
                                                     const ResonanceMode* previous) const {
    validateRootOptions(options);
    const auto anchor=matrix(initial);
    const auto svd=singularSystem(anchor);
    const auto size=anchor.rows();
    // Border the complete smallest singular subspace. This keeps the root
    // objective finite at symmetry-enforced semisimple degeneracies.
    std::size_t border=1;
    while (border<size && std::abs(svd.values[size-1-border]-svd.values.back()) <=
           Real{1e-7}*svd.values.front()) ++border;
    std::size_t selected=size-1;
    if (previous && border==1) {
        if (previous->matchingSize()!=size) throw std::invalid_argument("continuation matching basis changed");
        Real best=-1;
        for (std::size_t c=0;c<size;++c) {
            Complex product{};
            for (std::size_t j=0;j<size;++j)
                product+=svd.rightAdjoint(c,j)*previous->mData->right(j,0);
            if (std::norm(product)>best) {best=std::norm(product);selected=c;}
        }
    }
    Matrix u(size,border),v(size,border);
    for (std::size_t c=0;c<border;++c) for (std::size_t j=0;j<size;++j) {
        const auto index=border==1?selected:size-1-c;
        u(j,c)=svd.left(j,index);
        v(j,c)=std::conj(svd.rightAdjoint(index,j));
    }
    const auto objective=[&](Complex k) {
        Matrix bordered(size+border,size+border),rhs(size+border,border);
        bordered.setBlock(0,0,matrix(k));
        bordered.setBlock(0,size,u);
        for (std::size_t c=0;c<border;++c) {
            for (std::size_t j=0;j<size;++j) bordered(size+c,j)=std::conj(v(j,c));
            rhs(size+c,c)=1;
        }
        const auto solution=solveLinear(bordered,rhs);
        Complex trace{};
        for (std::size_t c=0;c<border;++c) trace+=solution(size+c,c);
        return trace/Real(border);
    };
    const auto found=findComplexRoot(objective,{initial},options);
    if (!found.converged) throw std::runtime_error("resonance root did not converge: "+found.status);
    auto assembled=assembleResonance(*mData,found.root);
    const auto final=singularSystem(assembled.matching);
    const Real residual=final.values.back()/final.values.front();
    if (residual>options.residualTolerance)
        throw std::runtime_error("resonance failed independent outgoing singular check");
    std::size_t multiplicity=1;
    while (multiplicity<size && final.values[size-1-multiplicity] <=
        std::max(options.residualTolerance,Real{100}*std::numeric_limits<Real>::epsilon())*final.values.front())
        ++multiplicity;
    const auto [derivative,error]=analyticDerivative([&](Complex k) {return matrix(k);},found.root);
    Matrix leftAdjoint(multiplicity,size),right(size,multiplicity);
    for (std::size_t c=0;c<multiplicity;++c) for (std::size_t j=0;j<size;++j) {
        leftAdjoint(c,j)=std::conj(final.left(j,size-1-c));
        right(j,c)=std::conj(final.rightAdjoint(size-1-c,j));
    }
    const auto projected=leftAdjoint*(derivative*right);
    const auto pairingValues=singularSystem(projected).values;
    if (pairingValues.back()<=Real{1e-12}*frobenius(derivative))
        throw std::invalid_argument("defective outgoing pole has singular subspace derivative");
    std::vector<ResonanceMode> modes;
    for (std::size_t column=0;column<multiplicity;++column) {
        Matrix right(size,1),left(size,1);
        std::size_t pivot=0;
        for (std::size_t j=0;j<size;++j) {
            right(j,0)=std::conj(final.rightAdjoint(size-1-column,j));
            left(j,0)=final.left(j,size-1-column);
            if (std::abs(right(j,0))>std::abs(right(pivot,0))) pivot=j;
        }
        const Complex phase=std::conj(right(pivot,0))/std::abs(right(pivot,0));
        right=phase*right;
        Complex pairing{};
        for (std::size_t j=0;j<size;++j) {
            Complex value{};
            for (std::size_t c=0;c<size;++c) value+=derivative(j,c)*right(c,0);
            pairing+=std::conj(left(j,0))*value;
        }
        if (multiplicity==1 && std::abs(pairing)<=Real{1e-12}*frobenius(derivative))
            throw std::invalid_argument("pole derivative pairing is singular or ill-conditioned");
        auto data=std::make_shared<ResonanceModeData>();
        data->problem=mData;data->operators=assembled.operators;
        data->tensors=assembled.tensors;
        data->right=std::move(right);data->left=std::move(left);
        const auto d=4*mData->orders.size(),half=d/2,count=mData->segments.size();
        data->states.push_back(assembled.top*data->right.block(0,0,half,1));
        for (std::size_t j=0;j+1<count;++j)
            data->states.push_back(data->right.block(half+d*j,0,d,1));
        data->states.push_back(assembled.bottom*data->right.block(size-half,0,half,1));
        ResonanceMode mode;
        mode.k0=found.root;mode.residual=residual;mode.derivativePairing=pairing;
        mode.derivativeError=error;mode.singularValues=final.values;
        mode.qualityFactor=found.root.real()>0 && found.root.imag()<0 ?
            -found.root.real()/(2*found.root.imag()):std::numeric_limits<Real>::quiet_NaN();
        mode.mData=std::move(data);
        mode.multiplicity=multiplicity;
        modes.push_back(std::move(mode));
    }
    return modes;
}

ResonanceMode ResonanceProblem::solve(Complex initial,RootOptions options) const {
    auto modes=solveModes(initial,options);
    if (modes.size()!=1) throw std::invalid_argument("degenerate outgoing pole needs subspace normalization");
    return std::move(modes.front());
}

Vec2 ResonanceProblem::period() const { return mData->period; }
ResonanceProblem ResonanceProblem::withBloch(std::array<Complex,2> bloch,
                                           std::optional<Real> referenceK0) const {
    std::vector<Real> thicknesses(mData->layers.size());
    std::vector<int> subdivisions(mData->layers.size());
    for (const auto& [layer,height]:mData->segments) {
        thicknesses[layer]+=height;
        ++subdivisions[layer];
    }
    return ResonanceProblem(mData->layers,thicknesses,mData->orders,mData->period,
        referenceK0.value_or(mData->referenceK0),mData->top,mData->bottom,bloch,subdivisions);
}

Matrix ResonanceMode::trackingVector() const {
    const auto& p=*mData->problem;
    const auto n=4*p.orders.size();
    Matrix out(n*p.segments.size(),1);
    Real norm=0;
    for (std::size_t j=0;j<p.segments.size();++j) {
        const auto [layer,height]=p.segments[j];
        const auto state=matrixExponential(iu*p.referenceK0*(height/2)*mData->operators[layer])*mData->states[j];
        for (std::size_t r=0;r<n;++r) {
            out(j*n+r,0)=std::sqrt(height)*state(r,0);
            norm+=std::norm(out(j*n+r,0));
        }
    }
    if (!std::isfinite(norm) || norm<=0) throw std::runtime_error("invalid resonance tracking field");
    return out*Complex{1/std::sqrt(norm)};
}

std::size_t ResonanceMode::matchingSize() const { return mData->right.rows(); }
Matrix ResonanceMode::residue(const Matrix& rhs) const {
    if (multiplicity!=1) throw std::invalid_argument("residue requires an isolated simple pole");
    if (rhs.rows()!=matchingSize() || rhs.cols()==0)
        throw std::invalid_argument("residue RHS must match outgoing matrix rows");
    Matrix out(matchingSize(),rhs.cols());
    for (std::size_t c=0;c<rhs.cols();++c) {
        Complex amplitude{};
        for (std::size_t j=0;j<matchingSize();++j)
            amplitude+=std::conj(mData->left(j,0))*rhs(j,c);
        amplitude/=derivativePairing;
        for (std::size_t j=0;j<matchingSize();++j) out(j,c)=amplitude*mData->right(j,0);
    }
    return out;
}

Matrix ResonanceMode::fields(const std::vector<Vec3>& points) const {
    const auto& p=*mData->problem;
    Matrix result(points.size(),6);
    for (std::size_t i=0;i<points.size();++i) {
        const auto point=points[i];
        requireFinite(point.x,"resonance x");requireFinite(point.y,"resonance y");
        requireFinite(point.z,"resonance z");
        if (point.z<0 || point.z>p.boundaries.back())
            throw std::invalid_argument("resonance field point is outside finite stack");
        auto it=std::upper_bound(p.boundaries.begin(),p.boundaries.end(),point.z);
        const std::size_t segment=std::min(p.segments.size()-1,
            static_cast<std::size_t>(it-p.boundaries.begin()-1));
        const auto layer=p.segments[segment].first;
        const auto state=matrixExponential(iu*p.referenceK0*(point.z-p.boundaries[segment])*
            mData->operators[layer])*mData->states[segment];
        const auto [e,h]=resonanceComponents(state,mData->tensors[layer],p);
        for (std::size_t j=0;j<p.orders.size();++j) {
            const auto order=p.orders[j];
            const Complex phase=std::exp(iu*twoPi*(
                (Real(order.m)+p.bloch[0])*point.x/p.period.x+
                (Real(order.n)+p.bloch[1])*point.y/p.period.y));
            for (std::size_t c=0;c<3;++c) {
                result(i,c)+=phase*e(c*p.orders.size()+j,0);
                result(i,c+3)+=phase*h(c*p.orders.size()+j,0);
            }
        }
        for (std::size_t c=0;c<6;++c) requireFinite(result(i,c),"resonance field");
    }
    return result;
}

QnmNormalization ResonanceMode::normalization(int quadrature,
    std::optional<Real> derivativeStep,Real tolerance) const {
    if (quadrature<2 || quadrature>256 || !std::isfinite(tolerance) || tolerance<=0)
        throw std::invalid_argument("QNM quadrature/tolerance is invalid");
    if (multiplicity!=1) throw std::invalid_argument("QNM normalization requires an isolated simple pole");
    const auto& p=*mData->problem;
    if (p.bloch[0]!=Complex{} || p.bloch[1]!=Complex{})
        throw std::invalid_argument("QNM normalization at nonzero Bloch needs a reciprocal partner");
    const auto n=p.orders.size();
    std::map<std::pair<int,int>,std::size_t> lookup;
    for (std::size_t j=0;j<n;++j) lookup[{p.orders[j].m,p.orders[j].n}]=j;
    std::vector<std::size_t> opposite;
    for (auto order:p.orders) {
        const auto it=lookup.find({-order.m,-order.n});
        if (it==lookup.end()) throw std::invalid_argument("QNM requires inversion-symmetric Fourier orders");
        opposite.push_back(it->second);
    }
    const auto constitutive=[&](Complex k,std::size_t layer,bool electric) {
        const Matrix q=constitutiveBlock(p.layers[layer](k),electric);
        const Real reciprocityTolerance = Real{1e-9} * std::max(Real{1}, maxAbs(q));
        for (std::size_t i=0;i<3*n;++i) for (std::size_t j=0;j<3*n;++j)
            if (std::abs(q((i/n)*n+opposite[i%n],j)-q((j/n)*n+opposite[j%n],i))>
                reciprocityTolerance)
                throw std::invalid_argument("QNM requires reciprocal Li constitutive operators");
        return k*q;
    };
    std::vector<std::array<Matrix,2>> derivative(p.layers.size());
    Real error{};
    for (std::size_t layer=0;layer<p.layers.size();++layer)
        for (int kind=0;kind<2;++kind) {
            auto [value,estimate]=analyticDerivative([&](Complex k) {
                return constitutive(k,layer,kind==0);
            },k0,derivativeStep);
            derivative[layer][kind]=std::move(value);error=std::max(error,estimate);
        }
    const auto integrate=[&](int order) {
        const auto [nodes,weights]=gaussRule(order);
        Complex total{};
        for (std::size_t segment=0;segment<p.segments.size();++segment) {
            const auto [layer,height]=p.segments[segment];
            for (int j=0;j<order;++j) {
                const Real z=height*(nodes[j]+1)/2;
                const auto state=matrixExponential(iu*p.referenceK0*z*mData->operators[layer])*
                    mData->states[segment];
                const auto [e,h]=resonanceComponents(state,mData->tensors[layer],p);
                const Matrix de=derivative[layer][0]*e,dm=derivative[layer][1]*h;
                Complex value{};
                for (std::size_t c=0;c<3;++c) for (std::size_t a=0;a<n;++a) {
                    const auto reverse=c*n+opposite[a],index=c*n+a;
                    value+=e(reverse,0)*de(index,0)-h(reverse,0)*dm(index,0);
                }
                total+=weights[j]*height/2*value;
            }
        }
        return total;
    };
    const Complex volume=integrate(quadrature),coarse=integrate(std::max(2,quadrature/2));
    Complex tails{};
    for (int side=0;side<2;++side) {
        const auto& models=side==0?p.top:p.bottom;
        const Complex eps=models[0](k0),mu=models[1](k0);
        const auto [ext,estimate]=analyticDerivative([&](Complex k) {
            Matrix values(2,1);values(0,0)=k*models[0](k);values(1,0)=k*models[1](k);
            return values;
        },k0,derivativeStep);
        error=std::max(error,estimate);
        const Matrix& state=side==0?mData->states.front():mData->states.back();
        for (std::size_t j=0;j<n;++j) {
            const auto [x,y]=p.transverse[j];
            const auto q0=p.referenceQ[side][j];
            const Complex q=q0*std::sqrt((eps*mu*k0*k0-x*x-y*y)/(q0*q0));
            const auto j2=opposite[j];
            const Complex ez=(y*state(2*n+j,0)-x*state(3*n+j,0))/(k0*eps);
            const Complex hz=(x*state(n+j,0)-y*state(j,0))/(k0*mu);
            const auto [x2,y2]=p.transverse[j2];
            const Complex ez2=(y2*state(2*n+j2,0)-x2*state(3*n+j2,0))/(k0*eps);
            const Complex hz2=(x2*state(n+j2,0)-y2*state(j2,0))/(k0*mu);
            const Complex ee=state(j2,0)*state(j,0)+state(n+j2,0)*state(n+j,0)+ez2*ez;
            const Complex hh=state(2*n+j2,0)*state(2*n+j,0)+
                             state(3*n+j2,0)*state(3*n+j,0)+hz2*hz;
            tails+=iu/(Real{2}*q)*(ext(0,0)*ee-ext(1,0)*hh);
        }
    }
    const Real area=p.period.x*p.period.y;
    const Complex norm=area*(volume+tails);
    const Real scale=std::max(std::abs(volume)+std::abs(tails),std::numeric_limits<Real>::min());
    const Real quadratureError=std::abs(volume-coarse)/scale;
    if (quadratureError>tolerance)
        throw std::invalid_argument("QNM volume quadrature is not converged");
    requireFinite(norm,"QNM norm");
    if (std::abs(norm)<Real{1e-12}*area*scale)
        throw std::invalid_argument("QNM norm is singular or ill-conditioned");
    return {norm,area*volume,area*tails,error,quadratureError};
}
Matrix ResonanceMode::qnmFields(const std::vector<Vec3>& points) const {
    return (Complex{1}/std::sqrt(normalization().norm))*fields(points);
}

ModeSolution RcwaSolver::getLayerEigenmodes(std::size_t layer,Vec2 period,Complex bx,Complex by) const {
    return solveLayerEigenmodes(mState,layer,period,bx,by);
}
ModeSolution RcwaSolver::getBlochModes(Vec2 period,Complex bx,Complex by,int branch,bool fieldData,bool derivatives) const {
    return solveCellBlochModes(mState,period,bx,by,branch,fieldData,derivatives);
}

} // namespace rcwa
