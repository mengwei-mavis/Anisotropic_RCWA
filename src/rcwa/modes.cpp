#include "rcwa/modes.hpp"
#include "rcwa/solver.hpp"
#include "rcwa/fourier.hpp"
#include <set>
#include <algorithm>
#include <numeric>

namespace rcwa {
namespace {
PreparedStack prepare(const SolverState &s, Vec2 period, Complex bx, Complex by,
                      PeriodicTensorCache &cache) {
    const StackBuilder builder(s.harmonicCount, s.orderX, s.orderY, s.harmonicCountMode, s.truncation,
                               s.layers, period, s.computation, s.harmonicRanges);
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
            if (std::abs(z) > best) {
                best = std::abs(z);
                pivot = r;
            }
        }
        if (!(norm > 0) || !std::isfinite(norm))
            throw std::runtime_error("invalid Bloch mode normalization");
        const Complex scale = std::conj(out.tangentialModes(pivot, c)) / best / std::sqrt(norm);
        for (std::size_t r = 0; r < out.tangentialModes.rows(); ++r)
            out.tangentialModes(r, c) *= scale;
        if (!out.portModes.empty())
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
        out.fluxes[c] = Real{.5} * stateFluxZ(out.tangentialModes, c);
        if (complexBloch) {
            Complex flux{};
            for (std::size_t h = 0; h < n; ++h)
                flux += std::conj(out.tangentialModes(h, c)) * weightedHy(h, c) -
                        std::conj(out.tangentialModes(n + h, c)) * weightedHx(h, c);
            out.fluxes[c] = Real{.5} * flux.real();
        }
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
    if (layer >= state.layers.size())
        throw std::out_of_range("layer mode index out of range");
    if (std::holds_alternative<ConductorLayer>(state.layers[layer]))
        throw std::invalid_argument("use GetLayerModes for conductor waveguide eigenvalues; "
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
Matrix mappedMaxwellOperator(const TensorFourierMatrices &t, const Matrix &kx, const Matrix &ky) {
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
MappedStack::MappedStack(const std::vector<TensorFourierMatrices> &tensors,
                         const std::vector<HarmonicIndex> &orders, Vec2 period, Real wavelength,
                         std::array<Complex, 2> bloch, const CoordinateMaps &maps)
    : mWavelength(wavelength) {
    if (tensors.size() < 2)
        throw std::invalid_argument("two exterior media required");
    auto [kx, ky] = mappedWavevectors(orders, period, wavelength, bloch, maps);
    for (const auto &t : tensors)
        mModes.push_back(mappedModes(t, kx, ky));
    for (std::size_t j = 1; j < mModes.size(); ++j)
        mInterfaces.push_back(modalInterface(mModes[j - 1].vectors, mModes[j].vectors));
}
SMatrix MappedStack::scattering(const std::vector<Real> &heights) const {
    if (heights.size() + 2 != mModes.size())
        throw std::invalid_argument("thickness count differs from interior layer count");
    auto out = mInterfaces.front();
    for (std::size_t j = 0; j < heights.size(); ++j) {
        requireFinite(heights[j], "thickness");
        if (heights[j] < 0)
            throw std::invalid_argument("negative thickness");
        propagateMapped(out, mModes[j + 1].gamma, iu * twoPi / mWavelength * heights[j]);
        out = cascadeSelectedPorts(out, mInterfaces[j + 1]);
    }
    return out;
}

ModeSolution RcwaSolver::getLayerEigenmodes(std::size_t layer,Vec2 period,Complex bx,Complex by) const {
    return solveLayerEigenmodes(mState,layer,period,bx,by);
}
ModeSolution RcwaSolver::getBlochModes(Vec2 period,Complex bx,Complex by,int branch,bool fieldData,bool derivatives) const {
    return solveCellBlochModes(mState,period,bx,by,branch,fieldData,derivatives);
}

} // namespace rcwa
