#include "rcwa/conductor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

#include "rcwa/physics.hpp"

namespace rcwa {


namespace {

Complex sinc(Complex x) {
    if (std::abs(x) < 1e-4) {
        const Complex x2 = x * x;
        return Real{1} - x2 / Real{6} + x2 * x2 / Real{120};
    }
    return std::sin(x) / x;
}

// (exp(i*k0*g*z)-exp(i*k0*g*(d-z)))/g, including exact cutoff.
Complex phaseDifference(Complex g, Real k0, Real z, Complex d) {
    if (std::abs(g * k0 * d) < 1e-4) {
        const Complex u = g * k0 * (z - d / Real{2});
        const Complex u2 = u * u;
        return iu * k0 * (2 * z - d) * (Complex{1} - u2 / Real{6} + u2 * u2 / Real{120}) *
            std::exp(iu * g * k0 * d / Real{2});
    }
    return (std::exp(iu * g * k0 * z) - std::exp(iu * g * k0 * (d - z))) / g;
}

struct AxisTransform { Complex value, derivative; };

AxisTransform axisTransform(Real width, Real period, Real center, int index,
                            Complex k, Complex q, bool cosine) {
    if (width > period) {
        // Infinite direction uses a Bloch plane wave, with exact orthogonality.
        const Complex value = std::abs(k - q) < 1e-10 / period ? Complex{period} : Complex{};
        return {value, iu * k * value};
    }
    const Complex positive = std::exp(iu * (index * pi / Real{2})) * sinc((q - k) * width / Real{2});
    const Complex negative = std::conj(std::exp(iu * (index * pi / Real{2}))) * sinc((q + k) * width / Real{2});
    const Complex common = width / Real{2} * std::exp(-iu * q * center);
    const Complex c = common * (positive + negative);
    const Complex s = -iu * common * (positive - negative);
    return cosine ? AxisTransform{c, -k * s} : AxisTransform{s, k * c};
}

AxisTransform axisValue(Real width, Real period, Real coordinate, Real center,
                        int index, Complex k, bool cosine) {
    if (width > period) {
        const Complex value = std::exp(iu * k * coordinate);
        return {value, iu * k * value};
    }
    const Complex phase = k * (coordinate - center) + index * pi / 2;
    return cosine ? AxisTransform{std::cos(phase), -k * std::sin(phase)}
                  : AxisTransform{std::sin(phase), k * std::cos(phase)};
}

std::pair<Complex, Complex> scalarFill(const Material& material, Real wavelength) {
    const auto [eps, mu] = material.tensors(wavelength);
    Complex e{}, m{};
    if (!tensorIsScalar(eps, &e, Real{0}) || !tensorIsScalar(mu, &m, Real{0}) ||
        std::abs(e) == 0 || std::abs(m) == 0 || !isFinite(e) || !isFinite(m) ||
        e.imag() < 0 || m.imag() < 0) {
        throw std::invalid_argument("conductor apertures require passive finite nonzero isotropic epsilon and mu");
    }
    return {e, m};
}

std::vector<ConductorMode> apertureModes(const ConductorLayer& layer,
    const HarmonicBasis& basis, Real wavelength, Complex bx, Complex by) {
    std::vector<ConductorMode> modes;
    const Real k0 = twoPi / wavelength;
    const Real area = layer.periodXUm * layer.periodYUm;
    for (std::size_t hole = 0; hole < layer.apertures.size(); ++hole) {
        const auto& aperture = layer.apertures[hole];
        auto [epsilon, mu] = scalarFill(aperture.material, wavelength);
        if (layer.boundary == PerfectBoundary::PMC) { std::swap(epsilon, mu); }
        const bool infiniteX = aperture.widthsUm.x > layer.periodXUm;
        const bool infiniteY = aperture.widthsUm.y > layer.periodYUm;
        const int maxX = aperture.modeOrderX == 0 ? (2 * basis.orderX + 1) : aperture.modeOrderX;
        const int maxY = aperture.modeOrderY == 0 ? (2 * basis.orderY + 1) : aperture.modeOrderY;
        std::set<int> indicesX, indicesY;
        if (infiniteX) { for (const auto& h : basis.orders) { indicesX.insert(h.m); } }
        else { for (int m = 0; m <= maxX; ++m) { indicesX.insert(m); } }
        if (infiniteY) { for (const auto& h : basis.orders) { indicesY.insert(h.n); } }
        else { for (int n = 0; n <= maxY; ++n) { indicesY.insert(n); } }
        for (const bool te : {true, false}) {
            for (int mx : indicesX) {
                for (int my : indicesY) {
                    if (!te && ((!infiniteX && mx == 0) || (!infiniteY && my == 0))) { continue; }
                    if (te && !infiniteX && !infiniteY && mx == 0 && my == 0) { continue; }
                    const Complex kx = infiniteX ? bx + twoPi * mx / layer.periodXUm : mx * pi / aperture.widthsUm.x;
                    const Complex ky = infiniteY ? by + twoPi * my / layer.periodYUm : my * pi / aperture.widthsUm.y;
                    const Complex ktSquared = kx*kx + ky*ky;
                    const Real transverseScale = std::norm(kx) + std::norm(ky);
                    if (transverseScale > 0 && std::abs(ktSquared) <=
                        Real{64} * std::numeric_limits<Real>::epsilon() * transverseScale) {
                        throw std::domain_error("conductor TE/TM basis is singular at nonzero kx^2+ky^2=0");
                    }
                    const Complex kt = std::sqrt(ktSquared);
                    const bool tem = te && transverseScale == 0;
                    const Real nx = infiniteX ? layer.periodXUm : aperture.widthsUm.x * (mx == 0 ? 1 : 0.5);
                    const Real ny = infiniteY ? layer.periodYUm : aperture.widthsUm.y * (my == 0 ? 1 : 0.5);
                    Complex gamma = std::sqrt(epsilon * mu - (kt / k0) * (kt / k0));
                    if (gamma.imag() < 0) { gamma = -gamma; }
                    if (gamma.imag() == 0 && (gamma / mu).real() < 0) { gamma = -gamma; }
                    modes.push_back({hole, te, tem, mx, my, kx, ky,
                        std::sqrt(area / (nx * ny)) / (tem ? 1 : kt), epsilon, mu, gamma});
                }
            }
        }
    }
    return modes;
}

Matrix electricOverlap(const ConductorModalData& data, const HarmonicBasis& basis,
                        const DiagonalOperator& kx, const DiagonalOperator& ky) {
    const std::size_t n = basis.size();
    Matrix result(2 * n, data.modes.size());
    const Real area = data.layer.periodXUm * data.layer.periodYUm;
    const Real k0 = twoPi / data.wavelengthUm;
    for (std::size_t j = 0; j < data.modes.size(); ++j) {
        const auto& mode = data.modes[j];
        const auto& hole = data.layer.apertures[mode.aperture];
        const Complex normalization = mode.normalization / area;
        for (std::size_t h = 0; h < n; ++h) {
            const auto x = axisTransform(hole.widthsUm.x, data.layer.periodXUm, hole.center.x,
                mode.mx, mode.kx, kx[h] * k0, mode.te);
            const auto y = axisTransform(hole.widthsUm.y, data.layer.periodYUm, hole.center.y,
                mode.my, mode.ky, ky[h] * k0, mode.te);
            if (mode.tem) {
                result(hole.widthsUm.x > data.layer.periodXUm ? n + h : h, j) =
                    normalization * x.value * y.value;
            } else {
                result(h, j) = normalization *
                    (mode.te ? -x.value * y.derivative : x.derivative * y.value);
                result(n + h, j) = normalization *
                    (mode.te ? x.derivative * y.value : x.value * y.derivative);
            }
        }
    }
    return result;
}

Matrix adjoint(const Matrix& a) {
    Matrix result(a.cols(), a.rows());
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t j = 0; j < a.cols(); ++j) { result(j, i) = std::conj(a(i, j)); }
    }
    return result;
}

// Analytic test-space dual: C(conjugate(beta))^H, not C(beta)^H.
// For complex Bloch wavevectors these are different integrals (V10 calsc).
Matrix electricDual(const ConductorModalData& data, const Matrix& overlap) {
    bool real = true;
    for (std::size_t h=0; h<data.basis.size(); ++h) {
        real = real && data.kx[h].imag()==0 && data.ky[h].imag()==0;
    }
    if (real) { return adjoint(overlap); }
    ConductorModalData test;
    test.layer=data.layer; test.wavelengthUm=data.wavelengthUm;
    test.modes=data.modes;
    for (auto& mode : test.modes) {
        mode.kx=std::conj(mode.kx); mode.ky=std::conj(mode.ky);
        mode.normalization=std::conj(mode.normalization);
    }
    std::vector<Complex> kx(data.basis.size()), ky(data.basis.size());
    for (std::size_t h=0; h<data.basis.size(); ++h) {
        kx[h] = std::conj(data.kx[h]); ky[h] = std::conj(data.ky[h]);
    }
    return adjoint(electricOverlap(test,data.basis,DiagonalOperator(std::move(kx)),DiagonalOperator(std::move(ky))));
}

struct FaceFactors { std::vector<Complex> ep, em, gp, gm; };
FaceFactors faceFactors(const ConductorModalData& data) {
    FaceFactors f;
    const Real k0 = twoPi / data.wavelengthUm;
    for (const auto& m : data.modes) {
        const Complex sum = Complex{1} + std::exp(iu * m.gamma * k0 * data.propagationThicknessUm);
        const Complex delta = phaseDifference(m.gamma, k0, 0, data.propagationThicknessUm);
        requireFinite(sum, "conductor propagation sum");
        requireFinite(delta, "conductor propagation difference");
        f.ep.push_back(sum);
        f.em.push_back(m.te ? delta : m.gamma * m.gamma * delta);
        f.gp.push_back(m.te ? m.gamma * m.gamma * delta / m.mu : m.epsilon * delta);
        f.gm.push_back(m.te ? sum / m.mu : m.epsilon * sum);
    }
    return f;
}

// V10 retcouche/retc/retss: retain one common Fourier tangential field at
// each junction, and impose both layers' aperture constraints on that field.
// No new modes on the geometric aperture intersection are introduced.
struct TangentialMaps { Matrix e, g; };
TangentialMaps tangentialMaps(const Matrix& physical, PerfectBoundary boundary) {
    const auto p = physical.rows() / 2, n = p / 2;
    Matrix e = physical.block(boundary == PerfectBoundary::PEC ? 0 : p, 0, p, physical.cols());
    Matrix g(p, physical.cols());
    const auto h = boundary == PerfectBoundary::PEC ? p : 0;
    const Real sign = boundary == PerfectBoundary::PEC ? 1 : -1;
    g.setBlock(0, 0, sign * physical.block(h + n, 0, n, physical.cols()));
    g.setBlock(n, 0, -sign * physical.block(h, 0, n, physical.cols()));
    return {std::move(e), std::move(g)};
}

void connectRun(std::vector<LayerModes>& media, std::size_t start, std::size_t end) {
    const std::size_t layers = end - start, ports = layerStateSize(media[start]) / 2;
    std::vector<std::size_t> offsets(layers);
    std::vector<FaceFactors> factors;
    std::vector<const ConductorCoupling*> couplings;
    std::size_t size = 2 * ports;
    for (std::size_t i = 0; i < layers; ++i) {
        const auto& data = *media[start + i].conductor;
        offsets[i] = size;
        size += 2 * data.modes.size();
        factors.push_back(faceFactors(data));
        couplings.push_back(data.coupling.get());
    }
    const auto junctionStart = size;
    size += 2 * ports * (layers - 1);
    const Matrix w = materializeModeMatrix(media[start]);
    Matrix system(size, size), rhs(size, 2 * ports);
    std::size_t row = 0;
    const auto face = [&](std::size_t i, bool bottom, const TangentialMaps& maps,
                          std::size_t column, const TangentialMaps* incident) {
        const auto m = media[start + i].conductor->modes.size();
        const auto& f = factors[i];
        system.setBlock(row, column, maps.e);
        system.setBlock(row, offsets[i], -rightScaleColumns(couplings[i]->overlap, f.ep));
        system.setBlock(row, offsets[i] + m, (bottom ? Real{1} : Real{-1}) * rightScaleColumns(couplings[i]->overlap, f.em));
        if (incident) { rhs.setBlock(row, column, -incident->e); }
        row += ports;
        system.setBlock(row, column, couplings[i]->dual * maps.g);
        system.setBlock(row, offsets[i], (bottom ? Real{1} : Real{-1}) * Matrix::diagonal(f.gp));
        system.setBlock(row, offsets[i] + m, -Matrix::diagonal(f.gm));
        if (incident) { rhs.setBlock(row, column, -couplings[i]->dual * incident->g); }
        row += m;
    };
    for (const bool bottom : {false, true}) {
        const auto i = bottom ? layers - 1 : 0;
        const auto boundary = media[start + i].conductor->layer.boundary;
        const auto outgoing = tangentialMaps(w.block(0, bottom ? 0 : ports, 2 * ports, ports), boundary);
        const auto incoming = tangentialMaps(w.block(0, bottom ? ports : 0, 2 * ports, ports), boundary);
        face(i, bottom, outgoing, bottom ? ports : 0, &incoming);
    }
    const Matrix physical = Matrix::identity(2 * ports);
    for (std::size_t i = 0; i + 1 < layers; ++i) {
        const auto column = junctionStart + 2 * ports * i;
        face(i, true, tangentialMaps(physical, media[start + i].conductor->layer.boundary), column, nullptr);
        face(i + 1, false, tangentialMaps(physical, media[start + i + 1].conductor->layer.boundary), column, nullptr);
    }
    const Matrix solution = solveConsistentLinear(system, rhs);
    for (std::size_t i = 0; i < layers; ++i) {
        auto data = std::make_shared<ConductorModalData>(*media[start + i].conductor);
        const auto m = data->modes.size();
        data->plus = solution.block(offsets[i], 0, m, 2 * ports);
        data->minus = solution.block(offsets[i] + m, 0, m, 2 * ports);
        media[start + i].conductor = std::move(data);
        media[start + i].conductorGroupOffset = i;
        media[start + i].W = w;
        auto s = std::make_shared<SMatrix>();
        if (i == 0) {
            *s = {solution.block(0, 0, ports, ports), solution.block(0, ports, ports, ports),
                  solution.block(ports, 0, ports, ports), solution.block(ports, ports, ports, ports)};
        } else {
            *s = {Matrix(ports, ports), Matrix::identity(ports), Matrix::identity(ports), Matrix(ports, ports)};
        }
        media[start + i].scattering = std::move(s);
    }
}

} // namespace

void connectConductorLayers(std::vector<LayerModes>& media) {
    for (std::size_t start = 0; start < media.size();) {
        if (!media[start].conductor) { ++start; continue; }
        std::size_t end = start + 1;
        while (end < media.size() && media[end].conductor) { ++end; }
        if (end > start + 1) { connectRun(media, start, end); }
        start = end;
    }
}

std::pair<Matrix,Matrix> conductorFaceConstraints(const ConductorModalData& data, bool bottom) {
    const auto p = 2*data.basis.size(), m = data.modes.size();
    const auto maps = tangentialMaps(Matrix::identity(2*p), data.layer.boundary);
    const auto f = faceFactors(data);
    Matrix c(p+m,2*p), v(p+m,2*m);
    c.setBlock(0,0,maps.e);
    c.setBlock(p,0,data.coupling->dual*maps.g);
    v.setBlock(0,0,rightScaleColumns(data.coupling->overlap,f.ep));
    v.setBlock(0,m,(bottom ? Real{-1} : Real{1})*rightScaleColumns(data.coupling->overlap,f.em));
    v.setBlock(p,0,(bottom ? Real{1} : Real{-1})*Matrix::diagonal(f.gp));
    v.setBlock(p,m,Matrix::diagonal(f.gm));
    return {std::move(c),std::move(v)};
}

void validateConductorLayer(const ConductorLayer& layer) {
    requirePositive(layer.periodXUm, "conductor period_x");
    requirePositive(layer.periodYUm, "conductor period_y");
    if (!std::isfinite(layer.thicknessUm) || layer.thicknessUm < 0 ||
        (layer.boundary != PerfectBoundary::PEC && layer.boundary != PerfectBoundary::PMC)) {
        throw std::invalid_argument("invalid conductor thickness or boundary type");
    }
    for (std::size_t i = 0; i < layer.apertures.size(); ++i) {
        const auto& a = layer.apertures[i];
        if (!(a.widthsUm.x > 0) || !(a.widthsUm.y > 0) ||
            !std::isfinite(a.center.x) || !std::isfinite(a.center.y) ||
            a.modeOrderX < 0 || a.modeOrderY < 0 || a.modeOrderX > 4096 || a.modeOrderY > 4096) {
            throw std::invalid_argument("invalid conductor aperture dimensions, center, or mode orders");
        }
        for (std::size_t j = 0; j < i; ++j) {
            const auto& b = layer.apertures[j];
            const Real dx = std::abs(std::remainder(a.center.x - b.center.x, layer.periodXUm));
            const Real dy = std::abs(std::remainder(a.center.y - b.center.y, layer.periodYUm));
            const bool overlapX = a.widthsUm.x > layer.periodXUm || b.widthsUm.x > layer.periodXUm ||
                2 * dx < a.widthsUm.x + b.widthsUm.x;
            const bool overlapY = a.widthsUm.y > layer.periodYUm || b.widthsUm.y > layer.periodYUm ||
                2 * dy < a.widthsUm.y + b.widthsUm.y;
            if (overlapX && overlapY) {
                throw std::invalid_argument("conductor apertures must not overlap, including periodic images");
            }
        }
    }
}

LayerModes computeConductorModes(const ConductorLayer& layer, const HarmonicBasis& basis,
    const DiagonalOperator& kx, const DiagonalOperator& ky, Real wavelengthUm) {
    validateConductorLayer(layer);
    requirePositive(wavelengthUm, "conductor wavelength");
    if (kx.size() != basis.size() || ky.size() != basis.size() || basis.size() == 0) {
        throw std::invalid_argument("conductor wavevectors must match a nonempty harmonic basis");
    }
    for (std::size_t h = 0; h < basis.size(); ++h) {
        requireFinite(kx[h], "conductor kx");
        requireFinite(ky[h], "conductor ky");
    }
    // No conducting walls in either direction: exactly an ordinary film.
    if (layer.apertures.size() == 1 && layer.apertures[0].widthsUm.x > layer.periodXUm &&
        layer.apertures[0].widthsUm.y > layer.periodYUm) {
        scalarFill(layer.apertures[0].material, wavelengthUm);
        const auto [eps, mu] = layer.apertures[0].material.tensors(wavelengthUm);
        return computeUniformModes(eps, mu, kx, ky, layer.thicknessUm, wavelengthUm);
    }
    auto data = std::make_shared<ConductorModalData>();
    data->layer = layer;
    data->propagationThicknessUm = layer.thicknessUm;
    data->wavelengthUm = wavelengthUm;
    data->basis = basis;
    data->kx = kx;
    data->ky = ky;
    const Real k0 = twoPi / wavelengthUm;
    const auto center = static_cast<std::size_t>(basis.centerIndex());
    data->blochKx = kx[center] * k0;
    data->blochKy = ky[center] * k0;
    data->modes = apertureModes(layer, basis, wavelengthUm, data->blochKx, data->blochKy);
    const std::size_t n = basis.size(), ports = 2 * n, count = data->modes.size();
    // Complex reference tensors prevent artificial Rayleigh cutoffs in the
    // internal ports. They are eliminated algebraically, not physical films.
    const Tensor3 reference = Tensor3::diagonal({1, 1}, {1, 1}, {1, 1});
    LayerModes result = computeUniformModes(reference, reference, kx, ky, 0, wavelengthUm);
    const Matrix w = materializeModeMatrix(result);
    const Matrix ed = w.block(0, 0, ports, ports), eu = w.block(0, ports, ports, ports);
    Matrix gd(ports, ports), gu(ports, ports);
    gd.setBlock(0, 0, w.block(3 * n, 0, n, ports));
    gd.setBlock(n, 0, -w.block(2 * n, 0, n, ports));
    gu.setBlock(0, 0, w.block(3 * n, ports, n, ports));
    gu.setBlock(n, 0, -w.block(2 * n, ports, n, ports));
    auto coupling = std::make_shared<ConductorCoupling>();
    coupling->wallTop = -solveLinear(eu, ed);
    coupling->wallBottom = -solveLinear(ed, eu);
    coupling->overlap = electricOverlap(*data, basis, kx, ky);
    coupling->dual = electricDual(*data, coupling->overlap);
    if (count != 0) {
        coupling->upOverlap = solveLinear(eu, coupling->overlap);
        coupling->downOverlap = solveLinear(ed, coupling->overlap);
        coupling->admittance = coupling->dual * gd * coupling->downOverlap;
        coupling->plusRhs = Matrix(count, 2 * ports);
        coupling->minusRhs = Matrix(count, 2 * ports);
        const Matrix topDrive = coupling->dual * (gd + gu * coupling->wallTop) * Real{0.5};
        const Matrix bottomDrive = coupling->dual * (gu + gd * coupling->wallBottom) * Real{0.5};
        coupling->plusRhs.setBlock(0, 0, topDrive);
        coupling->plusRhs.setBlock(0, ports, -bottomDrive);
        coupling->minusRhs.setBlock(0, 0, topDrive);
        coupling->minusRhs.setBlock(0, ports, bottomDrive);
    }
    result.W = w;
    result.uniformBlocks.clear();
    if (layer.boundary == PerfectBoundary::PMC) {
        result.W.setBlock(0, 0, -w.block(2 * n, 0, ports, 2 * ports));
        result.W.setBlock(2 * n, 0, w.block(0, 0, ports, 2 * ports));
    }
    result.kind = LayerComputationKind::Conductor;
    coupling->portModes = result.W;
    data->coupling = std::move(coupling);
    result.conductor = std::move(data);
    updateConductorPropagation(result, layer.thicknessUm);
    return result;
}

void updateConductorPropagation(LayerModes& modes, Complex thicknessUm) {
    requireFinite(thicknessUm, "conductor thickness");
    if (!modes.conductor || !modes.conductor->coupling)
        throw std::invalid_argument("conductor propagation requires a prepared aperture basis");
    auto data = std::make_shared<ConductorModalData>(*modes.conductor);
    data->propagationThicknessUm = thicknessUm;
    // Field sampling is available only through real, nonnegative thickness APIs.
    data->layer.thicknessUm = thicknessUm.real();
    const auto& c = *data->coupling;
    const auto ports = c.wallTop.rows();
    auto scattering = std::make_shared<SMatrix>(SMatrix{
        c.wallTop, Matrix(ports,ports), Matrix(ports,ports), c.wallBottom});
    if (!data->modes.empty()) {
        // Pair the faces into even/odd systems, regularized at gamma=0.
        const auto f = faceFactors(*data);
        data->plus = solveConsistentLinear(
            rightScaleColumns(c.admittance,f.ep) + Matrix::diagonal(f.gp), c.plusRhs);
        data->minus = solveConsistentLinear(
            rightScaleColumns(c.admittance,f.em) + Matrix::diagonal(f.gm), c.minusRhs);
        const Matrix even = leftScaleRows(f.ep,data->plus);
        const Matrix odd = leftScaleRows(f.em,data->minus);
        const Matrix top = c.upOverlap * (even + odd);
        const Matrix bottom = c.downOverlap * (even - odd);
        scattering->S11 = scattering->S11 + top.block(0,0,ports,ports);
        scattering->S12 = top.block(0,ports,ports,ports);
        scattering->S21 = bottom.block(0,0,ports,ports);
        scattering->S22 = scattering->S22 + bottom.block(0,ports,ports,ports);
    }
    // A texture taken from a touching run must regain its own reference basis.
    // connectConductorLayers rebuilds the new run after all heights are updated.
    modes.W = c.portModes;
    modes.conductorGroupOffset = 0;
    modes.scattering = std::move(scattering);
    modes.conductor = std::move(data);
}

Matrix conductorAmplitudes(const ConductorModalData& data,
    const Matrix& topIncident, const Matrix& bottomIncident) {
    const std::size_t count = data.modes.size();
    if (count == 0) { return {}; }
    Matrix ports(topIncident.rows() + bottomIncident.rows(), 1);
    ports.setBlock(0, 0, topIncident);
    ports.setBlock(topIncident.rows(), 0, bottomIncident);
    Matrix result(2 * count, 1);
    result.setBlock(0, 0, data.plus * ports);
    result.setBlock(count, 0, data.minus * ports);
    return result;
}

std::array<Complex, 6> conductorFieldAt(const ConductorModalData& data,
    const Matrix& amplitudes, Real xUm, Real yUm, Real z) {
    if (data.propagationThicknessUm.imag() != 0)
        throw std::invalid_argument("physical aperture fields require real thickness");
    std::array<Complex, 6> field{};
    const auto& layer = data.layer;
    const Real k0 = twoPi / data.wavelengthUm;
    const std::size_t count = data.modes.size();
    for (std::size_t j = 0; j < count; ++j) {
        const auto& m = data.modes[j];
        const auto& a = layer.apertures[m.aperture];
        const bool infiniteX = a.widthsUm.x > layer.periodXUm;
        const bool infiniteY = a.widthsUm.y > layer.periodYUm;
        const Real shiftX = infiniteX ? 0 : std::round((xUm - a.center.x) / layer.periodXUm) * layer.periodXUm;
        const Real shiftY = infiniteY ? 0 : std::round((yUm - a.center.y) / layer.periodYUm) * layer.periodYUm;
        const Real x = xUm - shiftX, y = yUm - shiftY;
        if ((!infiniteX && std::abs(x - a.center.x) > a.widthsUm.x / 2) ||
            (!infiniteY && std::abs(y - a.center.y) > a.widthsUm.y / 2)) { continue; }
        const auto ax = axisValue(a.widthsUm.x, layer.periodXUm, x, a.center.x, m.mx, m.kx, m.te);
        const auto ay = axisValue(a.widthsUm.y, layer.periodYUm, y, a.center.y, m.my, m.ky, m.te);
        const Complex phase = std::exp(iu * (data.blochKx * shiftX + data.blochKy * shiftY));
        Complex fx{}, fy{};
        if (m.tem) { (infiniteX ? fy : fx) = ax.value * ay.value; }
        else {
            fx = m.te ? -ax.value * ay.derivative : ax.derivative * ay.value;
            fy = m.te ? ax.derivative * ay.value : ax.value * ay.derivative;
        }
        fx *= phase * m.normalization;
        fy *= phase * m.normalization;
        const Complex sum = std::exp(iu * m.gamma * k0 * z) +
                            std::exp(iu * m.gamma * k0 * (layer.thicknessUm - z));
        const Complex delta = phaseDifference(m.gamma, k0, z, layer.thicknessUm);
        const Complex plus = amplitudes(j, 0), minus = amplitudes(count + j, 0);
        const Complex e = sum * plus + (m.te ? delta : m.gamma * m.gamma * delta) * minus;
        const Complex h = m.te ? (m.gamma * m.gamma * delta * plus + sum * minus) / m.mu
                               : m.epsilon * (delta * plus + sum * minus);
        field[0] += fx * e; field[1] += fy * e;
        field[3] -= fy * h; field[4] += fx * h;
        if (!m.tem) {
            const Complex longitudinal = -iu * (m.kx * m.kx + m.ky * m.ky) / k0 *
                phase * m.normalization * ax.value * ay.value;
            if (m.te) { field[5] -= longitudinal * e / m.mu; }
            else { field[2] += longitudinal * (delta * plus + sum * minus); }
        }
    }
    if (layer.boundary == PerfectBoundary::PMC) {
        return {-field[3], -field[4], -field[5], field[0], field[1], field[2]};
    }
    return field;
}

std::array<Real, 3> conductorPowerFlux(const ConductorModalData& data,
    const Matrix& amplitudes, Real z) {
    if (data.propagationThicknessUm.imag() != 0)
        throw std::invalid_argument("physical aperture flux requires real thickness");
    if (data.blochKx.imag()!=0 || data.blochKy.imag()!=0) {
        throw std::invalid_argument("orthogonal aperture power integration requires real transverse Bloch wavevectors");
    }
    requireFinite(z,"zOffset");
    if(z<0 || z>data.layer.thicknessUm) throw std::out_of_range("zOffset must lie inside conductor layer");
    std::array<Real,3> flux{};
    const Real k0=twoPi/data.wavelengthUm;
    const auto count=data.modes.size();
    for(std::size_t j=0;j<count;++j) {
        const auto& m=data.modes[j];
        const Complex sum=std::exp(iu*m.gamma*k0*z)+std::exp(iu*m.gamma*k0*(data.layer.thicknessUm-z));
        const Complex delta=phaseDifference(m.gamma,k0,z,data.layer.thicknessUm);
        const Complex plus=amplitudes(j,0),minus=amplitudes(count+j,0);
        const Complex e=sum*plus+(m.te?delta:m.gamma*m.gamma*delta)*minus;
        const Complex h=m.te?(m.gamma*m.gamma*delta*plus+sum*minus)/m.mu:
                             m.epsilon*(delta*plus+sum*minus);
        flux[2]+=Real{.5}*std::real(e*std::conj(h));
        if(std::abs(m.gamma)<1e-12) {
            flux[0]=flux[1]=std::numeric_limits<Real>::quiet_NaN();continue;
        }
        // E_t=f*(e+ + e-), (Hy,-Hx)=f*Y*(e+ - e-).
        // Allocate the interference symmetrically, as for dielectric modes.
        const Complex admittance=m.te?m.gamma/m.mu:m.epsilon/m.gamma;
        const Complex down=(e+h/admittance)/Real{2},up=(e-h/admittance)/Real{2};
        flux[0]+=Real{.25}*std::real(down*std::conj(h)+e*std::conj(admittance*down));
        flux[1]+=Real{.25}*std::real(up*std::conj(h)-e*std::conj(admittance*up));
    }
    return flux;
}

} // namespace rcwa
