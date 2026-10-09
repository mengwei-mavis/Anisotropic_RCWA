#include "rcwa/excitation.hpp"
#include "rcwa/solver.hpp"
#include <limits>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace rcwa {
PlaneWaveExcitation planeWavePolarization(Polarization polarization) {
    const auto amplitudes = polarizationAmplitudes(polarization);
    return {amplitudes.te, amplitudes.tm};
}

namespace {
Complex sinc(Complex x) { return std::abs(x) < 1e-6 ? Real{1} - x*x/Real{6} : std::sin(x)/x; }
void widths(Vec2 w) {
    if (!(w.x > 0) || !(w.y > 0) || !std::isfinite(w.x) || !std::isfinite(w.y)) {
        throw std::invalid_argument("source widths must be finite and positive");
    }
}
Complex envelope(SourceProfile profile, Vec2 width, Complex qx, Complex qy) {
    switch (profile) {
    case SourceProfile::Point: return 1;
    case SourceProfile::Gaussian: return std::exp(-(qx*qx*width.x*width.x + qy*qy*width.y*width.y)/Real{4});
    case SourceProfile::Rectangle: return sinc(qx*width.x/Real{2})*sinc(qy*width.y/Real{2});
    }
    throw std::invalid_argument("unknown source profile");
}
}

std::vector<IncidentWave> beamAngularSpectrum(const BeamExcitation& b, Real wavelength) {
    widths(b.widthsUm);
    if (b.profile == SourceProfile::Point || !(wavelength > 0) || !std::isfinite(wavelength) ||
        !(b.numericalAperture > 0) || !std::isfinite(b.numericalAperture) ||
        b.radialPoints < 1 || b.radialPoints > 512 || b.azimuthalPoints < 4 || b.azimuthalPoints > 4096) {
        throw std::invalid_argument("invalid beam profile, wavelength, numerical aperture or quadrature");
    }
    for (Real x : {b.centerUm.x,b.centerUm.y,b.centerUm.z,b.carrierNormalized.x,b.carrierNormalized.y}) {
        if (!std::isfinite(x)) { throw std::invalid_argument("beam coordinates and carrier must be finite"); }
    }
    if (!isFinite(b.ex) || !isFinite(b.ey)) { throw std::invalid_argument("beam amplitudes must be finite"); }
    const Real k0 = twoPi/wavelength;
    const Real area = b.profile == SourceProfile::Gaussian ? pi*b.widthsUm.x*b.widthsUm.y : b.widthsUm.x*b.widthsUm.y;
    std::vector<IncidentWave> result;
    result.reserve(static_cast<std::size_t>(b.radialPoints)*b.azimuthalPoints);
    // Gauss-Legendre in radius and periodic trapezoidal quadrature in azimuth.
    for (int j=0; j<b.radialPoints; ++j) {
        Real t = std::cos(pi*(j+0.75)/(b.radialPoints+0.5)), derivative{};
        for (int iteration=0; iteration<32; ++iteration) {
            Real p=1, previous=0;
            for (int n=1; n<=b.radialPoints; ++n) { const Real old=p; p=((2*n-1)*t*p-(n-1)*previous)/n; previous=old; }
            derivative=b.radialPoints*(t*p-previous)/(t*t-1);
            const Real step=p/derivative; t-=step;
            if (std::abs(step)<4e-15) { break; }
        }
        const Real r=b.numericalAperture*(1+t)/2;
        const Real weight=b.numericalAperture/((1-t*t)*derivative*derivative);
        for (int a=0; a<b.azimuthalPoints; ++a) {
            const Real phi=twoPi*(a+0.5)/b.azimuthalPoints;
            const Real kx=r*std::cos(phi), ky=r*std::sin(phi);
            const Real qx=k0*(kx-b.carrierNormalized.x), qy=k0*(ky-b.carrierNormalized.y);
            const Complex amplitude=area*envelope(b.profile,b.widthsUm,qx,qy)*
                std::exp(-iu*k0*(kx*b.centerUm.x+ky*b.centerUm.y))*
                (k0*k0*r*weight/(twoPi*b.azimuthalPoints));
            result.push_back({kx,ky,b.centerUm.z,b.ex*amplitude,b.ey*amplitude,b.fromBottom});
        }
    }
    return result;
}

Matrix sourceFieldJump(const CurrentSource& s, const PreparedStack& stack,
                      Real wavelength, const Material* defaultHost) {
    for (Real x : {s.positionUm.x,s.positionUm.y,s.positionUm.z}) {
        if (!std::isfinite(x)) { throw std::invalid_argument("source position must be finite"); }
    }
    for (const auto& v : {s.electric,s.magnetic}) {
        for (Complex x : v) { if (!isFinite(x)) { throw std::invalid_argument("source currents must be finite"); } }
    }
    if (s.profile != SourceProfile::Point) { widths(s.widthsUm); }
    Tensor3 eps,mu;
    if (s.electric[2] != Complex{} || s.magnetic[2] != Complex{}) {
        const Material* host=s.host ? &*s.host : defaultHost;
        if (!host) { throw std::invalid_argument("normal current at an interface or in a patterned layer requires an explicit source host material"); }
        std::tie(eps,mu)=host->tensors(wavelength);
        if (eps(2,2)==Complex{} || mu(2,2)==Complex{}) { throw std::invalid_argument("source host requires nonzero epsilon_zz and mu_zz"); }
    }
    const auto n=stack.basis.size();
    Matrix jump(4*n,1);
    const Real k0=twoPi/wavelength, area=stack.lattice.periodXUm*stack.lattice.periodYUm;
    for (std::size_t h=0; h<n; ++h) {
        const Complex kx=stack.Kx[h],ky=stack.Ky[h];
        const Complex amplitude=std::exp(-iu*k0*(kx*s.positionUm.x+ky*s.positionUm.y))/area*
            envelope(s.profile,s.widthsUm,k0*kx,k0*ky);
        const Complex jz=s.electric[2]/eps(2,2), mz=s.magnetic[2]/mu(2,2);
        jump(h,0)=amplitude*(kx*jz+mu(1,2)*mz-s.magnetic[1]);
        jump(n+h,0)=amplitude*(ky*jz-mu(0,2)*mz+s.magnetic[0]);
        jump(2*n+h,0)=amplitude*(kx*mz-eps(1,2)*jz+s.electric[1]);
        jump(3*n+h,0)=amplitude*(ky*mz+eps(0,2)*jz-s.electric[0]);
    }
    return jump;
}

std::vector<LayerSpec> splitLayersAtSources(const std::vector<LayerSpec>& layers,
                                         const std::vector<CurrentSource>& sources) {
    const auto thickness=finiteLayerThicknesses(layers);
    std::vector<LayerSpec> result;
    Real z=0;
    for (std::size_t i=0; i<layers.size(); ++i) {
        std::vector<Real> cuts{z,z+thickness[i]};
        for (const auto& source : sources) {
            const Real at=source.positionUm.z;
            if (at>z && at<z+thickness[i]) {
                if (std::holds_alternative<ConductorLayer>(layers[i])) {
                    throw std::invalid_argument("internal currents in ideal-conductor waveguides require an aperture Green function and are not supported");
                }
                cuts.push_back(at);
            }
        }
        std::sort(cuts.begin(),cuts.end());
        cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
        if (thickness[i]==0) { result.push_back(layers[i]); }
        for (std::size_t j=1; j<cuts.size(); ++j) { result.push_back(layerWithThickness(layers[i],cuts[j]-cuts[j-1])); }
        z+=thickness[i];
    }
    for (const auto& source : sources) {
        if (!std::isfinite(source.positionUm.z) || source.positionUm.z<0 || source.positionUm.z>z) {
            throw std::invalid_argument("source depth must lie in the finite stack or on its exterior interfaces; add a finite host layer for an exterior source");
        }
    }
    return result;
}

FeedbackResult solveSourceFeedback(const Matrix &response, const Matrix &susceptibility,
                                   const std::vector<Complex> &drive) {
    if (response.rows() != response.cols() || susceptibility.rows() != response.rows() ||
        susceptibility.cols() != response.cols() || drive.size() != response.rows()) {
        throw std::invalid_argument("feedback dimensions do not match");
    }
    if (drive.empty())
        throw std::invalid_argument("feedback must be nonempty");
    for (auto value : response.data())
        requireFinite(value, "response");
    for (auto value : susceptibility.data())
        requireFinite(value, "susceptibility");
    for (auto value : drive)
        requireFinite(value, "drive");
    const Matrix system = Matrix::identity(response.rows()) - susceptibility * response;
    const Matrix rhs(response.rows(), 1, drive);
    const Matrix solution = solveLinear(system, rhs);
    FeedbackResult result;
    result.amplitudes = solution.data();
    const Matrix field = response * solution;
    result.field = field.data();
    const Matrix residual = system * solution - rhs;
    Real normResidual = 0, normDrive = 0;
    for (std::size_t i = 0; i < drive.size(); ++i) {
        normResidual += std::norm(residual(i, 0));
        normDrive += std::norm(drive[i]);
        result.suppliedPower +=
            Real{-0.5} * std::real(std::conj(result.amplitudes[i]) * result.field[i]);
    }
    result.relativeResidual =
        std::sqrt(normResidual) / std::max(std::sqrt(normDrive), std::numeric_limits<Real>::min());
    result.condition = conditionNumber(system);
    return result;
}

Matrix
sourceResponseMatrix(const std::vector<CurrentSource> &sources, Real offset, int quadrature,
                     const std::function<Matrix(std::size_t, const std::vector<Vec3> &)> &evaluate) {
    requirePositive(offset, "plane offset");
    if (quadrature < 2 || sources.empty())
        throw std::invalid_argument("sources and quadrature >= 2 required");
    struct Receiver {
        std::size_t begin, count;
        std::vector<Real> weights;
        std::array<Complex, 6> current;
    };
    std::vector<Vec3> points;
    std::vector<Receiver> receivers;
    for (const auto &source : sources) {
        requireFinite(source.positionUm.x, "source x");
        requireFinite(source.positionUm.y, "source y");
        requireFinite(source.positionUm.z, "source z");
        Receiver r{points.size(), 0, {}, {}};
        for (int j = 0; j < 3; ++j) {
            r.current[j] = source.electric[j];
            r.current[j + 3] = source.magnetic[j];
        }
        for (auto v : r.current)
            requireFinite(v, "current");
        std::vector<Vec3> samples;
        if (source.profile == SourceProfile::Point) {
            samples.push_back(source.positionUm);
            r.weights = {1};
        } else {
            requirePositive(source.widthsUm.x, "source width x");
            requirePositive(source.widthsUm.y, "source width y");
            Matrix jacobi(quadrature, quadrature);
            for (int j = 1; j < quadrature; ++j) {
                const Real off = source.profile == SourceProfile::Gaussian
                                     ? std::sqrt(Real(j) / 2)
                                     : Real(j) / std::sqrt(Real(4) * j * j - 1);
                jacobi(j - 1, j) = jacobi(j, j - 1) = off;
            }
            const auto e = eig(jacobi);
            std::vector<Real> nodes(quadrature), w(quadrature);
            for (int j = 0; j < quadrature; ++j) {
                nodes[j] = e.values[j].real() *
                           (source.profile == SourceProfile::Rectangle ? Real{.5} : Real{1});
                w[j] = std::norm(e.vectors(0, j));
            }
            for (int y = 0; y < quadrature; ++y)
                for (int x = 0; x < quadrature; ++x) {
                    samples.push_back({source.positionUm.x + nodes[x] * source.widthsUm.x,
                                       source.positionUm.y + nodes[y] * source.widthsUm.y,
                                       source.positionUm.z});
                    r.weights.push_back(w[x] * w[y]);
                }
        }
        r.count = samples.size();
        for (auto p : samples) {
            p.z -= offset;
            points.push_back(p);
        }
        for (auto p : samples) {
            p.z += offset;
            points.push_back(p);
        }
        receivers.push_back(std::move(r));
    }
    Matrix out(sources.size(), sources.size());
    for (std::size_t column = 0; column < sources.size(); ++column) {
        auto field = evaluate(column, points);
        if (field.rows() != points.size() || field.cols() != 6)
            throw std::invalid_argument("source evaluator must return (points,6) fields");
        for (auto v : field.data())
            requireFinite(v, "source field");
        for (std::size_t row = 0; row < receivers.size(); ++row) {
            const auto &r = receivers[row];
            for (std::size_t p = 0; p < r.count; ++p)
                for (int c = 0; c < 6; ++c)
                    out(row, column) += Real{.5} * r.weights[p] *
                                        (field(r.begin + p, c) + field(r.begin + r.count + p, c)) *
                                        std::conj(r.current[c]);
        }
    }
    return out;
}

Matrix makeIncidentAmplitudes(std::size_t totalHarmonics,
                                int centerIdx,
                                Polarization pol) {
    Matrix inc(2 * totalHarmonics, 1);
    const std::size_t te0 = static_cast<std::size_t>(centerIdx);
    const std::size_t tm0 = totalHarmonics + static_cast<std::size_t>(centerIdx);
    const PolarizationAmplitudes amplitudes = polarizationAmplitudes(pol);
    inc(te0, 0) = amplitudes.te;
    inc(tm0, 0) = amplitudes.tm;
    return inc;
}

Matrix RcwaSolver::solveSourceResponse(const std::vector<CurrentSource>& sources,
    Real planeOffset, int quadrature, std::array<Complex, 2> bloch,
    std::array<int, 2> blochPoints, int workers) const {
    if (workers < 0) throw std::invalid_argument("workers must be nonnegative");
    FieldExcitation excitation;
    excitation.periodUm = mState.periodUm;
    excitation.sourceBlochReduced = bloch;
    excitation.sourceBlochPointsX = blochPoints[0];
    excitation.sourceBlochPointsY = blochPoints[1];
    return sourceResponseMatrix(sources, planeOffset, quadrature,
        [&](std::size_t index, const std::vector<Vec3>& points) {
            if (points.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw std::overflow_error("too many source response sample points");
            excitation.sources = {sources[index]};
            FieldPlaneRequest request;
            request.plane = FieldPlane::XZ;
            request.uPoints = 1;
            request.vPoints = static_cast<int>(points.size());
            request.samplePoints = points;
            request.workers = workers;
            request.components = {FieldComponent::Ex, FieldComponent::Ey, FieldComponent::Ez,
                                  FieldComponent::Hx, FieldComponent::Hy, FieldComponent::Hz};
            const auto field = solveExcitedFieldGrid(request, excitation);
            Matrix out(points.size(), 6);
            for (std::size_t p = 0; p < points.size(); ++p)
                for (std::size_t c = 0; c < 6; ++c)
                    out(p, c) = field.values[c * points.size() + p];
            return out;
        });
}

} // namespace rcwa
