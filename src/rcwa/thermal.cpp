#include "rcwa/thermal.hpp"
#include "rcwa/engine.hpp"
#include "rcwa/physics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace rcwa {
namespace {

constexpr Real lightSpeed = 299792458.0;
constexpr Real hbar = 1.054571817e-34;
constexpr Real boltzmann = 1.380649e-23;
constexpr Real vacuumImpedance = 376.730313668;

void nonnegative(Real value, const char* name) {
    requireFinite(value, name);
    if (value < 0) throw std::invalid_argument(std::string(name) + " must be nonnegative");
}

Matrix hermitian(Matrix a) {
    detail::enforceHermitian(a);
    return a;
}

Real traceProduct(const Matrix& a, const Matrix& b) {
    Complex value{};
    for (std::size_t i=0;i<a.rows();++i)
        for (std::size_t j=0;j<a.cols();++j) value += a(i,j)*b(j,i);
    if (!isFinite(value)) throw std::runtime_error("nonfinite thermal trace");
    return value.real();
}

Matrix covariance(const Matrix& propagation, const Matrix& source) {
    return hermitian(propagation * source * adjoint(propagation));
}

bool vacuum(const Material& material, Real wavelength) {
    const auto [eps, mu] = material.tensors(wavelength);
    return tensorIsScalar(eps) && tensorIsScalar(mu) &&
           std::abs(eps(0,0)-Complex{1})<1e-13 && std::abs(mu(0,0)-Complex{1})<1e-13;
}

// Canonical u=E_s,p*sqrt(|kz/k0|). Re(u^H F u) is twice the
// impedance-normalized flux. This basis is regular away from Rayleigh cutoffs.
SMatrix vacuumScattering(const PreparedStack& stack, SMatrix raw,
                         bool topVacuum, bool bottomVacuum, std::vector<Complex>* input = nullptr) {
    const std::size_t n=stack.basis.size(), channels=2*n;
    std::vector<Complex> ti(channels,1),to(channels,1),bi(channels,1),bo(channels,1);
    for (std::size_t h=0;h<n;++h) {
        const Complex q=outgoingSqrt(Complex{1}-stack.Kx[h]*stack.Kx[h]-stack.Ky[h]*stack.Ky[h]);
        if (std::abs(q)<1e-10) throw std::invalid_argument("thermal sample at a vacuum Rayleigh cutoff; split the integration interval");
        const Real norm = std::sqrt(std::abs(q));
        for (std::size_t pol=0; pol<2; ++pol) {
            const std::size_t c=pol*n+h;
            const auto down=physicalPlaneWaveTangentialState(stack.Kx[h],stack.Ky[h],q,1,1,pol==0);
            const auto up=physicalPlaneWaveTangentialState(stack.Kx[h],stack.Ky[h],-q,1,1,pol==0);
            if (topVacuum) {
                ti[c]=physicalChannelScale(stack.media.front(),n,h,c,down)/norm;
                to[c]=physicalChannelScale(stack.media.front(),n,h,channels+c,up)/norm;
            }
            if (bottomVacuum) {
                bi[c]=physicalChannelScale(stack.media.back(),n,h,channels+c,up)/norm;
                bo[c]=physicalChannelScale(stack.media.back(),n,h,c,down)/norm;
            }
        }
    }
    const auto convert=[channels](Matrix& a, const auto& in, const auto& out) {
        if (a.rows()!=channels || a.cols()!=channels)
            throw std::invalid_argument("thermal scattering dimensions must match vacuum channels");
        for (std::size_t i=0; i<channels; ++i) {
            const Complex inverse=Complex{1}/out[i];
            auto* row=a.data().data()+i*channels;
            for (std::size_t j=0; j<channels; ++j) row[j]=inverse*(row[j]*in[j]);
        }
    };
    if (input) {
        if (topVacuum) input->insert(input->end(),ti.begin(),ti.end());
        if (bottomVacuum) input->insert(input->end(),bi.begin(),bi.end());
    }
    // Only blocks connecting two vacuum ports enter the body operator.
    if (topVacuum) convert(raw.S11,ti,to);
    if (bottomVacuum) convert(raw.S22,bi,bo);
    if (topVacuum && bottomVacuum) {
        convert(raw.S12,bi,to);
        convert(raw.S21,ti,bo);
    }
    return raw;
}

struct BodyPoint {
    Matrix scattering, emission, absorption;
    std::size_t offset{};
    bool top{},bottom{};
    struct Fields {
        SolverState state;
        PreparedStack stack;
        PeriodicTensorCache cache;
        Vec2 shift;
        std::vector<Complex> input;
    };
    std::shared_ptr<const Fields> fields;
};

struct Network {
    Matrix scattering, connection, outgoing, incoming;
};

void validateGaps(const std::vector<Real>& gaps, std::size_t count) {
    if(gaps.size()!=count) throw std::invalid_argument("one gap is required between adjacent thermal bodies");
    for(auto gap:gaps) nonnegative(gap,"gap_um");
}


struct StepFailure : std::runtime_error { using std::runtime_error::runtime_error; };

std::vector<std::size_t> freeTemperatures(const std::vector<Real>& temperatures,
                                        const std::vector<std::size_t>& fixed) {
    if (temperatures.empty()) throw std::invalid_argument("temperatures must not be empty");
    for (auto value : temperatures) {
        requireFinite(value, "temperature");
        if (value < 0) throw std::invalid_argument("temperatures must be nonnegative");
    }
    std::vector<bool> locked(temperatures.size());
    for (auto i : fixed) {
        if (i >= temperatures.size() || locked[i])
            throw std::invalid_argument("fixed indices must be unique and within the reservoir count");
        locked[i] = true;
    }
    std::vector<std::size_t> free;
    for (std::size_t i = 0; i < temperatures.size(); ++i)
        if (!locked[i]) free.push_back(i);
    return free;
}

struct Evaluation {
    const ThermalFunction& function;
    std::size_t size, calls{};

    std::vector<Real> operator()(Real time, const std::vector<Real>& temperatures) {
        auto values = function(time, temperatures);
        ++calls;
        if (values.size() != size) throw std::invalid_argument("thermal callback changed its output size");
        for (auto value : values) requireFinite(value, "thermal callback output");
        return values;
    }
};

Real norm(const std::vector<Real>& values, const std::vector<std::size_t>& free) {
    Real result = 0;
    for (auto i : free) result = std::max(result, std::abs(values[i]));
    return result;
}

Matrix derivative(Evaluation& evaluate, Real time, const std::vector<Real>& temperatures) {
    const auto size = temperatures.size();
    Matrix result(size, size);
    const Real step = std::cbrt(std::numeric_limits<Real>::epsilon());
    for (std::size_t col = 0; col < size; ++col) {
        auto lower = temperatures, upper = temperatures;
        const Real delta = step * std::max(Real{1}, temperatures[col]);
        lower[col] = std::max(Real{0}, temperatures[col] - delta);
        upper[col] += delta;
        const auto left = evaluate(time, lower), right = evaluate(time, upper);
        for (std::size_t row = 0; row < size; ++row)
            result(row,col) = (right[row] - left[row]) / (upper[col] - lower[col]);
    }
    return result;
}

ThermalBalance newton(Evaluation& evaluate, std::vector<Real> temperatures,
    const std::vector<std::size_t>& free, Real time, Real tolerance, int limit) {
    auto residual = evaluate(time, temperatures);
    for (int iteration = 0; iteration <= limit; ++iteration) {
        const auto error = norm(residual, free);
        if (error <= tolerance)
            return {std::move(temperatures), std::move(residual), {}, std::size_t(iteration), 0};
        if (iteration == limit) break;
        const auto full = derivative(evaluate, time, temperatures);
        Matrix jacobian(free.size(),free.size()), rhs(free.size(),1);
        for (std::size_t row = 0; row < free.size(); ++row) {
            rhs(row,0) = -residual[free[row]];
            for (std::size_t col = 0; col < free.size(); ++col)
                jacobian(row,col) = full(free[row],free[col]);
        }
        Matrix step;
        try { step = solveLinear(jacobian,rhs); }
        catch (const std::runtime_error&) { throw StepFailure("thermal Jacobian is singular"); }
        bool accepted = false;
        Real fraction = 1;
        for (int backtrack = 0; backtrack < 24; ++backtrack, fraction *= Real{.5}) {
            auto trial = temperatures;
            for (std::size_t i = 0; i < free.size(); ++i)
                trial[free[i]] += fraction * step(i,0).real();
            if (std::any_of(trial.begin(),trial.end(),[](Real value) { return !std::isfinite(value) || value < 0; }))
                continue;
            auto next = evaluate(time,trial);
            if (norm(next,free) < error) {
                temperatures = std::move(trial);
                residual = std::move(next);
                accepted = true;
                break;
            }
        }
        if (!accepted) throw StepFailure("thermal Newton step failed to reduce the residual");
    }
    throw StepFailure("thermal Newton iteration did not converge");
}

struct Interval {
    Real left, right;
    std::vector<Real> value, error;
};

}

struct ThermalPoint::Data {
    ComputationOptions computation;
    Real wavelength{};
    Vec2 wavevector;
    std::size_t channels{},dimension{};
    std::vector<Complex> q,kx,ky;
    std::vector<Real> propagating;
    std::vector<BodyPoint> bodies;
    std::vector<std::string> reservoirs;
    std::vector<std::size_t> environmentPorts;

    Network network(const std::vector<Real>& gaps) const {
        validateGaps(gaps,bodies.size()-1);
        Network net;
        net.scattering=Matrix(dimension,dimension);
        net.connection=Matrix(dimension,dimension);
        for(const auto& body:bodies) net.scattering.setBlock(body.offset,body.offset,body.scattering);
        for(std::size_t j=0;j<gaps.size();++j) {
            const auto upper=bodies[j].offset+(bodies[j].top?channels:0);
            const auto lower=bodies[j+1].offset;
            for(std::size_t c=0;c<channels;++c) {
                const auto phase=boundedExp(iu*twoPi/wavelength*q[c%q.size()]*gaps[j]);
                net.connection(upper+c,lower+c)=phase;
                net.connection(lower+c,upper+c)=phase;
            }
        }
        net.outgoing=solveLinear(Matrix::identity(dimension)-net.scattering*net.connection,
                                Matrix::identity(dimension));
        net.incoming=net.connection*net.outgoing;
        return net;
    }

    std::pair<Matrix,Matrix> sourceFields(const Network& net,std::size_t source) const {
        if(source<bodies.size()) {
            const auto& b=bodies[source];
            return {net.incoming.block(0,b.offset,dimension,b.scattering.rows()),
                    net.outgoing.block(0,b.offset,dimension,b.scattering.rows())};
        }
        const auto port=environmentPorts[source-bodies.size()];
        const auto output=net.outgoing*net.scattering.block(0,port,dimension,channels);
        auto input=net.connection*output;
        for(std::size_t c=0;c<channels;++c) input(port+c,c)+=1;
        return {std::move(input),output};
    }

    Matrix sourceCovariance(std::size_t source) const {
        if(source<bodies.size()) return bodies[source].emission;
        std::vector<Complex> diagonal(propagating.begin(),propagating.end());
        return Matrix::diagonal(diagonal);
    }

    Matrix fieldMap(const std::vector<Real>& gaps, std::size_t gap, Vec3 point) const {
        requireFinite(point.x,"point_x"); requireFinite(point.y,"point_y"); requireFinite(point.z,"point_z");
        if (gap >= gaps.size() || point.z < 0 || point.z > gaps[gap])
            throw std::invalid_argument("field point must lie within the selected vacuum gap");
        const auto n = channels/2;
        const auto upper = bodies[gap].offset+(bodies[gap].top ? channels : 0);
        const auto lower = bodies[gap+1].offset;
        Matrix field(6,dimension);
        for (std::size_t h=0; h<n; ++h) for (std::size_t pol=0; pol<2; ++pol) for (std::size_t dir=0; dir<2; ++dir) {
            const Complex kz = dir == 0 ? q[h] : -q[h];
            const auto tangent = physicalPlaneWaveTangentialState(kx[h],ky[h],kz,1,1,pol==0);
            const auto z = dir == 0 ? point.z : point.z-gaps[gap];
            const auto phase = boundedExp(iu*twoPi/wavelength*(kx[h]*point.x+ky[h]*point.y+kz*z));
            const auto amplitude = std::sqrt(2*vacuumImpedance/std::abs(q[h]))*phase;
            const auto col = (dir == 0 ? upper : lower)+pol*n+h;
            field(0,col)=amplitude*tangent[0]; field(1,col)=amplitude*tangent[1];
            field(2,col)=-amplitude*(kx[h]*tangent[0]+ky[h]*tangent[1])/kz;
            field(3,col)=amplitude*tangent[2]/vacuumImpedance;
            field(4,col)=amplitude*tangent[3]/vacuumImpedance;
            field(5,col)=amplitude*(kx[h]*tangent[1]-ky[h]*tangent[0])/vacuumImpedance;
        }
        return field;
    }
};

struct ThermalSystem::Data {
    std::vector<ThermalBody> bodies;
    std::vector<Real> gaps;

    std::shared_ptr<ThermalPoint::Data> prepare(Real wavelength,Vec2 k,
        const std::vector<StackEngine>& engines,const std::vector<PeriodicTensorCache>& caches,
        bool keepFields = true) const {
        auto point=std::make_shared<ThermalPoint::Data>();
        point->computation=bodies.front().state.computation;
        point->wavelength=wavelength; point->wavevector=k;
        for(std::size_t i=0;i<bodies.size();++i) {
            const auto& body=bodies[i];
            const ComputationScope scope(body.state.computation);
            const auto& engine=engines[i];
            const auto& lattice=engine.builder().geometry().lattice;
            const bool top=vacuum(body.state.superstrate,wavelength),bottom=vacuum(body.state.substrate,wavelength);
            if((i>0&&!top)||(i+1<bodies.size()&&!bottom))
                throw std::invalid_argument("all interior thermal ports must be vacuum; orient bodies in global +z");
            if(!top&&!bottom) throw std::invalid_argument("thermal body must expose at least one vacuum port");
            engine.builder().validateThermalPassivity(wavelength,body.state.superstrate,body.state.substrate);
            auto stack=engine.prepare(wavelength,0,0,&caches[i],true,
                k.x*lattice.periodXUm/twoPi,k.y*lattice.periodYUm/twoPi);
            const std::size_t n=stack.basis.size(),nc=2*n;
            if(i==0) {
                point->channels=nc;
                point->kx=stack.Kx.values(); point->ky=stack.Ky.values();
                point->propagating.resize(nc);
                for(std::size_t h=0;h<n;++h) {
                    auto q=outgoingSqrt(Complex{1}-stack.Kx[h]*stack.Kx[h]-stack.Ky[h]*stack.Ky[h]);
                    point->q.push_back(q);
                    point->propagating[h]=point->propagating[n+h]=q.imag()==0?1:0;
                }
            } else {
                if(nc!=point->channels) throw std::invalid_argument("thermal bodies require the same ordered harmonic basis");
                for(std::size_t h=0;h<n;++h)
                    if(std::abs(stack.Kx[h]-point->kx[h])+std::abs(stack.Ky[h]-point->ky[h])>1e-10)
                        throw std::invalid_argument("thermal bodies require a common lattice and ordered physical wavevectors");
            }
            auto raw=engine.scattering(stack);
            raw=translateSMatrix(std::move(raw),stack.basis.orders,body.shiftUm,
                                 {lattice.periodXUm,lattice.periodYUm});
            std::vector<Complex> input;
            const auto s=vacuumScattering(stack,std::move(raw),top,bottom,keepFields ? &input : nullptr);
            const std::size_t size=nc*(std::size_t(top)+std::size_t(bottom));
            BodyPoint b; b.top=top; b.bottom=bottom; b.offset=point->dimension;
            b.scattering=Matrix(size,size);
            if(top) b.scattering.setBlock(0,0,s.S11);
            if(bottom) b.scattering.setBlock(top?nc:0,top?nc:0,s.S22);
            if(top&&bottom) {b.scattering.setBlock(0,nc,s.S12);b.scattering.setBlock(nc,0,s.S21);}
            std::vector<Complex> pw(size),ew(size);
            for(std::size_t c=0;c<size;++c) {pw[c]=point->propagating[c%nc];ew[c]=Real{1}-pw[c];}
            const auto p=Matrix::diagonal(pw),e=Matrix::diagonal(ew),sh=adjoint(b.scattering);
            b.emission=hermitian(p-b.scattering*p*sh-iu*(b.scattering*e-e*sh));
            b.absorption=hermitian(p-sh*p*b.scattering+iu*(sh*e-e*b.scattering));
            if (keepFields) {
                auto fields = std::make_shared<BodyPoint::Fields>();
                fields->state = body.state; fields->state.wavelengthUm = wavelength;
                fields->stack = std::move(stack); fields->cache = caches[i]; fields->shift = body.shiftUm;
                fields->input = std::move(input);
                b.fields = std::move(fields);
            }
            point->dimension+=size;
            point->bodies.push_back(std::move(b));
            point->reservoirs.push_back("body_"+std::to_string(i));
        }
        if(point->bodies.front().top) {
            point->reservoirs.push_back("environment_top");point->environmentPorts.push_back(0);
        }
        if(point->bodies.back().bottom) {
            const auto& b=point->bodies.back();
            point->reservoirs.push_back("environment_bottom");
            point->environmentPorts.push_back(b.offset+(b.top?point->channels:0));
        }
        return point;
    }
};

ThermalSystem::ThermalSystem(std::vector<ThermalBody> bodies,std::vector<Real> gaps) {
    if(bodies.empty()) throw std::invalid_argument("thermal system requires at least one body");
    validateGaps(gaps,bodies.size()-1);
    for(const auto& b:bodies) {requireFinite(b.shiftUm.x,"shift_x");requireFinite(b.shiftUm.y,"shift_y");}
    auto data=std::make_shared<Data>();data->bodies=std::move(bodies);data->gaps=std::move(gaps);mData=std::move(data);
}

const std::vector<Real>& ThermalSystem::gaps() const noexcept { return mData->gaps; }

bool ThermalSystem::planar() const {
    for (const auto& body : mData->bodies) {
        const auto builder = makeStackBuilder(body.state);
        const auto& basis = builder.geometry().basis;
        if (basis.size() != 1 || basis.orders[0].m != 0 || basis.orders[0].n != 0) return false;
        for (const auto& layer : body.state.layers)
            if (!std::holds_alternative<UniformLayer>(layer)) return false;
    }
    return true;
}

ThermalPoint ThermalSystem::prepare(Real wavelength,Vec2 k) const {
    requirePositive(wavelength,"wavelength_um");requireFinite(k.x,"kx_um_inv");requireFinite(k.y,"ky_um_inv");
    std::vector<StackEngine> engines;
    std::vector<PeriodicTensorCache> caches;
    for(const auto& b:mData->bodies) {
        const ComputationScope scope(b.state.computation);
        engines.emplace_back(b.state);
        caches.push_back(engines.back().builder().makePeriodicTensorCache(wavelength));
    }
    return ThermalPoint(mData->prepare(wavelength,k,engines,caches));
}

ThermalTransmission ThermalPoint::transmission(const std::vector<std::vector<Real>>& profiles) const {
    if(profiles.empty()) throw std::invalid_argument("gap profiles must not be empty");
    const auto& d=*mData;
    const ComputationScope scope(d.computation);
    const auto nr=d.reservoirs.size(),nc=d.channels;
    ThermalTransmission result;
    result.wavelengthsUm={d.wavelength};result.wavevectorsUmInv={d.wavevector};
    result.gapsUm=profiles;result.reservoirs=d.reservoirs;
    result.total.resize(profiles.size()*nr*nr);result.te.resize(result.total.size());result.tm.resize(result.total.size());
    result.balanceResidual.resize(profiles.size());
    for(std::size_t g=0;g<profiles.size();++g) {
        const auto net=d.network(profiles[g]);
        for(std::size_t source=0;source<nr;++source) {
            const auto [input,output]=d.sourceFields(net,source);
            const auto c=d.sourceCovariance(source);
            for(std::size_t receiver=0;receiver<nr;++receiver) {
                if(receiver==source) continue;
                Matrix state,weight;
                if(receiver<d.bodies.size()) {
                    const auto& b=d.bodies[receiver];
                    state=covariance(input.block(b.offset,0,b.scattering.rows(),input.cols()),c);
                    weight=b.absorption;
                } else {
                    const auto offset=d.environmentPorts[receiver-d.bodies.size()];
                    state=covariance(output.block(offset,0,nc,output.cols()),c);
                    weight=d.sourceCovariance(receiver);
                }
                const auto index=(g*nr+source)*nr+receiver;
                const auto value=traceProduct(weight,state);
                if(value < -1e-7*std::max(Real{1},maxAbs(weight)*maxAbs(state)))
                    throw std::runtime_error("negative thermal exchange; check passivity and channel convergence");
                result.total[index]=value;
                // Receiver-side TE/TM projections. With mixing these include
                // coherences, are basis dependent and need not be nonnegative.
                for(std::size_t r=0;r<weight.rows();++r) {
                    Real part=0;
                    for(std::size_t col=0;col<weight.cols();++col) part+=(weight(r,col)*state(col,r)).real();
                    ((r%nc)<nc/2?result.te:result.tm)[index]+=part;
                }
            }
        }
        for(std::size_t i=0;i<nr;++i) {
            Real balance=0;
            for(std::size_t j=0;j<nr;++j) balance+=result.total[(g*nr+j)*nr+i]-result.total[(g*nr+i)*nr+j];
            result.balanceResidual[g]=std::max(result.balanceResidual[g],std::abs(balance));
        }
    }
    return result;
}

ThermalTransmission ThermalSystem::transmission(const std::vector<Real>& wavelengths,
    const std::vector<Vec2>& wavevectors,const std::vector<std::vector<Real>>& gapProfiles,int workers) const {
    if(wavelengths.empty()||wavevectors.empty()) throw std::invalid_argument("thermal scan axes must not be empty");
    for(auto w:wavelengths) requirePositive(w,"wavelength_um");
    for(auto k:wavevectors) {requireFinite(k.x,"kx_um_inv");requireFinite(k.y,"ky_um_inv");}
    const auto profiles=gapProfiles.empty()?std::vector<std::vector<Real>>{mData->gaps}:gapProfiles;
    for(const auto& g:profiles) validateGaps(g,mData->bodies.size()-1);
    auto first=prepare(wavelengths.front(),wavevectors.front()).transmission(profiles);
    const std::size_t nr=first.reservoirs.size(),nw=wavelengths.size(),nk=wavevectors.size();
    ThermalTransmission result;
    result.wavelengthsUm=wavelengths;result.wavevectorsUmInv=wavevectors;
    result.gapsUm=profiles;result.reservoirs=first.reservoirs;
    const auto points=checkedProduct(nw,nk,"thermal samples");
    const auto count=checkedProduct(checkedProduct(profiles.size(),points,"thermal profiles"),nr*nr,"thermal reservoirs");
    result.total.resize(count);result.te.resize(count);result.tm.resize(count);
    result.balanceResidual.resize(profiles.size()*points);
    std::vector<PeriodicTensorCache> staticCaches;
    for(const auto& body:mData->bodies) {
        const ComputationScope scope(body.state.computation);
        const auto builder=makeStackBuilder(body.state);
        staticCaches.push_back(builder.makeStaticPeriodicCache(wavelengths.front()));
    }
    runIndexedJobs(nw,workers,[&](std::size_t wi) {
        std::vector<StackEngine> engines;
        std::vector<PeriodicTensorCache> caches;
        for(std::size_t i=0;i<mData->bodies.size();++i) {
            const auto& b=mData->bodies[i];
            const ComputationScope scope(b.state.computation);
            engines.emplace_back(b.state);
            caches.push_back(engines.back().builder().makePeriodicTensorCache(wavelengths[wi],&staticCaches[i]));
        }
        runIndexedJobs(nk,nw==1?workers:1,[&](std::size_t ki) {
            auto solved=ThermalPoint(mData->prepare(wavelengths[wi],wavevectors[ki],engines,caches,false)).transmission(profiles);
            if(solved.reservoirs!=result.reservoirs) throw std::invalid_argument("thermal reservoir topology must not change with wavelength");
            for(std::size_t g=0;g<profiles.size();++g) {
                const auto offset=((g*nw+wi)*nk+ki)*nr*nr;
                for(std::size_t j=0;j<nr*nr;++j) {
                    result.total[offset+j]=solved.total[g*nr*nr+j];
                    result.te[offset+j]=solved.te[g*nr*nr+j];result.tm[offset+j]=solved.tm[g*nr*nr+j];
                }
                result.balanceResidual[(g*nw+wi)*nk+ki]=solved.balanceResidual[g];
            }
        });
    });
    return result;
}

std::vector<ThermalBody> thermalLayerGroups(const ThermalBody& body,const std::vector<std::size_t>& boundaries) {
    const auto count=body.state.layers.size();
    if(boundaries.size()<2||boundaries.front()!=0||boundaries.back()!=count)
        throw std::invalid_argument("layer boundaries must start at 0 and end at the layer count");
    for(std::size_t i=1;i<boundaries.size();++i)
        if(boundaries[i]<=boundaries[i-1]||boundaries[i]>count)
            throw std::invalid_argument("layer boundaries must strictly increase within the layer count");
    std::vector<ThermalBody> result;
    for(std::size_t i=1;i<boundaries.size();++i) {
        auto b=body;
        b.state.layers.assign(body.state.layers.begin()+boundaries[i-1],body.state.layers.begin()+boundaries[i]);
        if(i>1) b.state.superstrate=Material::vacuum();
        if(i+1<boundaries.size()) b.state.substrate=Material::vacuum();
        result.push_back(std::move(b));
    }
    return result;
}

Real planckEnergy(Real omega,Real temperature) {
    nonnegative(omega,"omega_rad_s");nonnegative(temperature,"temperature_K");
    if(temperature==0) return 0;
    const Real x=hbar*omega/(boltzmann*temperature);
    if(x==0) return boltzmann*temperature;
    if(x>700) return 0;
    return boltzmann*temperature*x/std::expm1(x);
}

Real planckTemperatureDerivative(Real omega,Real temperature) {
    nonnegative(omega,"omega_rad_s");nonnegative(temperature,"temperature_K");
    if(temperature==0) return 0;
    const Real x=hbar*omega/(boltzmann*temperature);
    if(x<1e-5) return boltzmann*(1-x*x/12);
    if(x>700) return 0;
    const Real denominator=-std::expm1(-x);
    return boltzmann*x*x*std::exp(-x)/(denominator*denominator);
}

std::vector<Real> integrateThermalWavevectors(const ThermalTransmission& t,const std::vector<Real>& weights) {
    const auto nk=t.wavevectorsUmInv.size(),nw=t.wavelengthsUm.size(),nr=t.reservoirs.size();
    if(weights.size()!=nk) throw std::invalid_argument("one physical dkx*dky weight is required per wavevector");
    for(auto weight:weights) nonnegative(weight,"wavevector_weight");
    if(t.total.size()!=t.gapsUm.size()*nw*nk*nr*nr) throw std::invalid_argument("invalid thermal transmission dimensions");
    std::vector<Real> result(t.gapsUm.size()*nw*nr*nr);
    for(std::size_t g=0;g<t.gapsUm.size();++g) for(std::size_t w=0;w<nw;++w)
        for(std::size_t k=0;k<nk;++k) for(std::size_t c=0;c<nr*nr;++c)
            result[(g*nw+w)*nr*nr+c]+=t.total[((g*nw+w)*nk+k)*nr*nr+c]*weights[k]*1e12/(twoPi*twoPi);
    return result;
}

ThermalExchange integrateThermalExchange(const std::vector<Real>& omega,const std::vector<Real>& weights,
    const std::vector<Real>& kernels,const std::vector<Real>& temperatures) {
    const auto nr=temperatures.size();
    if(nr==0||omega.empty()||weights.size()!=omega.size()||kernels.size()!=omega.size()*nr*nr)
        throw std::invalid_argument("inconsistent thermal integration axes");
    for(auto temperature:temperatures) nonnegative(temperature,"temperature_K");
    ThermalExchange out{Matrix(nr,nr),Matrix(nr,nr),std::vector<Real>(nr),std::vector<Real>(nr)};
    for(std::size_t w=0;w<omega.size();++w) {
        requirePositive(omega[w],"omega_rad_s");nonnegative(weights[w],"omega_weight");
        for(std::size_t source=0;source<nr;++source) for(std::size_t dest=0;dest<nr;++dest) {
            if(source==dest) continue;
            const auto k=kernels[(w*nr+source)*nr+dest];requireFinite(k,"thermal_kernel");
            const auto factor=weights[w]/twoPi*k;
            const auto power=factor*planckEnergy(omega[w],temperatures[source]);
            out.directed(source,dest)+=power;
            out.conductance(dest,source)+=factor*planckTemperatureDerivative(omega[w],temperatures[source]);
            out.conductance(source,source)-=factor*planckTemperatureDerivative(omega[w],temperatures[source]);
            // Form spectral pair differences before integration to avoid
            // subtracting large integrated unidirectional powers at small ΔT.
            const auto reverse=kernels[(w*nr+dest)*nr+source];
            const auto t1=temperatures[source],t2=temperatures[dest];
            Real difference;
            if(std::abs(t1-t2)<1e-5*std::max(t1,t2))
                difference=(t1-t2)*planckTemperatureDerivative(omega[w],(t1+t2)/2);
            else difference=planckEnergy(omega[w],t1)-planckEnergy(omega[w],t2);
            const Real net=weights[w]/twoPi*(difference*k+planckEnergy(omega[w],t2)*(k-reverse));
            out.net[dest]+=net;out.photonsNet[dest]+=net/(hbar*omega[w]);
        }
    }
    return out;
}

std::vector<Matrix> ThermalPoint::gapCorrelation(const std::vector<Real>& gaps,std::size_t gap,
    const std::vector<Vec3>& points,const std::vector<Real>& temperatures) const {
    auto result = gapCrossCorrelation(gaps,gap,points,gap,points,temperatures);
    for (auto& matrix : result) matrix = hermitian(std::move(matrix));
    return result;
}

std::vector<Matrix> ThermalPoint::gapCrossCorrelation(const std::vector<Real>& gaps,std::size_t gap,
    const std::vector<Vec3>& points,std::size_t otherGap,const std::vector<Vec3>& other,
    const std::vector<Real>& temperatures) const {
    const auto& d=*mData;
    const ComputationScope scope(d.computation);
    if(gap>=gaps.size()||otherGap>=gaps.size()||temperatures.size()!=d.reservoirs.size()||points.size()!=other.size())
        throw std::invalid_argument("invalid thermal gap, point pairs or reservoir temperatures");
    for(auto t:temperatures) nonnegative(t,"temperature_K");
    const auto net=d.network(gaps);
    Matrix outgoing(d.dimension,d.dimension);
    for(std::size_t source=0;source<temperatures.size();++source) {
        const auto fields=d.sourceFields(net,source).second;
        outgoing=outgoing+planckEnergy(twoPi*lightSpeed/(d.wavelength*1e-6),temperatures[source])*
            covariance(fields,d.sourceCovariance(source));
    }
    std::vector<Matrix> result;
    for(std::size_t i=0;i<points.size();++i)
        result.push_back(d.fieldMap(gaps,gap,points[i])*outgoing*adjoint(d.fieldMap(gaps,otherGap,other[i])));
    return result;
}

ThermalField ThermalPoint::bodyExcess(const std::vector<Real>& gaps,std::size_t body,
    const std::vector<Vec3>& points,const std::vector<Real>& temperatures) const {
    const auto& d = *mData;
    const ComputationScope scope(d.computation);
    if (body >= d.bodies.size() || temperatures.size() != d.reservoirs.size())
        throw std::invalid_argument("invalid thermal body or reservoir temperatures");
    for (auto t : temperatures) nonnegative(t,"temperature_K");
    const auto& b = d.bodies[body];
    if (!b.fields) throw std::logic_error("thermal point has no prepared field data");
    const auto& f = *b.fields;
    const auto thickness = finiteLayerThicknesses(f.state.layers);
    const Real depth = std::accumulate(thickness.begin(),thickness.end(),Real{});
    auto local = points;
    for (auto& point : local) {
        if ((b.top && point.z <= 0) || (b.bottom && point.z >= depth))
            throw std::invalid_argument("body field points must be inside the body, outside its vacuum ports");
        point.x -= f.shift.x; point.y -= f.shift.y;
    }
    const auto net = d.network(gaps);
    const auto size = b.scattering.rows(), nc = d.channels;
    const Real omega = twoPi*lightSpeed/(d.wavelength*1e-6);
    Matrix incident(size,size);
    for (std::size_t source=0;source<temperatures.size();++source) {
        if (source == body || temperatures[source] == temperatures[body]) continue;
        const auto input = d.sourceFields(net,source).first.block(b.offset,0,size,
            source < d.bodies.size() ? d.bodies[source].scattering.rows() : nc);
        const Real hot = temperatures[source], cold = temperatures[body];
        const Real difference = std::abs(hot-cold) < Real{1e-5}*std::max(hot,cold)
            ? (hot-cold)*planckTemperatureDerivative(omega,(hot+cold)/2)
            : planckEnergy(omega,hot)-planckEnergy(omega,cold);
        incident = incident+difference*covariance(input,d.sourceCovariance(source));
    }
    Matrix top(nc,size),bottom(nc,size);
    for (std::size_t col=0;col<size;++col) {
        const auto h = col%(nc/2);
        const auto phase = std::exp(iu*twoPi/d.wavelength*(d.kx[h]*f.shift.x+d.ky[h]*f.shift.y));
        const auto scale = std::sqrt(2*vacuumImpedance)*f.input[col]*phase;
        if (b.top && col < nc) top(col,col) = scale;
        else bottom(col%nc,col) = scale;
    }
    auto response = samplePreparedFieldResponse(f.state,f.stack,f.cache,local,top,bottom);
    ThermalField result;
    constexpr Real epsilon0 = 8.8541878128e-12, mu0 = 1.25663706212e-6;
    for (std::size_t i=0;i<response.fields.size();++i) {
        auto& field = response.fields[i];
        for (std::size_t row=3;row<6;++row)
            for (std::size_t col=0;col<size;++col) field(row,col) /= vacuumImpedance;
        auto correlation = covariance(field,incident);
        Complex loss{};
        const auto& [epsilon,mu] = response.materials[i];
        for (std::size_t row=0;row<3;++row) for (std::size_t col=0;col<3;++col) {
            const auto electric = (epsilon(row,col)-std::conj(epsilon(col,row)))/(Real{2}*iu);
            const auto magnetic = (mu(row,col)-std::conj(mu(col,row)))/(Real{2}*iu);
            loss += epsilon0*electric*correlation(col,row)+mu0*magnetic*correlation(col+3,row+3);
        }
        result.loss.push_back(omega/2*loss.real());
        result.correlation.push_back(std::move(correlation));
    }
    return result;
}

ThermalBalance solveThermalBalance(const ThermalFunction& power, std::vector<Real> temperatures,
    const std::vector<std::size_t>& fixed, Real time, Real tolerance, int maxIterations) {
    requireFinite(time,"time");
    requirePositive(tolerance,"power tolerance");
    if (maxIterations < 1) throw std::invalid_argument("max iterations must be positive");
    const auto free = freeTemperatures(temperatures,fixed);
    Evaluation evaluate{power,temperatures.size()};
    auto result = newton(evaluate,std::move(temperatures),free,time,tolerance,maxIterations);
    result.jacobian = derivative(evaluate,time,result.temperatures);
    result.evaluations = evaluate.calls;
    return result;
}

ThermalHistory evolveThermalTemperatures(const ThermalFunction& rate, std::vector<Real> temperatures,
    const std::vector<std::size_t>& fixed, const std::vector<Real>& times,
    Real absoluteTolerance, Real relativeTolerance, Real maxStep, std::size_t maxSteps) {
    const auto free = freeTemperatures(temperatures,fixed);
    requirePositive(absoluteTolerance,"temperature absolute tolerance");
    requireFinite(relativeTolerance,"temperature relative tolerance");
    requireFinite(maxStep,"max step");
    if (relativeTolerance < 0 || maxStep < 0 || maxSteps == 0 || times.size() < 2)
        throw std::invalid_argument("invalid thermal time controls");
    for (std::size_t i = 0; i < times.size(); ++i) {
        requireFinite(times[i],"time");
        if (i && times[i] <= times[i-1]) throw std::invalid_argument("times must strictly increase");
    }
    const auto size = temperatures.size();
    ThermalHistory result;
    result.temperatures.reserve(checkedProduct(size,times.size(),"thermal history"));
    result.temperatures.insert(result.temperatures.end(),temperatures.begin(),temperatures.end());
    Evaluation evaluate{rate,size};
    const Real span = times.back()-times.front();
    requirePositive(span,"time span");
    if (maxStep == 0) maxStep = span;
    Real step = std::min(maxStep,span/100), time = times.front();
    const auto advance = [&](const std::vector<Real>& start, Real end, Real dt) {
        ThermalFunction residual = [&](Real now,const std::vector<Real>& trial) {
            auto values = evaluate(now,trial);
            for (std::size_t i = 0; i < size; ++i) values[i] = trial[i]-start[i]-dt*values[i];
            return values;
        };
        Evaluation equation{residual,size};
        return newton(equation,start,free,end,absoluteTolerance*Real{.01},40).temperatures;
    };
    for (std::size_t sample = 1; sample < times.size(); ++sample) {
        while (time < times[sample]) {
            if (result.accepted + result.rejected >= maxSteps)
                throw std::runtime_error("thermal time integration exceeded MaxSteps");
            const Real dt = std::min(step,times[sample]-time);
            if (time+dt/2 == time || time+dt == time)
                throw std::runtime_error("thermal time step is below floating-point resolution");
            Real error = std::numeric_limits<Real>::infinity();
            std::vector<Real> refined;
            try {
                const auto coarse = advance(temperatures,time+dt,dt);
                auto half = advance(temperatures,time+dt/2,dt/2);
                refined = advance(half,time+dt,dt/2);
                error = 0;
                for (auto i : free) {
                    const Real scale = absoluteTolerance+relativeTolerance*std::max(temperatures[i],refined[i]);
                    error = std::max(error,std::abs(refined[i]-coarse[i])/scale);
                }
            } catch (const StepFailure&) {}
            if (error <= 1) {
                temperatures = std::move(refined);
                time = dt == times[sample]-time ? times[sample] : time+dt;
                ++result.accepted;
            } else ++result.rejected;
            const Real factor = error == 0 ? Real{4} : std::clamp(Real{.9}/std::sqrt(error),Real{.2},Real{4});
            step = std::min(maxStep,dt*factor);
        }
        result.temperatures.insert(result.temperatures.end(),temperatures.begin(),temperatures.end());
    }
    result.evaluations = evaluate.calls;
    return result;
}

ThermalIntegral integrateThermalAdaptive(const std::function<std::vector<Real>(Real)>& evaluate,
    const std::vector<Real>& edges, Real absoluteTolerance, Real relativeTolerance, std::size_t maxIntervals) {
    requirePositive(absoluteTolerance,"integration absolute tolerance");
    requireFinite(relativeTolerance,"integration relative tolerance");
    if (relativeTolerance < 0 || edges.size() < 2 || maxIntervals < edges.size()-1)
        throw std::invalid_argument("invalid integration controls");
    for (std::size_t i = 0; i < edges.size(); ++i) {
        requireFinite(edges[i],"integration edge");
        if (i && edges[i] <= edges[i-1]) throw std::invalid_argument("integration edges must strictly increase");
    }
    constexpr std::array<Real,8> nodes{.9914553711208126,.9491079123427585,.8648644233597691,
        .7415311855993944,.5860872354676911,.4058451513773972,.2077849550078985,0};
    constexpr std::array<Real,8> weights{.02293532201052922,.06309209262997855,.1047900103222502,
        .1406532597155259,.1690047266392679,.1903505780647854,.2044329400752989,.2094821410847278};
    constexpr std::array<Real,4> gauss{.1294849661688697,.2797053914892767,.3818300505051189,.4179591836734694};
    ThermalIntegral result;
    std::size_t size = 0;
    const auto sample = [&](Real x) {
        auto value = evaluate(x);
        ++result.evaluations;
        if (!size) size = value.size();
        if (!size || value.size() != size) throw std::invalid_argument("integrand must have a fixed nonempty shape");
        for (auto v : value) requireFinite(v,"integrand");
        return value;
    };
    const auto integrate = [&](Real left,Real right) {
        const Real middle = left/2+right/2, half = right/2-left/2;
        const auto center = sample(middle);
        Interval interval{left,right,std::vector<Real>(size),std::vector<Real>(size)};
        std::vector<Real> coarse(size), absolute(size), deviation(size);
        std::array<std::vector<Real>,14> values;
        for (std::size_t j = 0; j < size; ++j) {
            interval.value[j] = weights[7]*center[j];
            coarse[j] = gauss[3]*center[j];
            absolute[j] = weights[7]*std::abs(center[j]);
        }
        for (std::size_t i = 0; i < 7; ++i) {
            values[2*i] = sample(middle-half*nodes[i]);
            values[2*i+1] = sample(middle+half*nodes[i]);
            for (std::size_t j = 0; j < size; ++j) {
                const Real sum = values[2*i][j]+values[2*i+1][j];
                interval.value[j] += weights[i]*sum;
                absolute[j] += weights[i]*(std::abs(values[2*i][j])+std::abs(values[2*i+1][j]));
                if (i%2) coarse[j] += gauss[i/2]*sum;
            }
        }
        for (std::size_t j = 0; j < size; ++j) {
            const Real mean = interval.value[j]/2;
            deviation[j] = weights[7]*std::abs(center[j]-mean);
            for (std::size_t i = 0; i < 7; ++i)
                deviation[j] += weights[i]*(std::abs(values[2*i][j]-mean)+std::abs(values[2*i+1][j]-mean));
            const Real raw = std::abs(interval.value[j]-coarse[j])*half;
            const Real spread = deviation[j]*half;
            interval.error[j] = spread > 0 ? spread*std::pow(std::min(Real{1},200*raw/spread),Real{1.5}) : raw;
            interval.error[j] = std::max(interval.error[j],50*std::numeric_limits<Real>::epsilon()*absolute[j]*half);
            interval.value[j] *= half;
        }
        return interval;
    };
    std::vector<Interval> intervals;
    for (std::size_t i = 1; i < edges.size(); ++i) intervals.push_back(integrate(edges[i-1],edges[i]));
    for (;;) {
        result.value.assign(size,0);
        result.error.assign(size,0);
        for (const auto& interval : intervals)
            for (std::size_t j = 0; j < size; ++j) {
                result.value[j] += interval.value[j];
                result.error[j] += interval.error[j];
            }
        result.intervals = intervals.size();
        result.converged = true;
        for (std::size_t j = 0; j < size; ++j)
            result.converged = result.converged && result.error[j] <= absoluteTolerance+relativeTolerance*std::abs(result.value[j]);
        if (result.converged || intervals.size() == maxIntervals) return result;
        const auto priority = [&](const Interval& interval) {
            Real score = 0;
            for (std::size_t j = 0; j < size; ++j)
                score = std::max(score,interval.error[j]/(absoluteTolerance+relativeTolerance*std::abs(result.value[j])));
            return score;
        };
        auto worst = std::max_element(intervals.begin(),intervals.end(),
            [&](const Interval& a,const Interval& b) { return priority(a)<priority(b); });
        const Real middle = worst->left/2+worst->right/2;
        if (middle == worst->left || middle == worst->right) return result;
        auto left = integrate(worst->left,middle), right = integrate(middle,worst->right);
        *worst = std::move(left);
        intervals.push_back(std::move(right));
    }
}

}
