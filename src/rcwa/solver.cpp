#include "rcwa/solver.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include <cmath>
#include <limits>

#include "rcwa/fourier.hpp"
#include "rcwa/engine.hpp"

namespace rcwa {

DesignResult optimizeDesign(const DesignEvaluation& evaluate,std::vector<Real> initial,
    const std::vector<std::array<Real,2>>& bounds,const std::vector<Real>& weights,
    Real beta,int iterations,Real tolerance) {
    requireFinite(beta,"soft minimum beta");requirePositive(tolerance,"design tolerance");
    if(initial.empty() || bounds.size()!=initial.size() || weights.empty() || beta<0 || iterations<0)
        throw std::invalid_argument("invalid design dimensions, beta or iteration count");
    const auto n=initial.size();
    std::vector<Real> span(n);
    for(std::size_t j=0;j<n;++j) {
        const auto [lo,hi]=bounds[j];
        requireFinite(initial[j],"initial design");
        span[j]=hi-lo;
        requirePositive(span[j],"design bound width");
        if(initial[j]<lo || initial[j]>hi) throw std::invalid_argument("initial design outside bounds");
    }
    double total=0;
    for(auto w:weights) {requirePositive(w,"scenario weight");total+=w;}
    if(!std::isfinite(total)) throw std::invalid_argument("scenario weight sum overflow");
    // Maintain the exponential sum relative to the worst score seen so far.
    // Each scenario's reverse graph can be released before evaluating the next.
    const auto sample=[&](const std::vector<Real>& x) {
        DesignResult out;out.design=x;
        std::vector<double> grad(n);
        double worst=0,sum=0,mean=0;
        for(std::size_t i=0;i<weights.size();++i) {
            const auto [value,g]=evaluate(x,i);
            requireFinite(value,"design score");
            if(g.size()!=n) throw std::invalid_argument("scenario gradient length must match design");
            out.values.push_back(value);
            if(!i) worst=value;
            if(value<worst) {
                const double scale=std::exp(beta*(value-worst));
                sum*=scale;
                for(auto& v:grad) v*=scale;
                worst=value;
            }
            const double w=weights[i]*std::exp(beta*(worst-value));
            sum+=w;mean+=double(weights[i])/total*value;
            for(std::size_t j=0;j<n;++j) {
                requireFinite(g[j],"design gradient");
                grad[j]+=w*g[j];
            }
        }
        out.objective=static_cast<Real>(beta==0?mean:worst-std::log(sum/total)/beta);
        requireFinite(out.objective,"joint design objective");
        for(double v:grad) {
            out.gradient.push_back(static_cast<Real>(v/sum));
            requireFinite(out.gradient.back(),"joint design gradient");
        }
        return out;
    };
    auto result=sample(initial);
    std::vector<Real> history{result.objective},trial(n);
    result.status=iterations?"iteration_limit":"evaluated";
    for(int iter=0;iter<iterations;++iter) {
        Real projected{};
        for(std::size_t j=0;j<n;++j) {
            const auto [lo,hi]=bounds[j];
            const auto q=(result.design[j]-lo)/span[j];
            projected=std::max(projected,std::abs(std::clamp(q+span[j]*result.gradient[j],Real{0},Real{1})-q));
        }
        if(projected<=tolerance) {result.status="converged";break;}
        bool accepted=false;
        for(Real step=1;step>std::numeric_limits<Real>::epsilon();step/=2) {
            double gain=0;
            for(std::size_t j=0;j<n;++j) {
                const auto [lo,hi]=bounds[j];
                trial[j]=std::clamp(result.design[j]+step*span[j]*span[j]*result.gradient[j],lo,hi);
                gain+=double(trial[j]-result.design[j])*result.gradient[j];
            }
            if(!(gain>0)) break;
            auto next=sample(trial);
            if(next.objective>result.objective && next.objective-result.objective>=1e-4*gain) {
                result=std::move(next);history.push_back(result.objective);
                result.status="iteration_limit";accepted=true;break;
            }
        }
        if(!accepted) {result.status="stalled";break;}
    }
    result.history=std::move(history);
    return result;
}

struct DifferentiableScattering::Data {
    detail::MatrixTape tape;
    detail::DifferentiableSBlocks outputs;
    std::vector<detail::ConstitutiveInputs> inputs;
    std::vector<detail::MatrixTape::Id> thickness;
    std::vector<HarmonicIndex> orders;
    std::vector<int> doublings;
    std::vector<Real> topWeights,bottomWeights;
    SMatrix scattering;
    // Unpartitioned transverse axes conserve their harmonic index. Each block
    // owns a graph; a power objective visits only blocks with nonzero seeds.
    std::vector<DifferentiableScattering> blocks;
    std::vector<std::vector<std::size_t>> blockChannels;
    std::vector<std::array<std::size_t,2>> gridSizes;
};

namespace {

Matrix differentiablePorts(const std::vector<Complex>& kx,const std::vector<Complex>& ky,
    Real index,std::vector<Real>& weights) {
    const auto h=kx.size(); Matrix basis(4*h,4*h); weights.resize(2*h);
    for(std::size_t i=0;i<h;++i) {
        const Real x=kx[i].real(),y=ky[i].real(),rho=std::hypot(x,y);
        const auto kz=std::sqrt(Complex{index*index-x*x-y*y,0});
        if(std::abs(kz)<=Real{64}*std::numeric_limits<Real>::epsilon()*std::max(index,rho))
            throw std::invalid_argument("differentiable scattering excludes exact exterior Rayleigh thresholds");
        const Real cx=rho>0 ? x/rho : Real{1},cy=rho>0 ? y/rho : Real{0};
        weights[i]=weights[h+i]=kz.real();
        for(std::size_t side=0;side<2;++side) {
            const Real sign=side ? Real{-1}:Real{1}; const auto s=side*2*h+i,p=s+h;
            basis(i,s)=-cy;basis(h+i,s)=cx;
            basis(2*h+i,s)=-sign*kz*cx;basis(3*h+i,s)=-sign*kz*cy;
            basis(i,p)=kz*cx/index;basis(h+i,p)=kz*cy/index;
            basis(2*h+i,p)=-sign*index*cy;basis(3*h+i,p)=sign*index*cx;
        }
    }
    return basis;
}

Real incidentPower(const std::vector<Complex>& incident,const std::vector<Real>& weights) {
    if(incident.size()!=weights.size()) throw std::invalid_argument("incident amplitudes must have length 2H (s then p)");
    Real power{};
    for(std::size_t i=0;i<incident.size();++i) {
        requireFinite(incident[i],"incident amplitude");
        if(weights[i]<=0 && incident[i]!=Complex{})
            throw std::invalid_argument("power objectives require propagating incident channels");
        power+=weights[i]*std::norm(incident[i]);
    }
    requirePositive(power,"incident power");return power;
}

// For a = S_i u and f = w |a|^2, df = Re tr(seed^H dS).
void addPowerSeed(Matrix& seed,std::size_t i,Real weight,Complex amplitude,
    const std::vector<Complex>& incident) {
    if(weight==0 || amplitude==Complex{}) return;
    if(seed.empty()) seed.reset(incident.size(),incident.size());
    const auto factor=2*weight*amplitude;
    for(std::size_t j=0;j<incident.size();++j) if(incident[j]!=Complex{})
        seed(i,j)+=factor*std::conj(incident[j]);
}

}

DifferentiableScattering::DifferentiableScattering(const std::vector<DifferentiableLayer>& layers,
    Vec2 period,int orderX,int orderY,Real wavelength,Vec2 incidentNormalized,
    Real topIndex,Real bottomIndex,LiOrder liOrder,int minimumDoublings) {
    requirePositive(period.x,"period x");requirePositive(period.y,"period y");
    requirePositive(wavelength,"wavelength");requirePositive(topIndex,"top index");requirePositive(bottomIndex,"bottom index");
    requireFinite(incidentNormalized.x,"incident kx/k0");requireFinite(incidentNormalized.y,"incident ky/k0");
    if(orderX<0 || orderY<0 || orderX>1024 || orderY>1024)
        throw std::invalid_argument("differentiable orders must be in [0,1024]");
    if(minimumDoublings<0 || minimumDoublings>40)
        throw std::invalid_argument("minimum doublings must be in [0,40]");
    if(liOrder!=LiOrder::YThenX && liOrder!=LiOrder::XThenY)
        throw std::invalid_argument("full constitutive Li factorization requires YThenX or XThenY");
    auto data=std::make_shared<Data>();auto& tape=data->tape;
    // Match the Fourier construction's rectangular y-major ordering explicitly.
    std::vector<Complex> kx,ky;
    for(int n=-orderY;n<=orderY;++n) for(int m=-orderX;m<=orderX;++m) {
        data->orders.push_back({m,n});
        kx.push_back(incidentNormalized.x+m*wavelength/period.x);
        ky.push_back(incidentNormalized.y+n*wavelength/period.y);
    }
    const auto top=differentiablePorts(kx,ky,topIndex,data->topWeights);
    const auto bottom=differentiablePorts(kx,ky,bottomIndex,data->bottomWeights);
    const auto channels=2*kx.size();
    const auto unpartitioned=[&](bool x) {
        return std::all_of(layers.begin(),layers.end(),[&](const DifferentiableLayer& layer) {
            const auto& axis=x?layer.constitutive.x:layer.constitutive.y;
            return axis.size()==2 && axis.front()==Real{-.5} && axis.back()==Real{.5};
        });
    };
    const bool splitX=orderX>0 && unpartitioned(true),splitY=orderY>0 && unpartitioned(false);
    if(splitX || splitY) {
        const auto h=kx.size();
        const int localX=splitX?0:orderX,localY=splitY?0:orderY;
        const int fixedX=splitX?orderX:0,fixedY=splitY?orderY:0;
        data->doublings.resize(layers.size());
        data->scattering={Matrix(channels,channels),Matrix(channels,channels),Matrix(channels,channels),Matrix(channels,channels)};
        const std::array<Matrix*,4> output{&data->scattering.S11,&data->scattering.S12,&data->scattering.S21,&data->scattering.S22};
        for(int n=-fixedY;n<=fixedY;++n) for(int m=-fixedX;m<=fixedX;++m) {
            data->blocks.emplace_back(layers,period,localX,localY,wavelength,
                Vec2{incidentNormalized.x+m*wavelength/period.x,incidentNormalized.y+n*wavelength/period.y},
                topIndex,bottomIndex,liOrder,minimumDoublings);
            std::vector<std::size_t> indices;
            for(std::size_t polarization=0;polarization<2;++polarization)
                for(int y=-localY;y<=localY;++y) for(int x=-localX;x<=localX;++x)
                    indices.push_back(polarization*h+std::size_t(n+y+orderY)*(2*orderX+1)+m+x+orderX);
            const auto& part=data->blocks.back();const auto& s=part.scattering();
            const std::array<const Matrix*,4> source{&s.S11,&s.S12,&s.S21,&s.S22};
            for(std::size_t b=0;b<4;++b) for(std::size_t r=0;r<indices.size();++r) for(std::size_t c=0;c<indices.size();++c)
                (*output[b])(indices[r],indices[c])=(*source[b])(r,c);
            data->blockChannels.push_back(std::move(indices));
            for(std::size_t l=0;l<layers.size();++l) data->doublings[l]=std::max(data->doublings[l],part.doublings()[l]);
        }
        // The child constructors have validated every material grid.
        for(const auto& layer:layers)
            data->gridSizes.push_back({layer.constitutive.x.size()-1,layer.constitutive.y.size()-1});
        mData=std::move(data);return;
    }
    const auto zero=tape.input(Matrix(channels,channels),false),identity=tape.input(Matrix::identity(channels),false);
    data->outputs={zero,identity,identity,zero};
    for(const auto& layer:layers) {
        requireFinite(layer.thicknessUm,"layer thickness");
        if(layer.thicknessUm<0) throw std::invalid_argument("layer thickness must be nonnegative");
        detail::ConstitutiveInputs inputs;
        const auto constitutive=detail::differentiableConstitutiveFourier(tape,layer.constitutive,orderX,orderY,liOrder,inputs);
        const auto state=detail::differentiableMaxwellOperator(tape,constitutive,DiagonalOperator(kx),DiagonalOperator(ky));
        const auto thickness=tape.input(Matrix(1,1,layer.thicknessUm));int doublings{};
        const auto scattering=detail::differentiableLayerScattering(tape,state,thickness,wavelength,top,minimumDoublings,doublings);
        // The empty stack is an identity connection, not a physical layer.
        data->outputs=data->inputs.empty()?scattering:detail::differentiableCascade(tape,data->outputs,scattering);
        data->inputs.push_back(std::move(inputs));data->thickness.push_back(thickness);data->doublings.push_back(doublings);
    }
    // All finite layers use the top reference ports. Identical exterior media
    // require no conversion; this decision involves no differentiable input.
    if(topIndex!=bottomIndex) {
        const auto interface=tape.input(solveLinear(bottom,top),false);
        const auto scattering=detail::differentiableTransferToScattering(tape,interface);
        data->outputs=layers.empty()?scattering:detail::differentiableCascade(tape,data->outputs,scattering);
    }
    data->scattering={tape.value(data->outputs[0]),tape.value(data->outputs[1]),tape.value(data->outputs[2]),tape.value(data->outputs[3])};
    mData=std::move(data);
}

const SMatrix& DifferentiableScattering::scattering() const {return mData->scattering;}
const std::vector<HarmonicIndex>& DifferentiableScattering::orders() const {return mData->orders;}
const std::vector<int>& DifferentiableScattering::doublings() const {return mData->doublings;}

ScatteringGradient DifferentiableScattering::vjp(const SMatrix& cotangent) const {
    const auto& d=*mData;
    const std::array<const Matrix*,4> blocks{&cotangent.S11,&cotangent.S12,&cotangent.S21,&cotangent.S22};
    if(!d.blocks.empty()) {
        const auto h=d.orders.size();
        for(const auto* block:blocks) if(!block->empty()) {
            if(block->rows()!=2*h || block->cols()!=2*h) throw std::invalid_argument("autodiff seed has incorrect shape");
            for(auto v:block->data()) requireFinite(v,"autodiff seed");
        }
        ScatteringGradient result;result.thicknessUm.resize(d.gridSizes.size());
        for(const auto& size:d.gridSizes) {
            ConstitutiveGrid grid;grid.x.assign(size[0]+1,0);grid.y.assign(size[1]+1,0);
            grid.cells.assign(size[0]*size[1],Matrix(6,6));result.constitutive.push_back(std::move(grid));
        }
        for(std::size_t i=0;i<d.blocks.size();++i) {
            const auto& indices=d.blockChannels[i];
            SMatrix seed;const std::array<Matrix*,4> local{&seed.S11,&seed.S12,&seed.S21,&seed.S22};bool active=false;
            for(std::size_t b=0;b<4;++b) if(!blocks[b]->empty()) {
                local[b]->reset(indices.size(),indices.size());
                for(std::size_t r=0;r<indices.size();++r) for(std::size_t c=0;c<indices.size();++c) {
                    const auto value=(*blocks[b])(indices[r],indices[c]);
                    (*local[b])(r,c)=value;active=active || value!=Complex{};
                }
            }
            // Couplings between conserved-harmonic blocks are structurally zero.
            if(!active) continue;
            const auto gradient=d.blocks[i].vjp(seed);
            for(std::size_t l=0;l<d.gridSizes.size();++l) {
                result.thicknessUm[l]+=gradient.thicknessUm[l];
                auto& target=result.constitutive[l];const auto& source=gradient.constitutive[l];
                for(std::size_t cell=0;cell<target.cells.size();++cell)
                    for(std::size_t j=0;j<target.cells[cell].size();++j)
                        target.cells[cell].data()[j]+=source.cells[cell].data()[j];
                for(std::size_t j=0;j<target.x.size();++j) target.x[j]+=source.x[j];
                for(std::size_t j=0;j<target.y.size();++j) target.y[j]+=source.y[j];
            }
        }
        return result;
    }
    std::vector<std::pair<detail::MatrixTape::Id,Matrix>> seeds;
    for(std::size_t i=0;i<4;++i) if(!blocks[i]->empty()) seeds.emplace_back(d.outputs[i],*blocks[i]);
    const auto gradients=d.tape.backward(seeds);
    ScatteringGradient result;
    const auto scalar=[&](auto id) {return gradients[id].empty()?Real{0}:gradients[id](0,0).real();};
    for(std::size_t l=0;l<d.inputs.size();++l) {
        ConstitutiveGrid grid;grid.x.clear();grid.y.clear();
        for(auto id:d.inputs[l].cells) grid.cells.push_back(gradients[id].empty()?Matrix(6,6):gradients[id]);
        for(auto id:d.inputs[l].x) grid.x.push_back(scalar(id));
        for(auto id:d.inputs[l].y) grid.y.push_back(scalar(id));
        result.constitutive.push_back(std::move(grid));result.thicknessUm.push_back(scalar(d.thickness[l]));
    }
    return result;
}

DifferentiablePower DifferentiableScattering::power(const std::vector<Complex>& incident,bool fromBottom) const {
    const auto& d=*mData;const auto& in=fromBottom?d.bottomWeights:d.topWeights;
    const auto& out=fromBottom?d.topWeights:d.bottomWeights;
    const Real normalization=incidentPower(incident,in);
    const Matrix input(incident.size(),1,incident);
    const auto r=(fromBottom?d.scattering.S22:d.scattering.S11)*input;
    const auto t=(fromBottom?d.scattering.S12:d.scattering.S21)*input;
    DifferentiablePower p;
    for(std::size_t i=0;i<incident.size();++i) {
        p.R+=in[i]*std::norm(r(i,0))/normalization;p.T+=out[i]*std::norm(t(i,0))/normalization;
    }
    p.A=1-p.R-p.T;return p;
}

ScatteringGradient DifferentiableScattering::powerGradient(const std::vector<Complex>& incident,
    Real reflectionWeight,Real transmissionWeight,bool fromBottom) const {
    return powerObjective({incident},{{reflectionWeight,transmissionWeight,0}},{fromBottom}).gradient;
}

DifferentiableOrderObjective DifferentiableScattering::orderObjective(HarmonicIndex order,
    const std::vector<Complex>& incident,const std::array<Real,4>& weights,bool fromBottom) const {
    const auto& d=*mData;
    const auto it=std::find_if(d.orders.begin(),d.orders.end(),[&](HarmonicIndex h) {
        return h.m==order.m && h.n==order.n;
    });
    if(it==d.orders.end()) throw std::invalid_argument("diffraction order outside the retained basis");
    const auto index=static_cast<std::size_t>(it-d.orders.begin());
    const auto& in=fromBottom?d.bottomWeights:d.topWeights;
    const auto& out=fromBottom?d.topWeights:d.bottomWeights;
    const Real normalization=incidentPower(incident,in);
    SMatrix seed;
    Real value{};
    const auto accumulate=[&](const Matrix& block,Matrix& target,const std::vector<Real>& flux,
                              std::size_t offset) {
        for(std::size_t pol=0;pol<2;++pol) {
            const auto i=index+pol*d.orders.size();
            const Real weight=weights[offset+pol];
            requireFinite(weight,"order objective weight");
            if(weight==0 || flux[i]==0) continue;
            Complex amplitude{};
            for(std::size_t j=0;j<incident.size();++j)
                amplitude+=block(i,j)*incident[j];
            value+=weight*flux[i]*std::norm(amplitude)/normalization;
            addPowerSeed(target,i,weight*flux[i]/normalization,amplitude,incident);
        }
    };
    accumulate(fromBottom?d.scattering.S22:d.scattering.S11,fromBottom?seed.S22:seed.S11,in,0);
    accumulate(fromBottom?d.scattering.S12:d.scattering.S21,fromBottom?seed.S12:seed.S21,out,2);
    requireFinite(value,"order objective value");
    return {value,vjp(seed)};
}

DifferentiablePowerObjective DifferentiableScattering::powerObjective(
    const std::vector<std::vector<Complex>>& incidents,
    const std::vector<std::array<Real,3>>& weights,const std::vector<bool>& fromBottom) const {
    if(incidents.empty() || incidents.size()!=weights.size() || incidents.size()!=fromBottom.size())
        throw std::invalid_argument("power objective requires matching nonempty incidents, weights and sides");
    const auto& d=*mData;const auto n=2*d.orders.size();
    SMatrix seed;DifferentiablePowerObjective result;
    result.powers.reserve(incidents.size());
    for(std::size_t scenario=0;scenario<incidents.size();++scenario) {
        const auto& incident=incidents[scenario];const bool bottom=fromBottom[scenario];
        const auto& in=bottom?d.bottomWeights:d.topWeights;
        const auto& out=bottom?d.topWeights:d.bottomWeights;
        for(auto weight:weights[scenario]) requireFinite(weight,"power objective weight");
        const Real normalization=incidentPower(incident,in);
        const Real wr=weights[scenario][0]-weights[scenario][2];
        const Real wt=weights[scenario][1]-weights[scenario][2];
        requireFinite(wr,"effective reflection weight");requireFinite(wt,"effective transmission weight");
        const Matrix input(n,1,incident);
        const auto r=(bottom?d.scattering.S22:d.scattering.S11)*input;
        const auto t=(bottom?d.scattering.S12:d.scattering.S21)*input;
        DifferentiablePower p;
        for(std::size_t i=0;i<n;++i) {
            p.R+=in[i]*std::norm(r(i,0))/normalization;
            p.T+=out[i]*std::norm(t(i,0))/normalization;
        }
        p.A=1-p.R-p.T;result.powers.push_back(p);
        result.value+=weights[scenario][0]*p.R+weights[scenario][1]*p.T+weights[scenario][2]*p.A;
        const auto accumulateSeed=[&](Matrix& target,const Matrix& amplitude,
            const std::vector<Real>& flux,Real weight) {
            if(weight==0) return;
            for(std::size_t i=0;i<n;++i) if(flux[i]!=0)
                addPowerSeed(target,i,weight*flux[i]/normalization,amplitude(i,0),incident);
        };
        accumulateSeed(bottom?seed.S22:seed.S11,r,in,wr);
        accumulateSeed(bottom?seed.S12:seed.S21,t,out,wt);
    }
    requireFinite(result.value,"power objective value");
    result.gradient=vjp(seed);return result;
}

std::vector<DiffractionMuellerResult> RcwaSolver::solveDiffractionMueller(
    std::optional<bool> fromBottom, HarmonicIndex incidentOrder) const {
    return diffractionMuellerFromJones(solveDiffractionJones(fromBottom,incidentOrder));
}

void RcwaSolver::setPeriod(Vec2 periodUm) {
    requirePositive(periodUm.x,"period_x");
    requirePositive(periodUm.y,"period_y");
    mState.periodUm=periodUm;
}

void RcwaSolver::setHarmonicRanges(HarmonicRanges ranges) {
    (void)makeHarmonicBasisRanges(ranges);
    mState.harmonicRanges=ranges;
}

void RcwaSolver::setComputationOptions(ComputationOptions options) {
    validateComputationOptions(options);
    mState.computation=std::move(options);
}

namespace {

void assignFourierOptions(LayerSpec& layer,
                           const FourierConvergenceOptions& options) {
    std::visit(
        [&](auto& concrete) {
            if constexpr (requires { concrete.fourierOptions; }) {
                concrete.fourierOptions = options;
            }
        },
        layer);
}

template<class Layer>
void appendLayer(SolverState& state, Layer&& layer) {
    auto& stored = state.layers.emplace_back(std::forward<Layer>(layer));
    assignFourierOptions(stored, state.fourierOptions);
}

SMatrix makePerfectBoundarySmatrix(const PreparedStack& stack,
                                    PerfectBoundary boundary) {
    const SMatrix complete = computeStackSmatrix(stack.media);
    Matrix reflection = terminateSMatrixAtBottom(
        complete,
        computePerfectBoundaryReflection(stack.media.back(), boundary));
    const std::size_t block = reflection.rows();
    return {
        std::move(reflection),
        Matrix::zeros(block, block),
        Matrix::zeros(block, block),
        Matrix::zeros(block, block),
    };
}

}

void RcwaSolver::setWavelength(Real lambdaUm) {
    mState.wavelengthUm = lambdaUm;
}

void RcwaSolver::setIncidence(Real thetaDeg, Real phiDeg) {
    SolverState& s = mState;
    s.thetaDeg = thetaDeg;
    s.phiDeg = phiDeg;
}

void RcwaSolver::setHarmonicCount(int harmonicCount, LatticeTruncation truncation) {
    SolverState& s = mState;
    s.harmonicCount = harmonicCount;
    s.orderX = 0;
    s.orderY = 0;
    s.harmonicRanges.reset();
    s.harmonicCountMode = true;
    s.truncation = truncation;
}

void RcwaSolver::setHarmonicOrders(int orderX,
                                     int orderY,
                                     LatticeTruncation truncation) {
    SolverState& s = mState;
    s.harmonicCount = 0;
    s.orderX = orderX;
    s.orderY = orderY;
    s.harmonicRanges.reset();
    s.harmonicCountMode = false;
    s.truncation = truncation;
}

void RcwaSolver::setPolarization(Polarization pol) {
    mState.pol = pol;
}

void RcwaSolver::setFourierConvergenceOptions(FourierConvergenceOptions options) {
    validateFourierConvergenceOptions(options);
    SolverState& s = mState;
    s.fourierOptions = options;
    for (LayerSpec& layer : s.layers) {
        assignFourierOptions(layer, options);
    }
}

const FourierConvergenceOptions& RcwaSolver::fourierConvergenceOptions() const {
    return mState.fourierOptions;
}

void RcwaSolver::setSuperstrate(Material m) {
    mState.superstrate = std::move(m);
}

void RcwaSolver::setSubstrate(Material m) {
    mState.substrate = std::move(m);
}

void RcwaSolver::addLayer(LayerSpec layer) {
    appendLayer(mState, std::move(layer));
}

void RcwaSolver::addUniformLayer(Material mat, Real thicknessUm) {
    appendLayer(mState, UniformLayer{std::move(mat), thicknessUm});
}

void RcwaSolver::addGratingLayer(GratingLayer g) {
    appendLayer(mState, std::move(g));
}

void RcwaSolver::addAdaptiveTaperedGratingLayer(AdaptiveTaperedGratingLayer layer) {
    for (auto& slice : expandAdaptiveTaperedGratingLayer(layer)) {
        appendLayer(mState, std::move(slice));
    }
}

void RcwaSolver::addAdaptiveProfiledGratingLayer(AdaptiveProfiledGratingLayer layer) {
    for (auto& slice : expandAdaptiveProfiledGratingLayer(layer)) {
        appendLayer(mState, std::move(slice));
    }
}

void RcwaSolver::addPeriodicLayer2d(PeriodicLayer2D layer) {
    appendLayer(mState, std::move(layer));
}

void RcwaSolver::addPatternedLayer2d(PatternedLayer2D layer) {
    appendLayer(mState, std::move(layer));
}

void RcwaSolver::addConductorLayer(ConductorLayer layer) {
    validateConductorLayer(layer);
    appendLayer(mState, std::move(layer));
}

void RcwaSolver::addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2D layer) {
    PrecomputedPeriodicLayer2DPtr immutableLayer =
        std::make_shared<const PrecomputedPeriodicLayer2D>(std::move(layer));
    appendLayer(mState, std::move(immutableLayer));
}

void RcwaSolver::addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2DPtr layer) {
    appendLayer(mState, std::move(layer));
}

void RcwaSolver::clearLayers() {
    mState.layers.clear();
}

SpectrumResult RcwaSolver::solveSpectrumWithPerfectBoundary(
    PerfectBoundary boundary) const {
    const ComputationScope scope(mState.computation);
    const SolverState& s = mState;
    const StackEngine engine(s);
    PreparedStack stack = engine.prepare();
    const SMatrix terminated = makePerfectBoundarySmatrix(stack, boundary);
    auto diffraction = computeStackEfficienciesForPolarizations(
        stack.media,
        stack.totalHarmonics,
        stack.centerIdx,
        std::vector<Polarization>{s.pol},
        terminated);
    return makeSpectrumResult(
        stack,
        std::move(diffraction.front()),
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
}

SParameterResult RcwaSolver::solveSParameters() const {
    const SolverState& s = mState;
    const StackEngine engine(s);
    return makeSParameterResult(
        engine.scattering(engine.prepare()),
        engine.builder().geometry(),
        s.wavelengthUm,
        s.thetaDeg,
        s.phiDeg);
}

SParameterResult RcwaSolver::solveRepeatedSParameters(std::uint64_t repetitions) const {
    const auto [topEps, topMu] = mState.superstrate.tensors(mState.wavelengthUm);
    const auto [bottomEps, bottomMu] = mState.substrate.tensors(mState.wavelengthUm);
    if (topEps.v != bottomEps.v || topMu.v != bottomMu.v)
        throw std::invalid_argument("repeated S parameters require identical exterior material tensors");
    auto result = solveSParameters();
    auto repeated = repeatSMatrix({std::move(result.S11), std::move(result.S12),
                                  std::move(result.S21), std::move(result.S22)}, repetitions);
    result.S11 = std::move(repeated.S11); result.S12 = std::move(repeated.S12);
    result.S21 = std::move(repeated.S21); result.S22 = std::move(repeated.S22);
    return result;
}

SParameterResult RcwaSolver::solveSParametersWithPerfectBoundary(
    PerfectBoundary boundary) const {
    const ComputationScope scope(mState.computation);
    const SolverState& s = mState;
    const StackEngine engine(s);
    PreparedStack stack = engine.prepare();
    // The terminated lower port has zero transmission and only S11 is nonzero.
    return makeSParameterResult(makePerfectBoundarySmatrix(stack, boundary),
                                engine.builder().geometry(), s.wavelengthUm,
                                s.thetaDeg, s.phiDeg);
}

SParameterResult RcwaSolver::solveSParametersAnalyticContinuation(
    Complex blochKxReduced,
    Complex blochKyReduced,
    std::optional<Vec2> periodUm) const {
    const ComputationScope scope(mState.computation);
    const SolverState& s = mState;
    const StackBuilder builder = makeStackBuilder(s, periodUm);
    const PreparedStack stack = prepareStackFromState(
        s, builder, s.wavelengthUm, Real{0}, Real{0}, nullptr, true,
        blochKxReduced, blochKyReduced);
    return makeSParameterResult(computeStackSmatrix(stack.media), builder.geometry(),
                                s.wavelengthUm, Real{0}, Real{0});
}

}
