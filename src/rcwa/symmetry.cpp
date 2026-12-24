#include "rcwa/symmetry.hpp"
#include "rcwa/sparse.hpp"
#include "rcwa/layer.hpp"
#include "rcwa/material.hpp"
#include "rcwa/conductor.hpp"
#include <algorithm>
#include <map>

namespace rcwa {
void validateMirrorConductor(const ConductorLayer& layer,const DiagonalOperator& kx,
    const DiagonalOperator& ky,Real wavelength,const SymmetryOptions& options) {
    for (bool x : {true,false}) {
        const auto center=x?options.xUm:options.yUm; if(!center) continue;
        if(!transverseSymmetryHarmonicMap(kx,ky,kx,ky,x?-1:1,x?1:-1))
            throw std::invalid_argument("conductor mirror requires an invariant Bloch wavevector");
        const auto parity=x?std::array<int,3>{-1,1,1}:std::array<int,3>{1,-1,1};
        const Real tolerance=512*std::numeric_limits<Real>::epsilon();
        for(const auto& a:layer.apertures) {
            const auto [eps,mu]=a.material.tensors(wavelength);
            bool matched=false;
            for(const auto& b:layer.apertures) {
                if(a.widthsUm.x!=b.widthsUm.x || a.widthsUm.y!=b.widthsUm.y ||
                   a.modeOrderX!=b.modeOrderX || a.modeOrderY!=b.modeOrderY) continue;
                const Real dx=(x?2*(*center)-a.center.x:a.center.x)-b.center.x;
                const Real dy=(x?a.center.y:2*(*center)-a.center.y)-b.center.y;
                if((a.widthsUm.x<=layer.periodXUm && std::abs(std::remainder(dx,layer.periodXUm))>tolerance*layer.periodXUm) ||
                   (a.widthsUm.y<=layer.periodYUm && std::abs(std::remainder(dy,layer.periodYUm))>tolerance*layer.periodYUm)) continue;
                const auto [be,bm]=b.material.tensors(wavelength); bool equal=true;
                for(int r=0;r<3;++r) for(int c=0;c<3;++c) {
                    const Real sign=Real(parity[r]*parity[c]);
                    if(std::abs(be(r,c)-sign*eps(r,c))>tolerance*std::max(Real{1},std::abs(eps(r,c))) ||
                       std::abs(bm(r,c)-sign*mu(r,c))>tolerance*std::max(Real{1},std::abs(mu(r,c)))) equal=false;
                }
                if(equal) {matched=true;break;}
            }
            if(!matched) throw std::invalid_argument("conductor apertures violate the requested mirror symmetry");
        }
    }
}
void validateMirrorMaterial(const Tensor3& eps,const Tensor3& mu,const SymmetryOptions& options) {
    for(bool x:{true,false}) {
        if(!(x?options.xUm:options.yUm)) continue;
        const std::array<int,3> parity=x?std::array<int,3>{-1,1,1}:std::array<int,3>{1,-1,1};
        for(const auto* t:{&eps,&mu}) for(int r=0;r<3;++r) for(int c=0;c<3;++c)
            if(parity[r]!=parity[c] && (*t)(r,c)!=Complex{})
                throw std::invalid_argument("uniform material tensor violates the requested mirror symmetry");
    }
}
namespace {
struct Reflection {std::vector<std::size_t> map;std::vector<Complex> phase;};
Reflection reflection(const DiagonalOperator& kx,const DiagonalOperator& ky,
    Real wavelength,Real center,bool x,std::size_t components) {
    requireFinite(center,"mirror plane");
    auto map=transverseSymmetryHarmonicMap(kx,ky,kx,ky,x?-1:1,x?1:-1);
    if(!map) throw std::invalid_argument("requested mirror does not preserve the transverse Bloch vector and harmonic set");
    Reflection out;
    const auto n=kx.size();out.map.resize(components*n);out.phase.resize(components*n);
    const std::array<int,4> signs=x?std::array<int,4>{-1,1,1,-1}:std::array<int,4>{1,-1,-1,1};
    const auto& normal = x ? kx : ky;
    for (std::size_t h = 0; h < n; ++h) {
        const Complex phase = std::exp(iu*Real{2}*twoPi/wavelength*normal[h]*center);
        for (std::size_t c = 0; c < components; ++c) {
            out.map[c*n+h] = c*n+(*map)[h];
            out.phase[c*n+h] = Real(signs[c])*phase;
        }
    }
    return out;
}

using ParityColumn = std::vector<std::pair<std::size_t,Complex>>;
using ParitySectors = std::vector<std::vector<ParityColumn>>;

ParitySectors paritySectors(std::size_t size, const std::vector<Reflection>& reflections) {
    ParitySectors sectors(std::size_t{1} << reflections.size());
    std::vector<bool> visited(size);
    for (std::size_t seed=0; seed<size; ++seed) {
        if (visited[seed]) continue;
        for (std::size_t sector=0; sector<sectors.size(); ++sector) {
            std::map<std::size_t,Complex> column{{seed,1}};
            for (std::size_t axis=0; axis<reflections.size(); ++axis) {
                const auto& t=reflections[axis];
                const Real sign=(sector & (std::size_t{1} << axis)) ? -1 : 1;
                auto projected=column;
                for (const auto& [row,value] : column) projected[t.map[row]]+=sign*t.phase[row]*value;
                column=std::move(projected);
            }
            Real norm=0;
            for (const auto& [row,value] : column) { visited[row]=true; norm+=std::norm(value); }
            if (norm<1e-24) continue;
            ParityColumn normalized;
            normalized.reserve(column.size());
            const Real length = std::sqrt(norm);
            for (const auto& [row,value] : column)
                if (std::abs(value)>1e-14) normalized.emplace_back(row,value/length);
            sectors[sector].push_back(std::move(normalized));
        }
    }
    return sectors;
}
}
void validateMirrorTensors(const TensorFourierMatrices& tensors,const DiagonalOperator& kx,
    const DiagonalOperator& ky,Real wavelength,const SymmetryOptions& options) {
    for(bool x:{true,false}) {
        const auto center=x?options.xUm:options.yUm;if(!center) continue;
        const auto t=reflection(kx,ky,wavelength,*center,x,2);
        const auto n=kx.size();const std::array<int,3> parity=x?std::array<int,3>{-1,1,1}:std::array<int,3>{1,-1,1};
        for(const auto* blocks:{&tensors.eps,&tensors.mu,&tensors.liEpsQ,&tensors.liMuQ})
            for(int r=0;r<3;++r) for(int c=0;c<3;++c) {
                const auto& a=(*blocks)[r][c];if(a.empty()) continue;
                const Real tolerance=Real{512}*std::numeric_limits<Real>::epsilon()*std::max(Real{1},maxAbs(a));
                for(std::size_t i=0;i<n;++i) for(std::size_t j=0;j<n;++j)
                    if(std::abs(a(t.map[i],t.map[j])-Real(parity[r]*parity[c])*t.phase[i]*std::conj(t.phase[j])*a(i,j))>tolerance)
                        throw std::invalid_argument("material Fourier tensors violate the requested mirror symmetry");
            }
    }
}
Eigensystem mirrorEigensystem(const Matrix& a,const DiagonalOperator& kx,
    const DiagonalOperator& ky,Real wavelength,const SymmetryOptions& options) {
    const auto size=a.rows(),n=kx.size();
    if(a.cols()!=size||n==0||(size!=2*n&&size!=4*n)) throw std::invalid_argument("mirror eigensystem requires 2N or 4N Maxwell operator");
    std::vector<Reflection> reflections;
    if(options.xUm) reflections.push_back(reflection(kx,ky,wavelength,*options.xUm,true,size/n));
    if(options.yUm) reflections.push_back(reflection(kx,ky,wavelength,*options.yUm,false,size/n));
    if(reflections.empty()) return eig(a);
    // T A T^-1 = A. Complex phases account for displaced mirror planes;
    // magnetic entries carry axial, not polar, reflection signs.
    const Real tolerance=Real{512}*std::numeric_limits<Real>::epsilon()*std::max(Real{1},maxAbs(a));
    for(const auto& t:reflections) for(std::size_t r=0;r<size;++r) for(std::size_t c=0;c<size;++c)
        if(std::abs(a(t.map[r],t.map[c])-t.phase[r]*std::conj(t.phase[c])*a(r,c))>tolerance)
            throw std::invalid_argument("requested mirror is not a symmetry of the material Maxwell operator");
    const auto sectors=paritySectors(size,reflections);
    Eigensystem out;out.vectors=Matrix(size,size);std::size_t offset=0;
    for(const auto& columns:sectors) {
        const auto count=columns.size();if(!count) continue;
        Matrix block(count,count);
        for(std::size_t r=0;r<count;++r) for(std::size_t c=0;c<count;++c)
            for(const auto& [i,u]:columns[r]) for(const auto& [j,v]:columns[c]) block(r,c)+=std::conj(u)*a(i,j)*v;
        const auto er=eig(block);
        out.values.insert(out.values.end(),er.values.begin(),er.values.end());
        for(std::size_t c=0;c<count;++c) for(std::size_t r=0;r<count;++r)
            for(const auto& [i,u]:columns[r]) out.vectors(i,offset+c)+=u*er.vectors(r,c);
        offset+=count;
        if(auto stats=computationOptions().statistics) ++stats->symmetryBlocks;
    }
    if(offset!=size) throw std::logic_error("mirror sectors do not span the complete modal space");
    return out;
}

void prepareMirrorPorts(std::vector<LayerModes>& media, const DiagonalOperator& kx,
    const DiagonalOperator& ky, Real wavelength, const SymmetryOptions& options) {
    for (auto& layer : media) layer.mirrorPorts.reset();
    if ((!options.xUm && !options.yUm) || std::any_of(media.begin(),media.end(),
        [](const auto& layer) { return bool(layer.scattering); })) return;
    // At Rayleigh cutoff the parity basis can be singular; use full interface continuity for the stack.
    for (const auto& layer : media) {
        if (std::any_of(layer.uniformBlocks.begin(), layer.uniformBlocks.end(),
            [](const auto& block) { return !block.inverseReliable; })) return;
    }
    const auto size=4*kx.size(), half=size/2;
    std::vector<Reflection> reflections;
    if (options.xUm) reflections.push_back(reflection(kx,ky,wavelength,*options.xUm,true,4));
    if (options.yUm) reflections.push_back(reflection(kx,ky,wavelength,*options.yUm,false,4));
    const auto sectors=paritySectors(size,reflections);
    for (std::size_t layer=0; layer<media.size(); ++layer) {
        auto& modes=media[layer];
        auto ports=std::make_shared<MirrorPortData>();
        ports->sectors.resize(sectors.size());
        const bool exterior=layer==0 || layer+1==media.size();
        const auto n=kx.size();
        const bool uniform=!modes.uniformBlocks.empty();
        if (exterior && !uniform) throw std::invalid_argument("mirror exterior requires a homogeneous modal basis");
        if (exterior) {
            ports->toOriginalDown=Matrix(half,half);
            ports->toOriginalUp=Matrix(half,half);
        }
        std::vector<Real> originalNorm(size), gammaTolerance(size);
        for (std::size_t c=0; c<size; ++c)
            gammaTolerance[c]=4096*std::numeric_limits<Real>::epsilon()*std::max(Real{1},std::abs(modes.gamma[c]));
        for (std::size_t r=0; r<size; ++r) {
            if (uniform) {
                const auto& block=modes.uniformBlocks[r%n].values;
                for (std::size_t j=0; j<4; ++j)
                    originalNorm[j*n+r%n]+=std::norm(block[4*(r/n)+j]);
            } else {
                for (std::size_t c=0; c<size; ++c) originalNorm[c]+=std::norm(modes.W(r,c));
            }
        }
        std::array<std::size_t,2> offsets{0,half};
        for (std::size_t s=0; s<sectors.size(); ++s) {
            const auto& q=sectors[s];
            // Each homogeneous modal column has support on just one harmonic.
            std::vector<ParityColumn> localRows;
            if (uniform) {
                localRows.resize(size);
                for (std::size_t r=0; r<q.size(); ++r)
                    for (const auto& [i,u] : q[r]) localRows[i].emplace_back(r,std::conj(u));
            }
            for (std::size_t direction=0; direction<2; ++direction) {
                std::vector<std::vector<Complex>> columns;
                auto& ids=direction==0 ? ports->sectors[s].downColumns : ports->sectors[s].upColumns;
                for (std::size_t c=direction*half; c<(direction+1)*half; ++c) {
                    std::vector<Complex> v(q.size());
                    if (uniform) {
                        const auto& block=modes.uniformBlocks[c%n].values;
                        for (std::size_t j=0; j<4; ++j)
                            for (const auto& [r,u] : localRows[j*n+c%n]) v[r]+=u*block[4*j+c/n];
                    } else {
                        for (std::size_t r=0; r<q.size(); ++r)
                            for (const auto& [i,u] : q[r]) v[r]+=std::conj(u)*modes.W(i,c);
                    }
                    // Reflections preserve gamma. Orthogonalize only within a
                    // degenerate eigenspace, so propagation remains diagonal.
                    for (int pass=0; pass<2; ++pass) for (std::size_t j=0; j<columns.size(); ++j) {
                        const auto delta=modes.gamma[c]-modes.gamma[ids[j]];
                        if (std::abs(delta.real())>gammaTolerance[c] || std::abs(delta.imag())>gammaTolerance[c] ||
                            std::abs(delta)>gammaTolerance[c]) continue;
                        Complex dot{};
                        for (std::size_t r=0; r<q.size(); ++r) dot+=std::conj(columns[j][r])*v[r];
                        for (std::size_t r=0; r<q.size(); ++r) v[r]-=dot*columns[j][r];
                    }
                    Real norm=0; for (const auto value : v) norm+=std::norm(value);
                    if (norm < originalNorm[c]*Real{1e-18}) continue;
                    const auto length=std::sqrt(norm);
                    for (auto& value : v) value/=length;
                    columns.push_back(std::move(v)); ids.push_back(c);
                }
                Matrix reduced(q.size(),columns.size());
                if (offsets[direction]+columns.size()>(direction+1)*half)
                    throw std::runtime_error("mirror projection produced excess directional modes");
                for (std::size_t c=0; c<columns.size(); ++c) for (std::size_t r=0; r<q.size(); ++r) {
                    reduced(r,c)=columns[c][r];
                    if (!exterior || columns[c][r]==Complex{}) continue;
                    auto& transform=direction==0 ? ports->toOriginalDown : ports->toOriginalUp;
                    const auto col=offsets[direction]+c-direction*half;
                    for (const auto& [i,u] : q[r]) {
                        const auto& inverse=modes.uniformBlocks[i%n].inverse;
                        const auto value=u*columns[c][r];
                        for (std::size_t j=0; j<2; ++j)
                            transform(j*n+i%n,col)+=inverse[4*(2*direction+j)+i/n]*value;
                    }
                }
                offsets[direction]+=columns.size();
                (direction==0 ? ports->sectors[s].down : ports->sectors[s].up)=std::move(reduced);
            }
        }
        if (offsets[0]!=half || offsets[1]!=size)
            throw std::runtime_error("mirror ports do not span the directional modal spaces");
        modes.mirrorPorts=std::move(ports);
    }
}

namespace {
SMatrix parityInterface(const MirrorPortData::Sector& a, const MirrorPortData::Sector& b) {
    const auto rows=a.down.rows(), ad=a.down.cols(), au=a.up.cols();
    const auto bd=b.down.cols(), bu=b.up.cols();
    if (rows!=b.down.rows() || au+bd!=rows) throw std::runtime_error("incompatible mirror port dimensions");
    Matrix lhs(rows,rows), rhs(rows,ad+bu);
    lhs.setBlock(0,0,a.up); lhs.setBlock(0,au,-b.down);
    rhs.setBlock(0,0,-a.down); rhs.setBlock(0,ad,b.up);
    const auto x=rows ? solveLinear(lhs,rhs) : Matrix(0,ad+bu);
    if (auto stats=computationOptions().statistics) {
        ++stats->symmetryInterfaces;
        const auto dimension=std::max({ad,au,bd,bu});
        auto previous=stats->symmetryMaxPort.load();
        while (previous<dimension && !stats->symmetryMaxPort.compare_exchange_weak(previous,dimension)) {}
    }
    return {x.block(0,0,au,ad),x.block(0,ad,au,bu),x.block(au,0,bd,ad),x.block(au,ad,bd,bu)};
}

void appendPhase(SMatrix& s, const MirrorPortData::Sector& port, const LayerModes& layer) {
    const auto& p=propagationPhase(layer);
    const auto phases=[&](const auto& ids) {
        std::vector<Complex> out(ids.size(),Complex{1});
        for (std::size_t j=0; j<ids.size(); ++j) {
            for (std::size_t k=0; k<layer.propagationSubsteps; ++k) out[j]*=p[ids[j]];
            if (!isFinite(out[j])) throw std::overflow_error("mirror propagation exceeds numeric range");
        }
        return out;
    };
    const auto down=phases(port.downColumns), up=phases(port.upColumns);
    for (std::size_t r=0; r<s.S12.rows(); ++r) for (std::size_t c=0; c<up.size(); ++c) s.S12(r,c)*=up[c];
    for (std::size_t r=0; r<down.size(); ++r) for (std::size_t c=0; c<s.S21.cols(); ++c) s.S21(r,c)*=down[r];
    for (std::size_t r=0; r<down.size(); ++r) for (std::size_t c=0; c<up.size(); ++c) s.S22(r,c)*=down[r]*up[c];
}
}

struct MirrorScatteringPlan::Data {
    std::vector<std::vector<SMatrix>> interfaces;
    std::vector<std::shared_ptr<const MirrorPortData>> ports;
    SparseMatrix topOut, bottomOut, topIn, bottomIn;
    explicit Data(const std::vector<LayerModes>& media)
        : topOut(SparseMatrix::fromDense(media.front().mirrorPorts->toOriginalUp)),
          bottomOut(SparseMatrix::fromDense(media.back().mirrorPorts->toOriginalDown)),
          topIn(SparseMatrix::fromDense(inverse(media.front().mirrorPorts->toOriginalDown))),
          bottomIn(SparseMatrix::fromDense(inverse(media.back().mirrorPorts->toOriginalUp))) {
        for (const auto& layer : media) ports.push_back(layer.mirrorPorts);
        interfaces.resize(ports.front()->sectors.size());
        for (std::size_t sector=0; sector<interfaces.size(); ++sector)
            for (std::size_t layer=0; layer+1<ports.size(); ++layer)
                interfaces[sector].push_back(parityInterface(ports[layer]->sectors[sector],ports[layer+1]->sectors[sector]));
    }
};

MirrorScatteringPlan::MirrorScatteringPlan(const std::vector<LayerModes>& media) {
    if (media.size()<2 || std::any_of(media.begin(),media.end(),[](const auto& m) { return !m.mirrorPorts; }))
        throw std::invalid_argument("mirror scattering requires prepared parity ports");
    mData=std::make_shared<Data>(media);
}

TruncatedScattering MirrorScatteringPlan::evaluate(const std::vector<LayerModes>& propagation, Real cutoff) const {
    const auto& data=*mData;
    if (propagation.size()+2!=data.ports.size()) throw std::invalid_argument("mirror propagation count mismatch");
    if (!std::isfinite(cutoff) || cutoff < 0 || cutoff >= 1)
        throw std::invalid_argument("mirror truncation requires 0 <= cutoff < 1");
    const auto n=data.topOut.rows;
    SMatrix result{Matrix(n,n),Matrix(n,n),Matrix(n,n),Matrix(n,n)};
    TruncatedScattering out;
    out.cutoff=cutoff; out.retainedDown.resize(propagation.size()); out.retainedUp.resize(propagation.size());
    std::size_t ti=0,to=0,bi=0,bo=0;
    for (std::size_t sector=0; sector<data.interfaces.size(); ++sector) {
        SMatrix s;
        if (cutoff == 0) {

            s = data.interfaces[sector].front();
            for (std::size_t layer = 0; layer < propagation.size(); ++layer) {
                const auto& port = data.ports[layer + 1]->sectors[sector];
                appendPhase(s, port, propagation[layer]);
                s = cascadeSelectedPorts(s, data.interfaces[sector][layer + 1]);
                out.retainedDown[layer] += port.downColumns.size();
                out.retainedUp[layer] += port.upColumns.size();
            }
        } else {
            std::vector<std::vector<std::size_t>> down(data.ports.size()),up(data.ports.size());
            std::vector<MirrorPortData::Sector> selected(propagation.size());
            for (std::size_t layer=0; layer<data.ports.size(); ++layer) {
                const auto& port=data.ports[layer]->sectors[sector];
                for (bool forward : {true,false}) {
                    const auto& ids=forward ? port.downColumns : port.upColumns;
                    auto& keep=forward ? down[layer] : up[layer];
                    for (std::size_t j=0; j<ids.size(); ++j) {
                        const bool interior=layer>0 && layer+1<data.ports.size();
                        if (interior && cutoff>0 && std::pow(std::abs(propagation[layer-1].phase[ids[j]]),
                            Real(propagation[layer-1].propagationSubsteps))<cutoff) continue;
                        keep.push_back(j);
                        if (interior) (forward ? selected[layer-1].downColumns : selected[layer-1].upColumns).push_back(ids[j]);
                    }
                }
                if (layer>0 && layer+1<data.ports.size()) {
                    out.retainedDown[layer-1]+=down[layer].size(); out.retainedUp[layer-1]+=up[layer].size();
                }
            }
            const auto interface=[&](std::size_t layer) {
                return selectScatteringPorts(data.interfaces[sector][layer],down[layer],up[layer+1],up[layer],down[layer+1]);
            };
            s=interface(0);
            for (std::size_t layer=0; layer<propagation.size(); ++layer) {
                appendPhase(s,selected[layer],propagation[layer]);
                s=cascadeSelectedPorts(s,interface(layer+1));
            }
        }
        result.S11.setBlock(to,ti,s.S11); result.S12.setBlock(to,bi,s.S12);
        result.S21.setBlock(bo,ti,s.S21); result.S22.setBlock(bo,bi,s.S22);
        ti+=s.S11.cols(); to+=s.S11.rows(); bi+=s.S22.cols(); bo+=s.S22.rows();
    }
    if (auto stats = computationOptions().statistics)
        stats->symmetryCascades += data.interfaces.size() * propagation.size();
    const auto restore=[](const SparseMatrix& left,const Matrix& s,const SparseMatrix& right) {
        return left.multiply(right.leftMultiply(s));
    };
    out.scattering={restore(data.topOut,result.S11,data.topIn),restore(data.topOut,result.S12,data.bottomIn),
            restore(data.bottomOut,result.S21,data.topIn),restore(data.bottomOut,result.S22,data.bottomIn)};
    return out;
}

}
