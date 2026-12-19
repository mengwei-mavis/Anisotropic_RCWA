#include "rcwa/sparse.hpp"
#include "rcwa/computation.hpp"
#include <algorithm>
#include <climits>
#include <numeric>
#include <mkl_pardiso.h>
#include <mkl_spblas.h>

namespace rcwa {
namespace {
using MklComplex=MKL_Complex16;
// MKL sparse backend computes in double even in a float build; conversion is
// explicit so neither std::complex ABI nor precision layout is assumed.
std::vector<MklComplex> mklValues(const std::vector<Complex>& values) {
    std::vector<MklComplex> out;out.reserve(values.size());
    for (auto z : values) {
        out.push_back({double(z.real()), double(z.imag())});
    }
    return out;
}
class Factorization {
    void* handle[64]{};
    MKL_INT parameters[64]{},n{},type=13,maxfct=1,mnum=1,verbosity=0;
    std::vector<MKL_INT> ia,ja;
    std::vector<MklComplex> a;
    void run(MKL_INT phase,MKL_INT nrhs,void* rhs,void* x) {
        MKL_INT error=0,dummy=0;
        pardiso(handle,&maxfct,&mnum,&type,&phase,&n,a.data(),ia.data(),ja.data(),&dummy,
            &nrhs,parameters,&verbosity,rhs,x,&error);
        if(error) throw std::runtime_error("MKL PARDISO failed with code "+std::to_string(error));
    }
public:
    explicit Factorization(const SparseMatrix& matrix):n(static_cast<MKL_INT>(matrix.rows)),
        ia(matrix.pointers.begin(),matrix.pointers.end()),ja(matrix.indices.begin(),matrix.indices.end()),a(mklValues(matrix.values)) {
        if(matrix.rows!=matrix.columns||!n) throw std::invalid_argument("sparse solve requires a nonempty square matrix");
        pardisoinit(handle,&type,parameters);
        parameters[34]=1;parameters[27]=0;parameters[7]=2;
        try {run(12,1,nullptr,nullptr);} catch(...) {release();throw;}
    }
    void release() noexcept {
        MKL_INT phase=-1,error=0,dummy=0,nrhs=1;
        pardiso(handle,&maxfct,&mnum,&type,&phase,&n,a.data(),ia.data(),ja.data(),&dummy,
            &nrhs,parameters,&verbosity,nullptr,nullptr,&error);
    }
    ~Factorization(){release();}
    Matrix solve(const Matrix& b) {
        if(b.rows()!=static_cast<std::size_t>(n)) throw std::invalid_argument("sparse solve RHS row mismatch");
        Matrix result(b.rows(),b.cols());if(!b.cols()) return result;
        for (auto z : b.data()) if (!isFinite(z)) throw std::invalid_argument("sparse solve requires finite RHS");
        if(b.cols()>static_cast<std::size_t>(std::numeric_limits<MKL_INT>::max())) throw std::invalid_argument("too many right-hand sides");
        std::vector<MklComplex> rhs(b.size()),x(b.size());
        for(std::size_t i=0;i<b.rows();++i) for(std::size_t j=0;j<b.cols();++j)
            rhs[j*b.rows()+i]={double(b(i,j).real()),double(b(i,j).imag())};
        run(33,static_cast<MKL_INT>(b.cols()),rhs.data(),x.data());
        for(std::size_t i=0;i<b.rows();++i) for(std::size_t j=0;j<b.cols();++j) {
            const auto z=x[j*b.rows()+i];result(i,j)=Complex{Real(z.real),Real(z.imag)};
            if(!isFinite(result(i,j))) throw std::runtime_error("sparse solve produced nonfinite values");
        }
        return result;
    }
};
void orthonormalize(Matrix& q) {
    for(std::size_t c=0;c<q.cols();++c) {
        Real scale=0;
        for(std::size_t r=0;r<q.rows();++r) scale=std::max(scale,std::abs(q(r,c)));
        if(!(scale>0) || !std::isfinite(scale)) throw std::runtime_error("invalid sparse eigensolver subspace");
        for(std::size_t r=0;r<q.rows();++r) q(r,c)/=scale;
        for(int pass=0;pass<2;++pass) for(std::size_t previous=0;previous<c;++previous) {
            Complex inner{};for(std::size_t r=0;r<q.rows();++r) inner+=std::conj(q(r,previous))*q(r,c);
            for(std::size_t r=0;r<q.rows();++r) q(r,c)-=inner*q(r,previous);
        }
        Real norm=0;for(std::size_t r=0;r<q.rows();++r) norm+=std::norm(q(r,c));
        if(norm<1e-28) throw std::runtime_error("sparse eigensolver subspace lost rank; change shift/subspace");
        const Real length = std::sqrt(norm);
        for(std::size_t r=0;r<q.rows();++r) q(r,c)/=length;
    }
}
}
SparseMatrix::SparseMatrix(std::size_t r,std::size_t c,std::vector<int> p,std::vector<int> j,std::vector<Complex> v):
    rows(r),columns(c),pointers(std::move(p)),indices(std::move(j)),values(std::move(v)) {
    if(rows>INT_MAX||columns>INT_MAX||values.size()>INT_MAX||pointers.size()!=rows+1||
       pointers.front()!=0||pointers.back()!=static_cast<int>(values.size())||indices.size()!=values.size())
        throw std::invalid_argument("invalid CSR dimensions or row pointers");
    for(std::size_t i=0;i<rows;++i) {
        if(pointers[i]<0||pointers[i]>pointers[i+1]||pointers[i+1]>static_cast<int>(values.size())) throw std::invalid_argument("invalid CSR row bounds");
        int last=-1;
        for(int k=pointers[i];k<pointers[i+1];++k) {
            if(indices[k]<=last||indices[k]>=static_cast<int>(columns)||!isFinite(values[k]))
                throw std::invalid_argument("CSR columns must be sorted and unique; entries must be finite");
            last=indices[k];
        }
    }
}
namespace {
SparseMatrix denseToCsr(const Matrix& a, std::size_t knownNonzeros) {
    if (a.rows()>INT_MAX || a.cols()>INT_MAX || a.size()>INT_MAX)
        throw std::invalid_argument("matrix exceeds CSR integer range");
    std::vector<int> pointers(a.rows()+1), indices;
    std::vector<Complex> values;
    indices.reserve(knownNonzeros);
    values.reserve(knownNonzeros);
    for (std::size_t r=0; r<a.rows(); ++r) {
        for (std::size_t c=0; c<a.cols(); ++c) {
            const Complex value = a(r,c);
            if (value == Complex{}) continue;
            indices.push_back(static_cast<int>(c));
            values.push_back(value);
        }
        pointers[r+1] = static_cast<int>(indices.size());
    }
    return SparseMatrix(a.rows(),a.cols(),std::move(pointers),std::move(indices),std::move(values));
}
}

SparseMatrix SparseMatrix::fromDense(const Matrix& a) {
    return denseToCsr(a, 0);
}
Matrix SparseMatrix::dense() const {
    Matrix a(rows,columns);for(std::size_t i=0;i<rows;++i) for(int k=pointers[i];k<pointers[i+1];++k) a(i,indices[k])=values[k];return a;
}
namespace {
Matrix sparseProduct(const SparseMatrix& sparse, const Matrix& dense, bool sparseOnRight) {
    if (sparseOnRight ? dense.cols() != sparse.rows : sparse.columns != dense.rows())
        throw std::invalid_argument("CSR multiply dimensions mismatch");
    Matrix out(sparseOnRight ? dense.rows() : sparse.rows,
               sparseOnRight ? sparse.columns : dense.cols());
    if (sparse.values.empty() || dense.empty()) return out;
    const auto vectors = sparseOnRight ? dense.rows() : dense.cols();
    if (vectors > INT_MAX) throw std::invalid_argument("CSR product exceeds MKL integer range");
    auto a = mklValues(sparse.values), rhs = mklValues(dense.data());
    std::vector<MklComplex> result(out.size());
    std::vector<MKL_INT> ia(sparse.pointers.begin(), sparse.pointers.end());
    std::vector<MKL_INT> ja(sparse.indices.begin(), sparse.indices.end());
    sparse_matrix_t handle=nullptr;
    auto status=mkl_sparse_z_create_csr(&handle,SPARSE_INDEX_BASE_ZERO,static_cast<MKL_INT>(sparse.rows),static_cast<MKL_INT>(sparse.columns),
        ia.data(),ia.data()+1,ja.data(),a.data());
    if(status!=SPARSE_STATUS_SUCCESS) throw std::runtime_error("MKL CSR creation failed");
    matrix_descr description{};description.type=SPARSE_MATRIX_TYPE_GENERAL;
    // Row-major B is also column-major B^T. For B*A, compute A^T*B^T
    // directly into column-major (B*A)^T, which already has the output layout.
    status=mkl_sparse_z_mm(sparseOnRight ? SPARSE_OPERATION_TRANSPOSE : SPARSE_OPERATION_NON_TRANSPOSE,
        {1,0},handle,description,sparseOnRight ? SPARSE_LAYOUT_COLUMN_MAJOR : SPARSE_LAYOUT_ROW_MAJOR,
        rhs.data(),static_cast<MKL_INT>(vectors),static_cast<MKL_INT>(dense.cols()),
        {0,0},result.data(),static_cast<MKL_INT>(out.cols()));
    mkl_sparse_destroy(handle);
    if(status!=SPARSE_STATUS_SUCCESS) throw std::runtime_error("MKL CSR multiplication failed");
    for(std::size_t i=0;i<result.size();++i) out.data()[i]={Real(result[i].real),Real(result[i].imag)};
    return out;
}
}

Matrix SparseMatrix::multiply(const Matrix& rhs) const {
    return sparseProduct(*this, rhs, false);
}

Matrix SparseMatrix::leftMultiply(const Matrix& lhs) const {
    return sparseProduct(*this, lhs, true);
}
Matrix SparseMatrix::solve(const Matrix& b) const {
    Matrix x=Factorization(*this).solve(b);
    const auto ax=multiply(x);
    Real normA=0;
    for(std::size_t r=0;r<rows;++r) {
        Real sum=0;for(int k=pointers[r];k<pointers[r+1];++k) sum+=std::abs(values[k]);
        normA=std::max(normA,sum);
    }
    for(std::size_t c=0;c<b.cols();++c) {
        Real normX=0,normB=0,residual=0;
        for(std::size_t r=0;r<rows;++r) {
            normX=std::max(normX,std::abs(x(r,c)));normB=std::max(normB,std::abs(b(r,c)));
            residual=std::max(residual,std::abs(ax(r,c)-b(r,c)));
        }
        if(!std::isfinite(residual) || residual>2048*std::numeric_limits<Real>::epsilon()*(normA*normX+normB))
            throw std::runtime_error("sparse solve failed backward residual check");
    }
    return x;
}

Eigensystem SparseMatrix::eigenpairs(Complex shift,int count,int subspace,Real tolerance,int maxIterations) const {
    if(rows!=columns||!rows||count<1||count>static_cast<int>(rows)||!isFinite(shift)||
        !(tolerance>0)||!std::isfinite(tolerance)||maxIterations<1)
        throw std::invalid_argument("invalid sparse eigenpair request");
    if(!subspace) subspace=static_cast<int>(std::min<std::size_t>(rows,std::max<std::size_t>(2*std::size_t(count)+8,20)));
    if(subspace<count||subspace>static_cast<int>(rows)) throw std::invalid_argument("subspace must lie between Count and matrix size");
    // A-shift*I, inserting absent diagonal elements without densification.
    std::vector<int> p{0},j;std::vector<Complex> v;
    for(std::size_t r=0;r<rows;++r) {
        bool diagonal=false;
        for(int k=pointers[r];k<pointers[r+1];++k) {
            if(!diagonal&&indices[k]>static_cast<int>(r)) {j.push_back(static_cast<int>(r));v.push_back(-shift);diagonal=true;}
            j.push_back(indices[k]);v.push_back(values[k]-(indices[k]==static_cast<int>(r)?shift:Complex{}));
            if(indices[k]==static_cast<int>(r)) diagonal=true;
        }
        if(!diagonal) {j.push_back(static_cast<int>(r));v.push_back(-shift);}
        p.push_back(static_cast<int>(j.size()));
    }
    const SparseMatrix shifted(rows,columns,std::move(p),std::move(j),std::move(v));
    Factorization factor(shifted);
    Matrix q(rows,subspace);
    for(std::size_t r=0;r<rows;++r) for(int c=0;c<subspace;++c)
        q(r,c)={std::sin(Real((r+1)*(c+3))*Real{1.4142135623730951}),std::cos(Real((r+2)*(c+1))*Real{1.7320508075688772})};
    orthonormalize(q);
    Real normA=0;
    for(std::size_t r=0;r<rows;++r) {Real sum=0;for(int k=pointers[r];k<pointers[r+1];++k) sum+=std::abs(values[k]);normA=std::max(normA,sum);}
    for(int iteration=0;iteration<maxIterations;++iteration) {
        q=factor.solve(q);orthonormalize(q);
        const Matrix aq=multiply(q);Matrix projected(subspace,subspace);
        for(int i=0;i<subspace;++i) for(int k=0;k<subspace;++k) for(std::size_t r=0;r<rows;++r)
            projected(i,k)+=std::conj(q(r,i))*aq(r,k);
        const auto er=eig(projected);std::vector<std::size_t> order(subspace);std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](auto i,auto k){return std::abs(er.values[i]-shift)<std::abs(er.values[k]-shift);});
        Eigensystem out;out.vectors=Matrix(rows,count);Matrix coefficients(subspace,count);
        for(int c=0;c<count;++c) {out.values.push_back(er.values[order[c]]);for(int r=0;r<subspace;++r) coefficients(r,c)=er.vectors(r,order[c]);}
        out.vectors=rcwa::multiply(q,coefficients);const auto av=rcwa::multiply(aq,coefficients);
        bool converged=true;
        for(int c=0;c<count;++c) {
            Real norm=0,residual=0;for(std::size_t r=0;r<rows;++r) {norm+=std::norm(out.vectors(r,c));residual+=std::norm(av(r,c)-out.values[c]*out.vectors(r,c));}
            if(!std::isfinite(norm)||!std::isfinite(residual)||!isFinite(out.values[c])||!(norm>0)||
                std::sqrt(residual)>tolerance*(normA+std::abs(out.values[c]))*std::sqrt(norm)) converged=false;
        }
        if(converged) return out;
    }
    throw std::runtime_error("sparse eigenpairs did not converge to requested residual; increase Subspace/MaxIterations or change Shift");
}
std::optional<Matrix> trySparseMultiply(const Matrix& a,const Matrix& b) {
    if(a.rows()<64||a.cols()<64||b.cols()<16) return std::nullopt;
    const auto limit=a.size()/8;std::size_t nonzero=0;
    for(auto z:a.data()) if(z!=Complex{}&&++nonzero>limit) return std::nullopt;
    if(auto stats=computationOptions().statistics) ++stats->sparseProducts;
    return denseToCsr(a,nonzero).multiply(b);
}
}
