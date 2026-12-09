#include "rcwaSparse.hpp"
#include "rcwa/sparse.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

namespace py=pybind11;
namespace {
using Array=py::array_t<rcwa::Complex,py::array::c_style|py::array::forcecast>;
rcwa::Matrix matrix(const Array& a) {
    if(a.ndim()!=2) throw std::invalid_argument("matrix must be two-dimensional");
    const auto rows=static_cast<std::size_t>(a.shape(0)),cols=static_cast<std::size_t>(a.shape(1));
    return rcwa::Matrix(rows,cols,std::vector<rcwa::Complex>(a.data(),a.data()+a.size()));
}
py::array_t<rcwa::Complex> array(const rcwa::Matrix& a) {
    py::array_t<rcwa::Complex> out({static_cast<py::ssize_t>(a.rows()),static_cast<py::ssize_t>(a.cols())});
    std::copy(a.data().begin(),a.data().end(),out.mutable_data());return out;
}
}
void bindRcwaSparse(py::module_& m) {
    py::class_<rcwa::SparseMatrix>(m,"SparseMatrix")
        .def(py::init<std::size_t,std::size_t,std::vector<int>,std::vector<int>,std::vector<rcwa::Complex>>(),
            py::arg("Rows"),py::arg("Columns"),py::arg("RowPointers"),py::arg("ColumnIndices"),py::arg("Values"))
        .def_static("fromDense",[](const Array& a){return rcwa::SparseMatrix::fromDense(matrix(a));},py::arg("Matrix"))
        .def_property_readonly("shape",[](const rcwa::SparseMatrix& a){return py::make_tuple(a.rows,a.columns);})
        .def_property_readonly("nnz",[](const rcwa::SparseMatrix& a){return a.values.size();})
        .def("toDense",[](const rcwa::SparseMatrix& a){return array(a.dense());})
        .def("multiply",[](const rcwa::SparseMatrix& a,const Array& b){
            auto rhs=matrix(b);rcwa::Matrix out;
            {py::gil_scoped_release release;out=a.multiply(rhs);}return array(out);
        },py::arg("RHS"))
        .def("solve",[](const rcwa::SparseMatrix& a,const Array& b){
            auto rhs=matrix(b);rcwa::Matrix out;
            {py::gil_scoped_release release;out=a.solve(rhs);}return array(out);
        },py::arg("RHS"))
        .def("eigenpairs",[](const rcwa::SparseMatrix& a,rcwa::Complex shift,int count,int subspace,
                            rcwa::Real tolerance,int iterations){
            rcwa::Eigensystem out;
            {py::gil_scoped_release release;out=a.eigenpairs(shift,count,subspace,tolerance,iterations);}
            py::array_t<rcwa::Complex> values(out.values.size());
            std::copy(out.values.begin(),out.values.end(),values.mutable_data());
            return py::make_tuple(values,array(out.vectors));
        },py::arg("Shift"),py::arg("Count"),py::arg("Subspace")=0,
          py::arg("Tolerance")=1e-10,py::arg("MaxIterations")=100);
}
