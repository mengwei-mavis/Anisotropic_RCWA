#include "rcwa_simulation.hpp"

#include <pybind11/pybind11.h>

PYBIND11_MODULE(rcwa_cpp, m) {
    m.doc() = "S4-style Python bindings for the RCWA C++ backend";
    bind_rcwa_cpp(m);
}
