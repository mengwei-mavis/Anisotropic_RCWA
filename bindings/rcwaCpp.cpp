#include "rcwaSimulation.hpp"
#include "rcwaPwem.hpp"

#include <pybind11/pybind11.h>

PYBIND11_MODULE(rcwa_cpp, m) {
    m.doc() = "Python bindings for the sRCWA C++ backend";
    bindRcwaCpp(m);
    bindRcwaPwem(m);
}
