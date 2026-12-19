#pragma once
#include <pybind11/pybind11.h>
namespace rcwa { struct ReciprocalPath; }
namespace rcwaPy {
pybind11::tuple pathArrays(const rcwa::ReciprocalPath& path);
}
void bindRcwaModes(pybind11::module_& module);
