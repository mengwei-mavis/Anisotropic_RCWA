#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>

#include "rcwa/prepared.hpp"

namespace rcwaPy {

// Frozen solver and its Python metadata form one immutable snapshot.
class PreparedSimulation {
public:
    PreparedSimulation(rcwa::PreparedStackSolver solver,
        std::vector<std::string> layerNames, rcwa::Polarization polarization,
        rcwa::PlaneWaveExcitation excitation);

    [[nodiscard]] const rcwa::PreparedStackSolver& solver() const noexcept { return mSolver; }
    [[nodiscard]] const std::vector<std::string>& layerNames() const noexcept { return mLayerNames; }
    [[nodiscard]] rcwa::Polarization polarization() const noexcept { return mPolarization; }
    [[nodiscard]] const rcwa::PlaneWaveExcitation& excitation() const noexcept { return mExcitation; }

    void save(const std::filesystem::path& path) const;
    [[nodiscard]] static PreparedSimulation load(const std::filesystem::path& path);

private:
    rcwa::PreparedStackSolver mSolver;
    std::vector<std::string> mLayerNames;
    rcwa::Polarization mPolarization;
    rcwa::PlaneWaveExcitation mExcitation;
};

void bindPreparedStack(pybind11::module_& module);

} // namespace rcwaPy
