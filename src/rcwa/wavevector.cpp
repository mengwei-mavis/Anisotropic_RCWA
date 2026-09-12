#include "rcwa/wavevector.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace rcwa {

Complex outgoingSqrt(Complex qSquared) {
    if (!isFinite(qSquared)) {
        throw std::invalid_argument(
            std::string("longitudinal wave-number square must be finite"));
    }
    Complex q = std::sqrt(qSquared);
    // RETICOLO's retsqrt(x, 0) uses the outgoing Petit cut: attenuation
    // (Im(q) > 0) has priority, and only the exactly lossless branch is
    // oriented toward +Re(q).  Do not introduce a tolerance here; an
    // infinitesimal material loss must select the same side of the cut.
    if (std::imag(q) < Real{0.0} ||
        (std::imag(q) == Real{0.0} && std::real(q) < Real{0.0})) {
        q = -q;
    }
    return q;
}

} // namespace rcwa
