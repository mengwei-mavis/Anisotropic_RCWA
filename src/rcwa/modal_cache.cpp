#include "rcwa/modal_cache.hpp"
#include "rcwa/computation.hpp"
#include "rcwa_cache_build_id.hpp"
#include <chrono>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <span>
#include <string_view>
#include <type_traits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace rcwa {
namespace {
using Bytes = std::vector<char>;
constexpr std::uint64_t cacheMagic = UINT64_C(0x524357414d4f4433);

std::span<const char> complexBytes(std::span<const Complex> values) {
    // std::complex stores adjacent real/imaginary scalars. The format is
    // build-local; precision and byte order are part of the exact input key.
    static_assert(std::is_trivially_copyable_v<Complex>);
    static_assert(sizeof(Complex) == 2 * sizeof(Real));
    return {reinterpret_cast<const char*>(values.data()),values.size_bytes()};
}
void putComplexValues(Bytes& bytes, std::span<const Complex> values) {
    if (values.empty()) return;
    const auto block=complexBytes(values);
    bytes.insert(bytes.end(),block.begin(),block.end());
}
template <class T> void put(Bytes& bytes, T value) {
    static_assert(std::is_arithmetic_v<T>);
    const auto* p = reinterpret_cast<const char*>(&value);
    bytes.insert(bytes.end(), p, p + sizeof(T));
}
void put(Bytes& b, Complex z) {
    put(b, z.real());
    put(b, z.imag());
}
void put(Bytes& b, const std::vector<Complex>& v) {
    put(b, std::uint64_t(v.size()));
    putComplexValues(b, v);
}
void putMatrixShape(Bytes& b, const Matrix& a) {
    put(b, std::uint64_t(a.rows()));
    put(b, std::uint64_t(a.cols()));
    put(b, std::uint64_t(a.size()));
}
void put(Bytes& b, const Matrix& a) {
    putMatrixShape(b,a);
    putComplexValues(b,a.data());
}
std::uint64_t checksum(std::span<const char> bytes, std::uint64_t hash = UINT64_C(14695981039346656037)) {
    for (unsigned char c : bytes) {
        hash ^= c;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}
struct Reader {
    const Bytes& bytes;
    std::size_t offset{};
    template <class T> T get() {
        if (bytes.size() - offset < sizeof(T)) throw std::runtime_error("truncated modal cache");
        T value;
        std::memcpy(&value, bytes.data() + offset, sizeof(T));
        offset += sizeof(T);
        return value;
    }
    bool flag() {
        auto v = get<std::uint8_t>();
        if (v > 1) throw std::runtime_error("invalid cache flag");
        return v != 0;
    }
    void complexValues(std::span<Complex> values) {
        if (values.size_bytes() > bytes.size() - offset)
            throw std::runtime_error("truncated modal cache");
        if (!values.empty()) std::memcpy(values.data(), bytes.data() + offset, values.size_bytes());
        offset += values.size_bytes();
        for (const auto z : values)
            if (!isFinite(z)) throw std::runtime_error("nonfinite modal cache");
    }
    std::vector<Complex> vector(std::size_t expected) {
        const auto size = get<std::uint64_t>();
        if (size != expected || size > (bytes.size() - offset) / (2 * sizeof(Real)))
            throw std::runtime_error("invalid modal vector size");
        std::vector<Complex> out(size);
        complexValues(out);
        return out;
    }
    Matrix matrix(std::size_t rows, std::size_t cols) {
        const auto r = get<std::uint64_t>(), c = get<std::uint64_t>();
        if (r != rows || c != cols) throw std::runtime_error("invalid modal matrix size");
        return Matrix(rows, cols, vector(rows * cols));
    }
};
void rejected() {
    if (auto s = computationOptions().statistics) ++s->cacheRejected;
}
}
ModalCache::ModalCache(const TensorFourierMatrices* t, const Tensor3* eps, const Tensor3* mu,
                       const DiagonalOperator& kx, const DiagonalOperator& ky, Real wavelength,
                       Real thickness)
    : harmonics(kx.size()), wavelengthUm(wavelength), thicknessUm(thickness) {
    const auto& options = computationOptions();
    if (options.cacheDirectory.empty()) return;
    if (harmonics == 0 || ky.size() != harmonics)
        throw std::invalid_argument("modal cache requires equal nonempty wavevectors");
    requirePositive(wavelength, "wavelength");
    if (!std::isfinite(thickness) || thickness < 0)
        throw std::invalid_argument("layer thickness must be finite and non-negative");
    // A rebuild intentionally invalidates previous entries, including changes
    // in compiler/backend/algorithm. Cache files are not an interchange format.
    constexpr std::string_view version = "rcwa-modal-v3:" RCWA_CACHE_BUILD_ID;
    key.insert(key.end(), version.begin(), version.end());
    put(key, std::uint32_t(0x01020304));
    put(key, std::uint32_t(sizeof(Real)));
    put(key, wavelength);
    put(key, std::uint64_t(harmonics));
    for (std::size_t i = 0; i < harmonics; ++i) {
        put(key, kx[i]);
        put(key, ky[i]);
    }
    put(key, std::uint8_t(options.symmetry.automatic));
    put(key, std::uint8_t(options.sparseProducts));
    for (auto plane : {options.symmetry.xUm, options.symmetry.yUm}) {
        put(key, std::uint8_t(plane.has_value()));
        if (plane) put(key, *plane);
    }
    put(key, std::uint8_t(t != nullptr));
    if (t) {
        // Deduplicate tensor blocks by exact comparison; small Fourier coefficients must survive unchanged.
        std::array<const Matrix*, 38> unique{};
        std::size_t uniqueCount = 0;
        const auto inputMatrix = [&](const Matrix& a) {
            for (std::size_t i = 0; i < uniqueCount; ++i) {
                const auto& b = *unique[i];
                if (a.rows() == b.rows() && a.cols() == b.cols() &&
                    (a.empty() || std::memcmp(a.data().data(), b.data().data(),
                                              a.size() * sizeof(Complex)) == 0)) {
                    put(key, std::uint32_t(i));
                    return;
                }
            }
            put(key, std::uint32_t(uniqueCount));
            put(key, a);
            unique[uniqueCount++] = &a;
        };
        for (const auto* blocks : {&t->eps, &t->mu, &t->liEpsQ, &t->liMuQ})
            for (const auto& row : *blocks)
                for (const auto& a : row) inputMatrix(a);
        inputMatrix(t->liEpsQZzInverse);
        inputMatrix(t->liMuQZzInverse);
        const auto& m = t->metadata;
        for (bool f :
             {m.valid, m.factorizationComplete, m.scalarEpsilonBlocks, m.commonScalarMuIdentity,
              m.diagonalEpsilonBlocks, m.sequentialLiFactorization2d, m.analyticDirectConvolution,
              m.factorizationUsesSampledGeometry, m.requiresJointConvergence,
              m.lanczosSmoothingApplied})
            put(key, std::uint8_t(f));
        put(key, std::uint64_t(m.harmonicCount));
        put(key, m.commonScalarMu);
        put(key, int(m.formulation));
        put(key, int(m.liOrder));
        put(key, std::uint8_t(m.liOperatorOrders.has_value()));
        if (m.liOperatorOrders)
            for (auto order : *m.liOperatorOrders) put(key, int(order));
        put(key, int(m.tensorFactorizationApplicability));
        put(key, m.formulationResolution);
    } else {
        if (!eps || !mu) throw std::logic_error("missing cache material input");
        for (const auto* tensor : {eps, mu})
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) put(key, (*tensor)(r, c));
    }
    std::ostringstream name;
    name << std::hex << checksum(key) << ".rcwamodes";
    path = options.cacheDirectory / name.str();
}
std::optional<LayerModes> ModalCache::load() const {
    if (path.empty()) return std::nullopt;
    auto stats = computationOptions().statistics;
    LayerModes out;
    try {
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        if (ec) {
            if (ec != std::errc::no_such_file_or_directory) rejected();
            if (stats) ++stats->cacheMisses;
            return std::nullopt;
        }
        const std::size_t n = 4 * harmonics;
        const auto maxSize =
            key.size() + 256 + (n * n + n + 32 * harmonics) * sizeof(Complex) + harmonics;
        if (size > maxSize || size < 24) throw std::runtime_error("invalid cache size");
        Bytes file(static_cast<std::size_t>(size));
        std::ifstream input(path, std::ios::binary);
        if (!input.read(file.data(), static_cast<std::streamsize>(size)))
            throw std::runtime_error("cache read failed");
        Reader reader{file};
        if (reader.get<std::uint64_t>() != cacheMagic)
            throw std::runtime_error("invalid cache header");
        if (reader.get<std::uint64_t>() != key.size() || key.size() > file.size() - reader.offset)
            throw std::runtime_error("cache input size mismatch");
        if (std::memcmp(file.data() + reader.offset, key.data(), key.size()) != 0)
            throw std::runtime_error("cache input mismatch");
        reader.offset += key.size();
        const auto expectedChecksum = reader.get<std::uint64_t>();
        const std::span<const char> payload(file.data() + reader.offset,
                                            file.size() - reader.offset);
        if (checksum(payload) != expectedChecksum)
            throw std::runtime_error("cache checksum mismatch");
        Reader p{file, reader.offset};
        const bool uniform = p.flag();
        out.kind = uniform ? LayerComputationKind::UniformTmm : LayerComputationKind::PatternedRcwa;
        out.usesAnalyticScalarBasis = p.flag();
        out.usedYMirrorSymmetrySplit = p.flag();
        out.gamma = p.vector(n);
        out.W = p.matrix(uniform ? 0 : n, uniform ? 0 : n);
        if (uniform) {
            out.uniformBlocks.resize(harmonics);
            for (auto& b : out.uniformBlocks) {
                p.complexValues(b.values);
                p.complexValues(b.inverse);
                b.inverseReliable = p.flag();
            }
        }
        if (p.offset != file.size()) throw std::runtime_error("trailing cache data");
    } catch (const std::exception&) {
        rejected();
        if (stats) ++stats->cacheMisses;
        return std::nullopt;
    }
    // Thickness belongs to propagation, not to the eigenbasis. Reuse the
    // same bounded-exponential/substep algorithm as an uncached layer solve.
    updateLayerPropagation(out, thicknessUm, wavelengthUm);
    if (stats) ++stats->cacheHits;
    return out;
}
void ModalCache::save(const LayerModes& modes) const {
    if (path.empty() || computationOptions().cacheReadOnly || modes.conductor || modes.scattering ||
        modes.kind == LayerComputationKind::Conductor)
        return;
    std::filesystem::path temporary;
    try {
        // Checksum and write the same three spans without copying the dense basis.
        Bytes prefix, blocks;
        prefix.reserve(3 + 4 * sizeof(std::uint64_t) + modes.gamma.size() * sizeof(Complex));
        blocks.reserve(modes.uniformBlocks.size() * (32 * sizeof(Complex) + 1));
        put(prefix, std::uint8_t(modes.kind == LayerComputationKind::UniformTmm));
        put(prefix, std::uint8_t(modes.usesAnalyticScalarBasis));
        put(prefix, std::uint8_t(modes.usedYMirrorSymmetrySplit));
        put(prefix, modes.gamma);
        putMatrixShape(prefix, modes.W);
        for (const auto& b : modes.uniformBlocks) {
            putComplexValues(blocks, b.values);
            putComplexValues(blocks, b.inverse);
            put(blocks, std::uint8_t(b.inverseReliable));
        }
        const std::array<std::span<const char>,3> payload{prefix,complexBytes(modes.W.data()),blocks};
        Bytes header;
        put(header, cacheMagic);
        put(header, std::uint64_t(key.size()));
        std::filesystem::create_directories(path.parent_path());
        static std::atomic<std::uint64_t> sequence{};
#ifdef _WIN32
        const auto pid = GetCurrentProcessId();
#else
        const auto pid = getpid();
#endif
        temporary = path;
        temporary += ".tmp-" + std::to_string(pid) + "-" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                     "-" + std::to_string(sequence++);
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        for (const auto* part : std::array<const Bytes*, 2>{&header, &key})
            output.write(part->data(), static_cast<std::streamsize>(part->size()));
        auto digest = checksum(payload.front());
        for (std::size_t i=1; i<payload.size(); ++i) digest=checksum(payload[i],digest);
        output.write(reinterpret_cast<const char*>(&digest), sizeof(digest));
        for (auto part : payload)
            if (!part.empty()) output.write(part.data(),static_cast<std::streamsize>(part.size()));
        output.close();
        if (!output) throw std::runtime_error("cache write failed");
#ifdef _WIN32
        {
            // Serialize Windows publication because replacement handles can exclude each other.
            static std::mutex publicationMutex;
            const std::lock_guard lock(publicationMutex);
            if (!MoveFileExW(temporary.c_str(), path.c_str(),
                             MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
                throw std::runtime_error("cache publication failed");
        }
#else
        std::filesystem::rename(temporary, path);
#endif
        if (auto s = computationOptions().statistics) ++s->cacheWrites;
    } catch (const std::exception&) {
        rejected();
        if (!temporary.empty()) {
            std::error_code ec;
            std::filesystem::remove(temporary, ec);
        }
    }
}
}
