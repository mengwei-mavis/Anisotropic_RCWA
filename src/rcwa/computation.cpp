#include "rcwa/computation.hpp"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace rcwa {

void validateWorkspaceMemoryOptions(
    const ScatteringMemoryOptions& options,
    std::string_view context) {
    if ((options.budgetBytes && options.budgetBytes < minimumWorkspaceBudgetBytes) ||
        !options.blockSize) {
        throw std::invalid_argument(
            std::string(context) +
            " workspace budget must be zero or >=4096; block size must be positive");
    }
}

void validateComputationOptions(const ComputationOptions& options) {
    if (options.symmetry.xUm) requireFinite(*options.symmetry.xUm, "x mirror");
    if (options.symmetry.yUm) requireFinite(*options.symmetry.yUm, "y mirror");
    validateWorkspaceMemoryOptions(options.scatteringMemory, "scattering");
    validateWorkspaceMemoryOptions(options.fieldMemory, "field");
}
namespace {
const ComputationOptions defaults;
thread_local const ComputationOptions *current = &defaults;
} // namespace
const ComputationOptions &computationOptions() {
    return *current;
}
ComputationScope::ComputationScope(const ComputationOptions &options) : previous(current) {
    current = &options;
}
ComputationScope::~ComputationScope() {
    current = previous;
}

struct DiskState {
    std::filesystem::path directory;
    bool closed{};
    std::size_t counter{};
    ~DiskState() {
        if (!closed) {
            std::error_code ignored;
            std::filesystem::remove_all(directory, ignored);
        }
    }
};
void DiskMatrix::check(std::size_t r, std::size_t c, std::size_t nr, std::size_t nc) const {
    if (!mState || mState->closed)
        throw std::runtime_error("disk workspace is closed");
    if (r > mRows || c > mColumns || nr > mRows - r || nc > mColumns - c)
        throw std::out_of_range("disk matrix block out of bounds");
}
Matrix DiskMatrix::read(std::size_t r, std::size_t c, std::size_t nr, std::size_t nc) const {
    check(r, c, nr, nc);
    Matrix out(nr, nc);
    if (out.empty())
        return out;
    std::ifstream file(mPath, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open disk matrix");
    if (c == 0 && nc == mColumns) {
        file.seekg(static_cast<std::streamoff>(r * mColumns * sizeof(Complex)));
        file.read(reinterpret_cast<char *>(out.data().data()),
                  static_cast<std::streamsize>(out.size() * sizeof(Complex)));
    } else
        for (std::size_t j = 0; j < nr; ++j) {
            file.seekg(static_cast<std::streamoff>(((r + j) * mColumns + c) * sizeof(Complex)));
            file.read(reinterpret_cast<char *>(out.data().data() + j * nc),
                      static_cast<std::streamsize>(nc * sizeof(Complex)));
            if (!file)
                break;
        }
    if (!file)
        throw std::runtime_error("truncated disk matrix");
    return out;
}
void DiskMatrix::write(std::size_t r, std::size_t c, const Matrix &a) const {
    check(r, c, a.rows(), a.cols());
    for (auto v : a.data())
        requireFinite(v, "disk matrix block");
    if (a.empty())
        return;
    std::fstream file(mPath, std::ios::in | std::ios::out | std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open disk matrix");
    if (c == 0 && a.cols() == mColumns) {
        file.seekp(static_cast<std::streamoff>(r * mColumns * sizeof(Complex)));
        file.write(reinterpret_cast<const char *>(a.data().data()),
                   static_cast<std::streamsize>(a.size() * sizeof(Complex)));
    } else
        for (std::size_t j = 0; j < a.rows(); ++j) {
            file.seekp(static_cast<std::streamoff>(((r + j) * mColumns + c) * sizeof(Complex)));
            file.write(reinterpret_cast<const char *>(a.data().data() + j * a.cols()),
                       static_cast<std::streamsize>(a.cols() * sizeof(Complex)));
            if (!file)
                break;
        }
    file.flush();
    if (!file)
        throw std::runtime_error("disk matrix write failed");
}
DiskWorkspace::DiskWorkspace(const std::filesystem::path &parent, std::size_t budget, std::size_t block)
    : mState(std::make_shared<DiskState>()), mBudget(budget), mBlock(block) {
    validateWorkspaceMemoryOptions({budget, block, parent}, "disk");
    if (!budget)
        throw std::invalid_argument("disk workspace budget must be positive");
    const auto base = parent.empty() ? std::filesystem::temp_directory_path() : parent;
    static std::atomic<unsigned long long> serial{};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    for (int attempt = 0; attempt < 100; ++attempt) {
        auto path = base / ("rcwa-matrices-" + std::to_string(stamp) + "-" +
                            std::to_string(serial.fetch_add(1)));
        if (std::filesystem::create_directory(path)) {
            mState->directory = std::move(path);
            return;
        }
    }
    throw std::runtime_error("cannot allocate disk workspace");
}
void DiskWorkspace::close() {
    if (!mState->closed) {
        std::filesystem::remove_all(mState->directory);
        mState->closed = true;
    }
}
bool DiskWorkspace::closed() const {
    return mState->closed;
}
const std::filesystem::path &DiskWorkspace::directory() const {
    return mState->directory;
}
std::size_t DiskWorkspace::blockSize(std::size_t n) const {
    std::size_t b = mBlock;
    while (b && sizeof(Complex) * (8.L * n * b + 16.L * b * b) > mBudget)
        b /= 2;
    if (!b)
        throw std::runtime_error("memory budget cannot hold one LU panel column");
    if (auto stats = computationOptions().statistics) {
        const auto estimate = static_cast<std::size_t>(sizeof(Complex) *
            (8.L * n * b + 16.L * b * b));
        stats->recordWorkspaceBytes(estimate);
    }
    return b;
}
std::shared_ptr<MatrixMemoryAccount> currentMatrixMemoryAccount() {
    return current->matrixMemory;
}
DiskMatrix DiskWorkspace::empty(std::size_t rows, std::size_t columns) {
    if (closed())
        throw std::runtime_error("disk workspace is closed");
    const auto bytes =
        checkedProduct(checkedProduct(rows, columns, "disk matrix"), sizeof(Complex), "disk bytes");
    if (bytes > static_cast<std::size_t>(std::numeric_limits<std::streamoff>::max()))
        throw std::invalid_argument("disk matrix exceeds file size range");
    DiskMatrix a;
    a.mState = mState;
    a.mRows = rows;
    a.mColumns = columns;
    a.mPath = directory() / (std::to_string(++mState->counter) + ".bin");
    std::ofstream file(a.mPath, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot create disk matrix");
    if (bytes) {
        file.seekp(static_cast<std::streamoff>(bytes - 1));
        file.put(0);
    }
    file.close();
    if (!file)
        throw std::runtime_error("cannot size disk matrix");
    return a;
}
DiskMatrix DiskWorkspace::array(const Matrix &source) {
    auto out = empty(source.rows(), source.cols());
    // The source is already resident; writing it directly needs no panel copy.
    out.write(0, 0, source);
    return out;
}
DiskMatrix DiskWorkspace::array(const DiskMatrix &source) {
    return block(source, 0, 0, source.rows(), source.cols());
}
DiskMatrix DiskWorkspace::identity(std::size_t n) {
    auto out = empty(n, n);
    const auto b = blockSize();
    for (std::size_t r = 0; r < n; r += b)
        out.write(r, r, Matrix::identity(std::min(b, n - r)));
    return out;
}
DiskMatrix DiskWorkspace::block(const DiskMatrix &a, std::size_t row, std::size_t column,
                                std::size_t rows, std::size_t columns) {
    a.check(row, column, rows, columns);
    auto out = empty(rows, columns);
    const auto b = blockSize();
    for (std::size_t r = 0; r < rows; r += b)
        for (std::size_t c = 0; c < columns; c += b)
            out.write(r, c,
                      a.read(row + r, column + c, std::min(b, rows - r), std::min(b, columns - c)));
    return out;
}
DiskMatrix DiskWorkspace::concatenate(const DiskMatrix &a, const DiskMatrix &b) {
    if (a.rows() != b.rows() || a.cols() > std::numeric_limits<std::size_t>::max() - b.cols())
        throw std::invalid_argument("invalid concatenation sizes");
    auto out = empty(a.rows(), a.cols() + b.cols());
    const auto size = blockSize();
    for (auto entry : {std::pair{&a, std::size_t{0}}, std::pair{&b, a.cols()}}) {
        const auto &source = *entry.first;
        for (std::size_t r = 0; r < source.rows(); r += size)
            for (std::size_t c = 0; c < source.cols(); c += size)
                out.write(r, entry.second + c,
                          source.read(r, c, std::min(size, source.rows() - r),
                                      std::min(size, source.cols() - c)));
    }
    return out;
}
DiskMatrix DiskWorkspace::add(const DiskMatrix &a, const DiskMatrix &b, Complex alpha, Complex beta) {
    if (a.rows() != b.rows() || a.cols() != b.cols())
        throw std::invalid_argument("addition sizes differ");
    auto out = empty(a.rows(), a.cols());
    const auto size = blockSize();
    for (std::size_t r = 0; r < a.rows(); r += size)
        for (std::size_t c = 0; c < a.cols(); c += size) {
            const auto nr = std::min(size, a.rows() - r), nc = std::min(size, a.cols() - c);
            out.write(r, c, alpha * a.read(r, c, nr, nc) + beta * b.read(r, c, nr, nc));
        }
    return out;
}
DiskMatrix DiskWorkspace::matmul(const DiskMatrix &a, const DiskMatrix &b) {
    if (a.cols() != b.rows())
        throw std::invalid_argument("product sizes differ");
    auto out = empty(a.rows(), b.cols());
    const auto size = blockSize();
    for (std::size_t r = 0; r < out.rows(); r += size)
        for (std::size_t c = 0; c < out.cols(); c += size) {
            const auto nr = std::min(size, out.rows() - r), nc = std::min(size, out.cols() - c);
            Matrix tile(nr, nc);
            for (std::size_t k = 0; k < a.cols(); k += size) {
                const auto nk = std::min(size, a.cols() - k);
                multiplyAccumulate(tile, a.read(r, k, nr, nk), b.read(k, c, nk, nc));
            }
            out.write(r, c, tile);
        }
    return out;
}
namespace {
void swapDiskRows(const DiskMatrix &a, std::size_t first, std::size_t second, std::size_t col,
                  std::size_t width) {
    auto x = a.read(first, col, 1, width), y = a.read(second, col, 1, width);
    a.write(first, col, y);
    a.write(second, col, x);
}
} // namespace
DiskMatrix DiskWorkspace::solve(const DiskMatrix &a, const DiskMatrix &rhs) {
    const auto n = a.rows();
    if (a.cols() != n || rhs.rows() != n)
        throw std::invalid_argument("linear solve sizes differ");
    const auto b = blockSize(n);
    auto lu = array(a), x = array(rhs);
    std::vector<std::pair<std::size_t, std::size_t>> pivots;
    try {
        for (std::size_t k = 0; k < n; k += b) {
            const auto width = std::min(b, n - k), end = k + width;
            auto panel = factorLuPanel(lu.read(k, k, n - k, width));
            for (std::size_t j = 0; j < width; ++j) {
                const auto first = k + j, second = k + panel.pivots[j];
                // An identity pivot has no effect on LU or any RHS panel.
                if (first == second) continue;
                pivots.emplace_back(first, second);
                for (std::size_t c = 0; c < k; c += b)
                    swapDiskRows(lu, first, second, c, std::min(b, k - c));
                for (std::size_t c = end; c < n; c += b)
                    swapDiskRows(lu, first, second, c, std::min(b, n - c));
            }
            lu.write(k, k, panel.factors);
            auto diagonal = panel.factors.block(0, 0, width, width);
            for (std::size_t c = end; c < n; c += b) {
                const auto nc = std::min(b, n - c);
                auto upper = solveTriangular(diagonal, lu.read(k, c, width, nc), true, true);
                lu.write(k, c, upper);
                for (std::size_t r = end; r < n; r += b) {
                    const auto nr = std::min(b, n - r);
                    lu.write(r, c, lu.read(r, c, nr, nc) - lu.read(r, k, nr, width) * upper);
                }
            }
        }
        for (std::size_t c = 0; c < rhs.cols(); c += b) {
            const auto nc = std::min(b, rhs.cols() - c);
            for (auto [first, second] : pivots)
                swapDiskRows(x, first, second, c, nc);
            for (std::size_t k = 0; k < n; k += b) {
                const auto width = std::min(b, n - k), end = k + width;
                auto tile =
                    solveTriangular(lu.read(k, k, width, width), x.read(k, c, width, nc), true, true);
                x.write(k, c, tile);
                for (std::size_t r = end; r < n; r += b) {
                    const auto nr = std::min(b, n - r);
                    x.write(r, c, x.read(r, c, nr, nc) - lu.read(r, k, nr, width) * tile);
                }
            }
            for (std::size_t step = (n + b - 1) / b; step > 0; --step) {
                const auto k = (step - 1) * b, width = std::min(b, n - k);
                auto tile = solveTriangular(lu.read(k, k, width, width), x.read(k, c, width, nc));
                x.write(k, c, tile);
                for (std::size_t r = 0; r < k; r += b) {
                    const auto nr = std::min(b, k - r);
                    x.write(r, c, x.read(r, c, nr, nc) - lu.read(r, k, nr, width) * tile);
                }
            }
        }
    } catch (...) {
        std::filesystem::remove(lu.path());
        std::filesystem::remove(x.path());
        throw;
    }
    std::filesystem::remove(lu.path());
    return x;
}
DiskScattering DiskWorkspace::cascade(const DiskScattering &a, const DiskScattering &b) {
    const auto down = a[2].rows(), up = a[1].cols();
    if (a[3].rows() != down || a[3].cols() != up || b[0].rows() != up || b[0].cols() != down ||
        a[0].rows() != a[1].rows() || a[0].cols() != a[2].cols() || b[3].rows() != b[2].rows() ||
        b[3].cols() != b[1].cols() || b[1].rows() != up || b[2].cols() != down)
        throw std::invalid_argument("scattering port sizes differ");
    const auto before = mState->counter;
    std::set<std::filesystem::path> retained;
    const auto cleanup = [&] {
        for (std::size_t j = before + 1; j <= mState->counter; ++j) {
            auto path = directory() / (std::to_string(j) + ".bin");
            if (!retained.count(path))
                std::filesystem::remove(path);
        }
    };
    try {
        DiskScattering out;
        if (!down || !up)
            out = {array(a[0]), matmul(a[1], b[1]), matmul(b[2], a[2]), array(b[3])};
        else {
            auto coupling = add(identity(down), matmul(a[3], b[0]), 1, -1),
                 rhs = concatenate(a[2], matmul(a[3], b[1]));
            auto solved = solve(coupling, rhs);
            auto left = block(solved, 0, 0, down, a[2].cols()),
                 right = block(solved, 0, a[2].cols(), down, solved.cols() - a[2].cols());
            out = {add(a[0], matmul(a[1], matmul(b[0], left))),
                   matmul(a[1], add(b[1], matmul(b[0], right))), matmul(b[2], left),
                   add(b[3], matmul(b[2], right))};
        }
        for (const auto &v : out)
            retained.insert(v.path());
        cleanup();
        return out;
    } catch (...) {
        cleanup();
        throw;
    }
}

namespace {
class Sha256 {
    std::array<std::uint32_t, 8> state{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                       0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<unsigned char, 64> buffer{};
    std::size_t used{};
    std::uint64_t bytes{};
    static std::uint32_t rotate(std::uint32_t x, unsigned n) {
        return (x >> n) | (x << (32 - n));
    }
    void block() {
        static constexpr std::uint32_t k[] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        std::array<std::uint32_t, 64> w{};
        for (int j = 0; j < 16; ++j)
            for (int b = 0; b < 4; ++b)
                w[j] = (w[j] << 8) | buffer[4 * j + b];
        for (int j = 16; j < 64; ++j) {
            const auto a = w[j - 15], b = w[j - 2];
            w[j] = w[j - 16] + (rotate(a, 7) ^ rotate(a, 18) ^ (a >> 3)) + w[j - 7] +
                   (rotate(b, 17) ^ rotate(b, 19) ^ (b >> 10));
        }
        auto v = state;
        for (int j = 0; j < 64; ++j) {
            const auto t1 = v[7] + (rotate(v[4], 6) ^ rotate(v[4], 11) ^ rotate(v[4], 25)) +
                            ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[j] + w[j];
            const auto t2 = (rotate(v[0], 2) ^ rotate(v[0], 13) ^ rotate(v[0], 22)) +
                            ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            for (int q = 7; q > 0; --q)
                v[q] = v[q - 1];
            v[4] += t1;
            v[0] = t1 + t2;
        }
        for (int j = 0; j < 8; ++j)
            state[j] += v[j];
    }

  public:
    void update(const char *data, std::size_t size) {
        bytes += size;
        while (size) {
            const auto count = std::min(size, 64 - used);
            std::memcpy(buffer.data() + used, data, count);
            used += count;
            data += count;
            size -= count;
            if (used == 64) {
                block();
                used = 0;
            }
        }
    }
    std::string finish() {
        const auto bits = bytes * 8;
        buffer[used++] = 0x80;
        if (used > 56) {
            std::fill(buffer.begin() + used, buffer.end(), 0);
            block();
            used = 0;
        }
        std::fill(buffer.begin() + used, buffer.begin() + 56, 0);
        for (int j = 0; j < 8; ++j)
            buffer[63 - j] = static_cast<unsigned char>(bits >> (8 * j));
        block();
        std::ostringstream out;
        out << std::hex << std::setfill('0');
        for (auto v : state)
            out << std::setw(8) << v;
        return out.str();
    }
};
std::string readBytes(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot read checkpoint file");
    std::string s((std::istreambuf_iterator<char>(in)), {});
    if (in.bad())
        throw std::runtime_error("checkpoint read failed");
    return s;
}
void writeBytes(const std::filesystem::path &path, const std::string &bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out)
        throw std::runtime_error("checkpoint write failed");
}
std::filesystem::path stagingDirectory(const std::filesystem::path &parent) {
    static std::atomic<unsigned long long> counter{};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    for (int j = 0; j < 100; ++j) {
        auto path =
            parent / (".pending-" + std::to_string(stamp) + "-" + std::to_string(counter.fetch_add(1)));
        if (std::filesystem::create_directory(path))
            return path;
    }
    throw std::runtime_error("cannot create checkpoint staging directory");
}
} // namespace
std::string sha256Bytes(const std::string &data) {
    Sha256 hash;
    hash.update(data.data(), data.size());
    return hash.finish();
}
std::string fileSha256(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open file for hashing");
    Sha256 hash;
    std::array<char, 65536> block{};
    while (file) {
        file.read(block.data(), block.size());
        hash.update(block.data(), static_cast<std::size_t>(file.gcount()));
    }
    if (!file.eof())
        throw std::runtime_error("file hash read failed");
    return hash.finish();
}
std::string solverFingerprint(const std::vector<std::filesystem::path> &files) {
    std::string signature;
    for (const auto &p : files) {
        if (!signature.empty())
            signature += '\n';
        signature += p.filename().string() + ":" + fileSha256(p);
    }
    return sha256Bytes(signature);
}
void validateMaterialProvenance(const std::filesystem::path &path, const std::string &hash,
                                std::array<Real, 2> range, const std::vector<Real> &wavelengths,
                                bool clamp) {
    requirePositive(range[0], "valid range");
    requirePositive(range[1], "valid range");
    if (range[1] <= range[0])
        throw std::invalid_argument("valid range must increase");
    if (fileSha256(path) != hash)
        throw std::invalid_argument("material source content changed");
    for (auto wave : wavelengths) {
        requirePositive(wave, "wavelength");
        if (!clamp && (wave < range[0] || wave > range[1]))
            throw std::invalid_argument("wavelength outside material validity range");
    }
}
ScanStore::ScanStore(std::filesystem::path directory, std::string configuration, std::string solverId)
    : mDirectory(std::filesystem::absolute(directory)) {
    const auto content = sha256Bytes(configuration) + "\n" + sha256Bytes(solverId);
    const auto identity = sha256Bytes("sRCWA checkpoint v2\n" + content);
    if (!std::filesystem::exists(mDirectory)) {
        const auto stage = stagingDirectory(mDirectory.parent_path());
        try {
            writeBytes(stage / "identity", identity);
            std::error_code ec;
            std::filesystem::rename(stage, mDirectory, ec);
            if (ec) {
                std::filesystem::remove_all(stage);
                if (!std::filesystem::exists(mDirectory))
                    throw std::runtime_error("cannot publish checkpoint identity");
            }
        } catch (...) {
            std::filesystem::remove_all(stage);
            throw;
        }
    }
    if (!std::filesystem::is_directory(mDirectory))
        throw std::invalid_argument("checkpoint format, configuration or solver identity differs");
    const auto storedIdentity = readBytes(mDirectory / "identity");
    if (storedIdentity != identity)
        throw std::invalid_argument("checkpoint format, configuration or solver identity differs");
}
std::optional<std::string> ScanStore::get(const std::string &point) const {
    if (mClosed)
        throw std::runtime_error("checkpoint is closed");
    const auto record = mDirectory / sha256Bytes(point);
    if (!std::filesystem::exists(record))
        return std::nullopt;
    if (readBytes(record / "point") != point)
        throw std::runtime_error("checkpoint point identity mismatch");
    auto payload = readBytes(record / "payload");
    if (sha256Bytes(payload) != readBytes(record / "digest"))
        throw std::runtime_error("checkpoint checksum failed");
    return payload;
}
void ScanStore::put(const std::string &point, const std::string &payload) {
    if (mClosed)
        throw std::runtime_error("checkpoint is closed");
    const auto record = mDirectory / sha256Bytes(point);
    if (std::filesystem::exists(record)) {
        (void)get(point);
        return;
    }
    const auto stage = stagingDirectory(mDirectory);
    try {
        writeBytes(stage / "point", point);
        writeBytes(stage / "payload", payload);
        writeBytes(stage / "digest", sha256Bytes(payload));
        std::error_code ec;
        std::filesystem::rename(stage, record, ec);
        if (ec) {
            std::filesystem::remove_all(stage);
            if (!std::filesystem::exists(record))
                throw std::runtime_error("cannot publish checkpoint result");
            (void)get(point);
        }
    } catch (...) {
        std::filesystem::remove_all(stage);
        throw;
    }
}
} // namespace rcwa
