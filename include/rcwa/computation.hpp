#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "rcwa/matrix.hpp"
#include "rcwa/types.hpp"

namespace rcwa {

struct SymmetryOptions {
    bool automatic{true};
    std::optional<Real> xUm, yUm;
};
struct ComputationStatistics {
    std::atomic<std::size_t> cacheHits{}, cacheMisses{}, cacheWrites{}, cacheRejected{};
    std::atomic<std::size_t> sparseProducts{}, symmetryBlocks{};
    std::atomic<std::size_t> symmetryInterfaces{}, symmetryCascades{}, symmetryMaxPort{};
    std::atomic<std::size_t> diskCascades{}, diskCascadeBypasses{};
    std::atomic<std::size_t> diskFieldSolves{}, diskFieldBypasses{};
    // Largest resident tile estimate observed by a disk-backed operation.
    // This is an observable workspace metric, not the process RSS or a hard
    // limit for modes/eigensolvers and their caller-owned results.
    std::atomic<std::size_t> peakWorkspaceBytes{};

    void recordWorkspaceBytes(std::size_t bytes) noexcept {
        auto observed = peakWorkspaceBytes.load(std::memory_order_relaxed);
        while (observed < bytes &&
               !peakWorkspaceBytes.compare_exchange_weak(
                   observed, bytes, std::memory_order_relaxed,
                   std::memory_order_relaxed)) {
        }
    }
};
struct ScatteringMemoryOptions {
    // Zero disables automatic spill. Per-worker temporary cascade workspace,
    // excluding resident input/output matrices, modes and eigenvalue solvers.
    std::size_t budgetBytes{};
    std::size_t blockSize{128};
    std::filesystem::path directory;
};
inline constexpr std::size_t minimumWorkspaceBudgetBytes = 4096;

// Keep workspace policy validation at the resource boundary so solvers,
// archives and language bindings cannot drift to different acceptance rules.
void validateWorkspaceMemoryOptions(
    const ScatteringMemoryOptions& options,
    std::string_view context);
struct ComputationOptions {
    SymmetryOptions symmetry{};
    std::filesystem::path cacheDirectory{};
    bool cacheReadOnly{};
    bool sparseProducts{};
    std::shared_ptr<ComputationStatistics> statistics{};
    ScatteringMemoryOptions scatteringMemory{};
    // Interface-equation workspace only. Modes, RHS/results and conductor
    // rank-revealing solves remain resident; not a process memory cap.
    ScatteringMemoryOptions fieldMemory{};
    std::shared_ptr<MatrixMemoryAccount> matrixMemory{};
};
void validateComputationOptions(const ComputationOptions& options);
// A per-thread, nestable execution context. Copies of solver options share
// statistics only; one simulation never changes another one's numerical policy.
[[nodiscard]] const ComputationOptions &computationOptions();
class ComputationScope {
  public:
    explicit ComputationScope(const ComputationOptions &options);
    ComputationScope(ComputationOptions&&) = delete;
    ~ComputationScope();
    ComputationScope(const ComputationScope &) = delete;
    ComputationScope &operator=(const ComputationScope &) = delete;

  private:
    const ComputationOptions *previous;
};


// Shared indexed work scheduler for spectra, fields, and binding utilities.
// Zero requests automatic hardware-limited concurrency.
inline int hardwareWorkerCount() noexcept {
    // hardware_concurrency() is queried for every batch helper invocation;
    // the machine topology does not change during a solver call.
    static const int cached = [] {
        const unsigned int available = std::thread::hardware_concurrency();
        if (available == 0) {
            return 1;
        }
        return static_cast<int>(std::min<unsigned int>(
            available,
            static_cast<unsigned int>(std::numeric_limits<int>::max())));
    }();
    return cached;
}

inline int boundedWorkerCount(int workers, std::size_t jobs) {
    if (jobs == 0) {
        return 1;
    }
    const int hardwareLimit = hardwareWorkerCount();
    workers = workers == 0
        ? hardwareLimit
        : std::clamp(workers, 1, hardwareLimit);
    if (jobs < static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return std::min(workers, static_cast<int>(jobs));
    }
    return workers;
}

class WorkerErrorState {
public:
    void captureCurrentException() {
        std::lock_guard<std::mutex> lock(mMutex);
        if (!mFirstError) {
            mFirstError = std::current_exception();
            mHasError.store(true, std::memory_order_release);
        }
    }

    [[nodiscard]] bool hasError() const noexcept {
        return mHasError.load(std::memory_order_acquire);
    }

    void rethrowIfSet() const {
        if (mFirstError) {
            std::rethrow_exception(mFirstError);
        }
    }

private:
    std::exception_ptr mFirstError;
    std::atomic<bool> mHasError{false};
    mutable std::mutex mMutex;
};

template <typename JobFn>
void runIndexedJobs(std::size_t jobCount, int workers, JobFn&& jobFn) {
    if (jobCount == 0) {
        return;
    }

    const int workerCount = boundedWorkerCount(workers, jobCount);
    // Thread creation and the atomic work queue cost more than the useful
    // work for very small batches.  Keep the single-thread path deterministic
    // and avoid spawning a pool when there are only a handful of jobs.
    if (workerCount == 1 || jobCount <= 2) {
        for (std::size_t index = 0; index < jobCount; ++index) {
            jobFn(index);
        }
        return;
    }
    auto&& fn = jobFn;

    const ComputationOptions& options = computationOptions();
    WorkerErrorState errors;
    std::atomic<std::size_t> next{0};
    const std::size_t chunkSize = std::max<std::size_t>(
        1,
        jobCount / (static_cast<std::size_t>(workerCount) * 8));
    const auto work = [&] {
        const ComputationScope scope(options);
        while (!errors.hasError()) {
            const std::size_t begin = next.fetch_add(chunkSize, std::memory_order_relaxed);
            if (begin >= jobCount) {
                break;
            }
            const std::size_t end = std::min(jobCount, begin + chunkSize);
            for (std::size_t index = begin; index < end; ++index) {
                fn(index);
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(workerCount - 1));
    try {
        for (int worker = 1; worker < workerCount; ++worker) {
            pool.emplace_back([&] {
                try {
                    work();
                } catch (...) {
                    errors.captureCurrentException();
                }
            });
        }
    } catch (...) {
        errors.captureCurrentException();
    }
    try {
        work();
    } catch (...) {
        errors.captureCurrentException();
    }
    for (auto& worker : pool) {
        worker.join();
    }
    errors.rethrowIfSet();
}


struct DiskState;
class DiskMatrix {
  public:
    [[nodiscard]] Matrix read(std::size_t row, std::size_t column, std::size_t rows,
                              std::size_t columns) const;
    void write(std::size_t row, std::size_t column, const Matrix &values) const;
    [[nodiscard]] std::size_t rows() const {
        return mRows;
    }
    [[nodiscard]] std::size_t cols() const {
        return mColumns;
    }
    [[nodiscard]] const std::filesystem::path &path() const {
        return mPath;
    }

  private:
    friend class DiskWorkspace;
    std::shared_ptr<DiskState> mState;
    std::filesystem::path mPath;
    std::size_t mRows{}, mColumns{};
    void check(std::size_t row, std::size_t column, std::size_t rows, std::size_t columns) const;
};
using DiskScattering = std::array<DiskMatrix, 4>; // S11, S12, S21, S22
class DiskWorkspace {
  public:
    explicit DiskWorkspace(const std::filesystem::path &directory = {},
                           std::size_t memoryBudget = 64 * 1024 * 1024, std::size_t blockSize = 128);
    void close();
    [[nodiscard]] bool closed() const;
    [[nodiscard]] const std::filesystem::path &directory() const;
    [[nodiscard]] DiskMatrix empty(std::size_t rows, std::size_t columns);
    [[nodiscard]] DiskMatrix array(const Matrix &a);
    [[nodiscard]] DiskMatrix array(const DiskMatrix &a);
    [[nodiscard]] DiskMatrix identity(std::size_t n);
    [[nodiscard]] DiskMatrix block(const DiskMatrix &a, std::size_t row, std::size_t column,
                                   std::size_t rows, std::size_t columns);
    [[nodiscard]] DiskMatrix concatenate(const DiskMatrix &a, const DiskMatrix &b);
    [[nodiscard]] DiskMatrix add(const DiskMatrix &a, const DiskMatrix &b, Complex alpha = 1,
                                 Complex beta = 1);
    [[nodiscard]] DiskMatrix matmul(const DiskMatrix &a, const DiskMatrix &b);
    [[nodiscard]] DiskMatrix solve(const DiskMatrix &a, const DiskMatrix &rhs);
    [[nodiscard]] DiskScattering cascade(const DiskScattering &upper, const DiskScattering &lower);

  private:
    std::shared_ptr<DiskState> mState;
    std::size_t mBudget, mBlock;
    [[nodiscard]] std::size_t blockSize(std::size_t n = 0) const;
};

[[nodiscard]] std::string sha256Bytes(const std::string &bytes);
[[nodiscard]] std::string fileSha256(const std::filesystem::path &path);
[[nodiscard]] std::string solverFingerprint(const std::vector<std::filesystem::path> &files);
void validateMaterialProvenance(const std::filesystem::path &path, const std::string &hash,
                                std::array<Real, 2> validRange, const std::vector<Real> &wavelengths,
                                bool clamp = false);
// Immutable per-point records, published by atomic directory rename. A crash
// before publication leaves no visible result. Identity and payload are hashed.
class ScanStore {
  public:
    ScanStore(std::filesystem::path directory, std::string configuration, std::string solverId);
    [[nodiscard]] std::optional<std::string> get(const std::string &point) const;
    void put(const std::string &point, const std::string &payload);
    void close() {
        mClosed = true;
    }

  private:
    std::filesystem::path mDirectory;
    bool mClosed{};
};
} // namespace rcwa
