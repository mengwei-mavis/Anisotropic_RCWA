#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rcwa/conductor.hpp"
#include "rcwa/pattern.hpp"
#include "rcwa/smatrix.hpp"

namespace rcwaPy {

struct Region {
    enum class Shape {
        Circle,
        Rectangle,
        Polygon,
        Native,
    };

    Shape shape{Shape::Circle};
    std::string material;
    rcwa::Real x{};
    rcwa::Real y{};
    rcwa::Real angleDeg{};
    rcwa::Real radius{};
    rcwa::Real halfwidthX{};
    rcwa::Real halfwidthY{};
    int reticoloRectangleCount{10};
    std::vector<rcwa::Vec2> vertices;
    std::optional<rcwa::PatternRegion> native;
};

// Own the synchronization and dependency metadata for one patterned layer.
// Keeping the mutex with its protected state makes Layer safely copyable while
// preventing cache coherency rules from leaking through the simulation API.
class LayerCache {
public:
    using MaterialDependencies = std::set<std::string, std::less<>>;

    struct Snapshot {
        std::shared_ptr<const rcwa::PrecomputedPeriodicLayer2D> precomputed;
        std::shared_ptr<const rcwa::PatternedLayer2DGeometryCache> geometry;
        MaterialDependencies materialDependencies;
    };

    LayerCache() = default;

    LayerCache(const LayerCache& other) {
        assign(other.snapshot());
    }

    LayerCache& operator=(const LayerCache& other) {
        if (this != &other) assign(other.snapshot());
        return *this;
    }

    LayerCache(LayerCache&& other) noexcept {
        std::lock_guard<std::mutex> lock(other.mMutex);
        moveFrom(other);
    }

    LayerCache& operator=(LayerCache&& other) noexcept {
        if (this != &other) {
            std::scoped_lock lock(mMutex, other.mMutex);
            moveFrom(other);
        }
        return *this;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mMutex);
        clearUnlocked();
    }

    [[nodiscard]] bool precomputedExcludes(std::string_view material) const {
        std::lock_guard<std::mutex> lock(mMutex);
        return mPrecomputed && !mMaterialDependencies.contains(material);
    }

    [[nodiscard]] Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mMutex);
        return {mPrecomputed, mGeometry, mMaterialDependencies};
    }

    template <typename Factory>
    [[nodiscard]] std::shared_ptr<const rcwa::PatternedLayer2DGeometryCache>
    geometry(Factory&& factory) const {
        std::lock_guard<std::mutex> lock(mMutex);
        if (!mGeometry) mGeometry = std::forward<Factory>(factory)();
        return mGeometry;
    }

    template <typename Factory, typename DependencyFactory>
    [[nodiscard]] std::shared_ptr<const rcwa::PrecomputedPeriodicLayer2D>
    precomputed(Factory&& factory, DependencyFactory&& dependencies) const {
        std::lock_guard<std::mutex> lock(mMutex);
        if (!mPrecomputed) {
            auto created = std::forward<Factory>(factory)();
            auto materialDependencies =
                std::forward<DependencyFactory>(dependencies)();
            mPrecomputed = std::move(created);
            mMaterialDependencies = std::move(materialDependencies);
        }
        return mPrecomputed;
    }

private:
    void assign(Snapshot values) {
        std::lock_guard<std::mutex> lock(mMutex);
        mPrecomputed = std::move(values.precomputed);
        mGeometry = std::move(values.geometry);
        mMaterialDependencies = std::move(values.materialDependencies);
    }

    void moveFrom(LayerCache& other) noexcept {
        mPrecomputed = std::move(other.mPrecomputed);
        mGeometry = std::move(other.mGeometry);
        mMaterialDependencies = std::move(other.mMaterialDependencies);
    }

    void clearUnlocked() noexcept {
        mPrecomputed.reset();
        mGeometry.reset();
        mMaterialDependencies.clear();
    }

    mutable std::mutex mMutex;
    mutable std::shared_ptr<const rcwa::PrecomputedPeriodicLayer2D> mPrecomputed;
    mutable std::shared_ptr<const rcwa::PatternedLayer2DGeometryCache> mGeometry;
    mutable MaterialDependencies mMaterialDependencies;
};

struct Layer {
    struct Aperture {
        std::string material;
        rcwa::ConductorAperture geometry;
    };

    std::optional<rcwa::PerfectBoundary> conductorBoundary;
    std::vector<Aperture> apertures;
    std::string name;
    rcwa::Real thicknessUm{};
    std::string background;
    std::vector<Region> regions;
    LayerCache cache;

    Layer() = default;

    Layer(std::string layerName, rcwa::Real thickness, std::string material)
        : name(std::move(layerName)),
          thicknessUm(thickness),
          background(std::move(material)) {}
};

} // namespace rcwaPy
