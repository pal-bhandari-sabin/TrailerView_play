#include "bev.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

#include <json-c/json.h>
#include <opencv2/imgproc.hpp>

namespace {
constexpr int side = 1500;
constexpr double extentMetres = 6.0;
constexpr double pi = 3.14159265358979323846;

using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;

Json readJson(const std::filesystem::path& path) {
    Json document(json_object_from_file(path.string().c_str()), json_object_put);
    if (!document) {
        throw std::runtime_error("Cannot read JSON: " + path.string());
    }
    return document;
}

json_object* field(json_object* object, const char* name, json_type type) {
    json_object* value = nullptr;
    if (!json_object_object_get_ex(object, name, &value) ||
        !value || json_object_get_type(value) != type) {
        throw std::runtime_error(std::string("Missing or invalid field: ") + name);
    }
    return value;
}

json_object* item(json_object* array, std::size_t index) {
    if (!json_object_is_type(array, json_type_array)) {
        throw std::runtime_error("Expected a calibration JSON array");
    }
    auto* value = json_object_array_get_idx(array, index);
    if (!value) {
        throw std::runtime_error("Missing item in calibration JSON array");
    }
    return value;
}

double number(json_object* value) {
    if (!json_object_is_type(value, json_type_double) &&
        !json_object_is_type(value, json_type_int)) {
        throw std::runtime_error("Expected a numeric calibration value");
    }
    const double result = json_object_get_double(value);
    if (!std::isfinite(result)) {
        throw std::runtime_error("Expected a finite calibration value");
    }
    return result;
}

double number(json_object* object, const char* name) {
    json_object* value = nullptr;
    if (!json_object_object_get_ex(object, name, &value)) {
        throw std::runtime_error(std::string("Missing calibration number: ") + name);
    }
    return number(value);
}

std::string stringField(json_object* object, const char* name) {
    return json_object_get_string(field(object, name, json_type_string));
}

cv::Matx33d matrix(json_object* object, const char* name) {
    auto* rows = field(object, name, json_type_array);
    cv::Matx33d result;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            result(row, col) = number(item(item(rows, row), col));
        }
    }
    return result;
}

cv::Matx33d inverse(const cv::Matx33d& m) {
    bool invertible = false;
    const auto result = m.inv(cv::DECOMP_LU, &invertible);
    if (!invertible) {
        throw std::runtime_error("Calibration contains a singular matrix");
    }
    return result;
}

struct Lens {
    cv::Matx33d K;
    cv::Matx33d rectifiedK;
    cv::Matx33d rectification;
    cv::Vec4d D;
    double xi;
    cv::Size rawSize;
};

Lens readLens(json_object* pair, const char* camera) {
    auto* image = field(field(pair, "images", json_type_object), camera, json_type_object);
    auto* ref = field(image, "fisheye_reference", json_type_object);
    auto* distortion = field(ref, "D", json_type_array);
    auto* size = field(ref, "raw_size", json_type_array);
    const double width = number(item(size, 0));
    const double height = number(item(size, 1));
    if (width < 1 || height < 1 || width >= 32767 || height >= 32767 ||
        std::floor(width) != width || std::floor(height) != height) {
        throw std::runtime_error("Invalid source size for OpenCV remap");
    }
    return {matrix(ref, "K"), matrix(ref, "K_rect"), matrix(ref, "R_rect"),
            {number(item(distortion, 0)), number(item(distortion, 1)),
             number(item(distortion, 2)), number(item(distortion, 3))},
            number(ref, "xi"), {static_cast<int>(width), static_cast<int>(height)}};
}

bool sameLens(const Lens& a, const Lens& b) {
    return a.K == b.K && a.rectifiedK == b.rectifiedK &&
           a.rectification == b.rectification && a.D == b.D &&
           a.xi == b.xi && a.rawSize == b.rawSize;
}

// The derivative of r * (1 + k1*r² + k2*r⁴) is 1 + 3*k1*r² + 5*k2*r⁴.
// Stop at its first positive root (in r²), where the lens model folds back
// onto itself. For a monotonic lens, the limit is infinity.
double firstTurningRadiusSquared(double k1, double k2) {
    const double a = 5.0 * k2;
    const double b = 3.0 * k1;
    const double unlimited = std::numeric_limits<double>::infinity();
    if (a == 0.0) {
        return b < 0.0 ? -1.0 / b : unlimited;
    }
    const double discriminant = b * b - 4.0 * a;
    if (discriminant < 0.0) {
        return unlimited;
    }
    const double q = -0.5 * (b + std::copysign(std::sqrt(discriminant), b));
    const double first = q / a;
    const double second = 1.0 / q;
    return std::min(first > 0.0 ? first : unlimited, second > 0.0 ? second : unlimited);
}

BevMap buildMap(const Lens& lens, const cv::Matx33d& savedToCanvas, json_object* mapping) {
    // Map construction. Build one fixed-point lookup map per camera at startup.
    auto* canvas = field(mapping, "canvas", json_type_object);
    auto* ground = field(mapping, "metric_ground", json_type_object);
    auto* floor = field(ground, "reference", json_type_object);
    const double ppm = number(canvas, "pixels_per_metre");
    if (!json_object_get_boolean(field(canvas, "metric", json_type_boolean)) || ppm <= 0.0) {
        throw std::runtime_error("Ground BEV requires a metric homography");
    }
    // Use a point in the measured floor to choose which side of the
    // projective horizon faces the ground. A homography has arbitrary sign.
    const cv::Vec3d floorPoint{
        (number(floor, "width_mm") / 2000.0 - number(canvas, "x_min_m")) * ppm,
        (number(canvas, "y_max_m") - number(floor, "length_mm") / 2000.0) * ppm,
        1.0};
    const double depth = (inverse(savedToCanvas) * floorPoint)[2];
    if (!std::isfinite(depth) || std::abs(depth) < 1e-12) {
        throw std::runtime_error("Cannot determine the ground side of the horizon");
    }
    const double sign = std::copysign(1.0, depth);
    const double scale = side / (extentMetres * ppm);
    const cv::Matx33d fit{
        scale, 0, side / 2.0 - scale * number(canvas, "width_px") / 2.0,
        0, scale, side / 2.0 - scale * number(canvas, "height_px") / 2.0,
        0, 0, 1};
    const cv::Matx33d normalize{2.0 / side, 0, -1, 0, 2.0 / side, -1, 0, 0, 1};

    // Trace each output pixel backwards: BEV direction -> saved perspective
    // -> rectified ray -> physical camera ray. Combining the linear steps
    // avoids creating or resampling an intermediate perspective image.
    const auto toCameraRay = lens.rectification.t() * inverse(lens.rectifiedK) *
                             inverse(sign * normalize * fit * savedToCanvas);
    const auto [k1, k2, p1, p2] = std::array<double, 4>{lens.D[0], lens.D[1], lens.D[2], lens.D[3]};
    const double turningRadius = firstTurningRadiusSquared(k1, k2);
    cv::Mat floatMap(side, side, CV_32FC2, cv::Scalar(-1, -1));
    cv::parallel_for_(cv::Range(1, side), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            auto* row = floatMap.ptr<cv::Vec2f>(y);
            for (int x = 1; x < side; ++x) {
                const double nx = (x - side / 2.0) / (side / 4.0);
                const double ny = (y - side / 2.0) / (side / 4.0);
                const double radius = std::max(std::abs(nx), std::abs(ny));

                // The middle square is metric. Outside it, the angle grows
                // smoothly toward pi, keeping context across the horizon.
                const double angle = radius <= 1.0 ? std::atan(radius)
                    : pi / 4.0 + (radius - 1.0) * (3.0 * pi / 4.0);
                const double radialScale = radius > 0.0 ? std::sin(angle) / radius : 0.0;
                // Ray matrix multiply loop. Apply the combined transform to
                // each output pixel's ray before projecting it onto the sensor.
                const auto ray = toCameraRay * cv::Vec3d(nx * radialScale, ny * radialScale, std::cos(angle));

                // Mei projection onto the sensor. Keep the usable branch
                // before applying the radial and tangential distortion.
                const double norm = cv::norm(ray);
                const double denominator = ray[2] + lens.xi * norm;
                if (denominator <= 1e-12 || (lens.xi > 1.0 && lens.xi * ray[2] + norm < 0.0)) {
                    continue;
                }
                const double u = ray[0] / denominator;
                const double v = ray[1] / denominator;
                const double r2 = u * u + v * v;
                if (r2 >= turningRadius) {
                    continue;
                }
                const double radial = 1.0 + k1 * r2 + k2 * r2 * r2;
                const double ud = u * radial + 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u);
                const double vd = v * radial + p1 * (r2 + 2.0 * v * v) + 2.0 * p2 * u * v;
                const double sx = lens.K(0, 0) * ud + lens.K(0, 1) * vd + lens.K(0, 2);
                const double sy = lens.K(1, 1) * vd + lens.K(1, 2);
                if (sx >= 0 && sx <= lens.rawSize.width - 1 && sy >= 0 && sy <= lens.rawSize.height - 1) {
                    row[x] = {static_cast<float>(sx), static_cast<float>(sy)};
                }
            }
        }
    });
    // Store integer coordinates and interpolation table indices once. The
    // same maps can then be passed to OpenCV's native remap for every frame.
    BevMap map{lens.rawSize, {}, {}};
    cv::convertMaps(floatMap, cv::noArray(), map.coordinates, map.fractions, CV_16SC2);
    return map;
}
} // namespace

void BevMap::render(const cv::Mat& fisheye, cv::Mat& output) const {
    // Sample one camera using the coordinates and fractions from buildMap.
    if (fisheye.size() != inputSize || fisheye.type() != CV_8UC3) {
        throw std::runtime_error("Decoded frame does not match the camera calibration");
    }
    cv::remap(fisheye, output, coordinates, fractions, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
}

BevSetup prepareBev(const std::filesystem::path& project, const std::filesystem::path& source) {
    // Saved geometry validation for fixed replay. Verify the assigned run
    // and check that every pair can use the same camera maps.
    const auto exportData = readJson(project / "DATA/container_pose_coco.json");
    auto* pairs = field(exportData.get(), "pairs", json_type_array);
    const std::size_t pairCount = json_object_array_length(pairs);
    auto* first = item(pairs, 0);
    auto* reference = field(first, "homography_reference", json_type_object);
    const auto runId = stringField(reference, "run_id");
    const auto resultPath = stringField(reference, "result_path");
    const auto sourceRoot = std::filesystem::canonical(source);
    const auto resultFile = std::filesystem::canonical(sourceRoot / resultPath);
    const auto relative = resultFile.lexically_relative(sourceRoot);
    if (relative.empty() || *relative.begin() == "..") {
        throw std::runtime_error("Homography path must be inside the calibration project");
    }
    const auto mapping = readJson(resultFile);
    if (stringField(mapping.get(), "run_id") != runId) {
        throw std::runtime_error("Saved homography run does not match the export");
    }

    const auto lens1 = readLens(first, "camera1");
    const auto lens2 = readLens(first, "camera2");
    // Verify the fixed calibration assumption across the clip. The export
    // can contain different absolute provenance paths for identical lenses.
    for (std::size_t i = 1; i < pairCount; ++i) {
        auto* pair = item(pairs, i);
        auto* assigned = field(pair, "homography_reference", json_type_object);
        if (stringField(assigned, "run_id") != runId ||
            stringField(assigned, "result_path") != resultPath ||
            !sameLens(lens1, readLens(pair, "camera1")) ||
            !sameLens(lens2, readLens(pair, "camera2"))) {
            throw std::runtime_error("This prototype requires the same calibration and mapping for every pair");
        }
    }

    auto* matrices = field(mapping.get(), "matrices", json_type_object);
    return {{buildMap(lens1, matrix(matrices, "H1_to_canvas"), mapping.get()),
             buildMap(lens2, matrix(matrices, "H2_to_canvas"), mapping.get())},
            pairCount, runId};
}
