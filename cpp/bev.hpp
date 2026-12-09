#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <string>

#include <opencv2/core.hpp>

struct BevMap {
    cv::Size inputSize;
    cv::Mat coordinates;
    cv::Mat fractions;

    void render(const cv::Mat& fisheye, cv::Mat& output) const;
};

struct BevSetup {
    std::array<BevMap, 2> cameras;
    std::size_t pairCount;
    std::string runId;
};

BevSetup prepareBev(const std::filesystem::path& project,
                    const std::filesystem::path& source);
