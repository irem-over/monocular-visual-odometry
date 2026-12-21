#pragma once

#include <cstddef>
#include <vector>

#include <opencv2/core.hpp>

namespace vo
{

struct FeatureMatches
{
    // Corresponding pixel coordinates in the previous and current images.
    std::vector<cv::Point2f> previous;
    std::vector<cv::Point2f> current;

    std::size_t size() const
    {
        return previous.size();
    }
};

// Detects FAST corners and tracks them with pyramidal KLT.
// Both images must have the same size and type CV_8UC1.
// Returns true when at least five valid correspondences are available.
bool track_features(const cv::Mat& previous_gray, const cv::Mat& current_gray, int fast_threshold,
                    FeatureMatches& matches);

} // namespace vo
