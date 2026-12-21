#pragma once

#include <vector>

#include <opencv2/core.hpp>

namespace vo
{

struct FeatureMatches
{
    std::vector<cv::Point2f> previous;
    std::vector<cv::Point2f> current;

    std::size_t size() const
    {
        return previous.size();
    }
};

bool track_features(const cv::Mat& previous_gray, const cv::Mat& current_gray, int fast_threshold,
                    FeatureMatches& matches);

} // namespace vo