#include "vo/feature_tracking.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/features2d.hpp>
#include <opencv2/video/tracking.hpp>

namespace vo
{
namespace
{

bool is_valid_point(const cv::Point2f& point, const cv::Size& image_size)
{
    return std::isfinite(point.x) && std::isfinite(point.y) && point.x >= 0.0f && point.y >= 0.0f
           && point.x < image_size.width && point.y < image_size.height;
}

} // namespace

bool track_features(const cv::Mat& previous_gray, const cv::Mat& current_gray, int fast_threshold,
                    FeatureMatches& matches)
{
    matches.previous.clear();
    matches.current.clear();

    constexpr std::size_t min_matches = 5;

    if (previous_gray.empty() || current_gray.empty() || fast_threshold <= 0
        || previous_gray.size() != current_gray.size() || previous_gray.type() != CV_8UC1
        || current_gray.type() != CV_8UC1)
    {
        return false;
    }

    std::vector<cv::KeyPoint> keypoints;
    cv::FAST(previous_gray, keypoints, fast_threshold, true);

    if (keypoints.size() < min_matches)
    {
        return false;
    }

    std::vector<cv::Point2f> points_previous;
    cv::KeyPoint::convert(keypoints, points_previous);

    std::vector<cv::Point2f> points_current;
    std::vector<unsigned char> status;

    // Geometric outliers are handled by the downstream RANSAC stage.
    cv::calcOpticalFlowPyrLK(previous_gray, current_gray, points_previous, points_current, status,
                             cv::noArray());

    const std::size_t count =
        std::min({points_previous.size(), points_current.size(), status.size()});

    for (std::size_t i = 0; i < count; ++i)
    {
        if (status[i] != 0 && is_valid_point(points_previous[i], previous_gray.size())
            && is_valid_point(points_current[i], current_gray.size()))
        {
            matches.previous.push_back(points_previous[i]);
            matches.current.push_back(points_current[i]);
        }
    }

    return matches.size() >= min_matches;
}

} // namespace vo
