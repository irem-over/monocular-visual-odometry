#include "vo/feature_tracking.hpp"

#include <algorithm>

#include <opencv2/features2d.hpp>
#include <opencv2/video/tracking.hpp>

namespace vo
{

bool track_features(
    const cv::Mat& previous_gray,
    const cv::Mat& current_gray,
    int fast_threshold,
    FeatureMatches& matches)
{
    matches.previous.clear();
    matches.current.clear();

    if (previous_gray.empty() ||
        current_gray.empty() ||
        fast_threshold <= 0 ||
        previous_gray.size() != current_gray.size())
    {
        return false;
    }

    std::vector<cv::KeyPoint> keypoints;
    cv::FAST(previous_gray, keypoints, fast_threshold, true);

    if (keypoints.size() < 5)
    {
        return false;
    }

    std::vector<cv::Point2f> points_previous;
    cv::KeyPoint::convert(keypoints, points_previous);

    std::vector<cv::Point2f> points_current;
    std::vector<unsigned char> status;
    std::vector<float> tracking_errors;

    cv::calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points_previous,
        points_current,
        status,
        tracking_errors);

    const std::size_t count = std::min(
        {points_previous.size(),
         points_current.size(),
         status.size()});

    for (std::size_t i = 0; i < count; ++i)
    {
        if (status[i] != 0)
        {
            matches.previous.push_back(points_previous[i]);
            matches.current.push_back(points_current[i]);
        }
    }

    return matches.size() >= 5;
}

} // namespace vo