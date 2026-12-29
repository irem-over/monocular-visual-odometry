#include "vo/feature_tracking.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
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
    matches = FeatureMatches{};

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
    matches.attempted_count = points_previous.size();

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

FeatureTracker::FeatureTracker(const FeatureTrackerConfig& config)
    : config_(config)
{
    if (config_.fast_threshold <= 0 || config_.min_tracks < 5
        || config_.max_tracks < config_.min_tracks)
    {
        throw std::invalid_argument("Invalid feature tracker configuration");
    }
}

void FeatureTracker::initialize(const cv::Mat& gray)
{
    if (gray.empty() || gray.type() != CV_8UC1)
    {
        throw std::invalid_argument("Expected a grayscale image");
    }

    previous_ = gray.clone();
    points_.clear();
    ids_.clear();
    next_id_ = 0;
    replenish(gray);
}

void FeatureTracker::replenish(const cv::Mat& gray)
{
    if (points_.size() >= config_.min_tracks)
    {
        return;
    }

    std::vector<cv::KeyPoint> keypoints;
    cv::FAST(gray, keypoints, config_.fast_threshold, true);
    std::sort(keypoints.begin(), keypoints.end(),
              [](const cv::KeyPoint& a, const cv::KeyPoint& b)
              {
                  if (a.response != b.response)
                  {
                      return a.response > b.response;
                  }
                  if (a.pt.y != b.pt.y)
                  {
                      return a.pt.y < b.pt.y;
                  }
                  return a.pt.x < b.pt.x;
              });

    cv::Mat available(gray.size(), CV_8UC1, cv::Scalar(255));
    constexpr int min_spacing = 5;
    for (const auto& point : points_)
    {
        cv::circle(available, point, min_spacing, cv::Scalar(0), cv::FILLED);
    }

    for (const auto& keypoint : keypoints)
    {
        if (points_.size() >= config_.max_tracks)
        {
            break;
        }
        const cv::Point pixel(cvRound(keypoint.pt.x), cvRound(keypoint.pt.y));
        if (pixel.x < 0 || pixel.y < 0 || pixel.x >= gray.cols || pixel.y >= gray.rows
            || available.at<unsigned char>(pixel) == 0)
        {
            continue;
        }
        points_.push_back(keypoint.pt);
        ids_.push_back(next_id_++);
        cv::circle(available, pixel, min_spacing, cv::Scalar(0), cv::FILLED);
    }
}

bool FeatureTracker::advance(const cv::Mat& gray, FeatureMatches& matches)
{
    matches = FeatureMatches{};
    if (previous_.empty() || gray.empty() || gray.type() != CV_8UC1
        || previous_.size() != gray.size())
    {
        throw std::invalid_argument("Invalid frame for persistent feature tracking");
    }

    matches.attempted_count = points_.size();
    if (!points_.empty())
    {
        std::vector<cv::Point2f> tracked;
        std::vector<unsigned char> status;
        cv::calcOpticalFlowPyrLK(previous_, gray, points_, tracked, status, cv::noArray());

        for (std::size_t i = 0; i < points_.size(); ++i)
        {
            if (status[i] && is_valid_point(tracked[i], gray.size()))
            {
                matches.previous.push_back(points_[i]);
                matches.current.push_back(tracked[i]);
                matches.ids.push_back(ids_[i]);
            }
        }
    }

    // New features belong to the current frame and participate in the next pair.
    points_ = matches.current;
    ids_ = matches.ids;
    replenish(gray);
    previous_ = gray.clone();
    return matches.size() >= 5;
}

std::size_t FeatureTracker::active_count() const
{
    return points_.size();
}

const std::vector<cv::Point2f>& FeatureTracker::active_points() const
{
    return points_;
}

const std::vector<std::uint64_t>& FeatureTracker::active_ids() const
{
    return ids_;
}

void FeatureAnchor::capture(const FeatureTracker& tracker)
{
    points_.clear();
    const auto& points = tracker.active_points();
    const auto& ids = tracker.active_ids();
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        points_.emplace(ids[i], points[i]);
    }
}

FeatureMatches FeatureAnchor::match(const FeatureTracker& tracker) const
{
    FeatureMatches matches;
    matches.attempted_count = points_.size();
    const auto& points = tracker.active_points();
    const auto& ids = tracker.active_ids();
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const auto found = points_.find(ids[i]);
        if (found != points_.end())
        {
            matches.previous.push_back(found->second);
            matches.current.push_back(points[i]);
            matches.ids.push_back(ids[i]);
        }
    }
    return matches;
}

} // namespace vo
