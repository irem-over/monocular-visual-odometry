#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <unordered_map>

#include <opencv2/core.hpp>

namespace vo
{

struct FeatureMatches
{
    // Corresponding pixel coordinates in the previous and current images.
    std::vector<cv::Point2f> previous;
    std::vector<cv::Point2f> current;
    std::vector<std::uint64_t> ids;
    std::size_t attempted_count = 0;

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

struct FeatureTrackerConfig
{
    int fast_threshold = 20;
    std::size_t min_tracks = 600;
    std::size_t max_tracks = 3000;
};

class FeatureTracker
{
  public:
    explicit FeatureTracker(const FeatureTrackerConfig& config = {});
    void initialize(const cv::Mat& gray);
    bool advance(const cv::Mat& gray, FeatureMatches& matches);
    std::size_t active_count() const;
    const std::vector<cv::Point2f>& active_points() const;
    const std::vector<std::uint64_t>& active_ids() const;

  private:
    void replenish(const cv::Mat& gray);

    FeatureTrackerConfig config_;
    cv::Mat previous_;
    std::vector<cv::Point2f> points_;
    std::vector<std::uint64_t> ids_;
    std::uint64_t next_id_ = 0;
};

// Keeps a reference frame across rejected pose or scale estimates.
class FeatureAnchor
{
  public:
    void capture(const FeatureTracker& tracker);
    FeatureMatches match(const FeatureTracker& tracker) const;

  private:
    std::unordered_map<std::uint64_t, cv::Point2f> points_;
};

} // namespace vo
