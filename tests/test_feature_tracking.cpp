#include "vo/feature_tracking.hpp"
#include "test_utils.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <unordered_map>

int main()
{
    try
    {
        cv::Mat previous(240, 320, CV_8UC1);
        cv::RNG rng(42);
        rng.fill(previous, cv::RNG::UNIFORM, 0, 256);
        cv::GaussianBlur(previous, previous, cv::Size(3, 3), 0.7);
        const cv::Matx23d transform(1.0, 0.0, 3.0, 0.0, 1.0, 2.0);
        cv::Mat current;
        cv::warpAffine(previous, current, transform, previous.size());
        vo::FeatureMatches matches;
        test::require(vo::track_features(previous, current, 20, matches), "Tracking failed");
        test::require(matches.size() >= 20 && matches.size() == matches.current.size(),
                      "Insufficient or inconsistent matches");
        std::vector<double> errors;
        for (std::size_t i = 0; i < matches.size(); ++i)
        {
            const auto p = matches.previous[i];
            const auto q = matches.current[i];
            for (const auto point : {p, q})
            {
                test::require(std::isfinite(point.x) && std::isfinite(point.y) && point.x >= 0
                                  && point.x < previous.cols && point.y >= 0
                                  && point.y < previous.rows,
                              "Invalid tracked coordinate");
            }
            if (p.x > 25 && p.x < previous.cols - 25 && p.y > 25 && p.y < previous.rows - 25)
            {
                errors.push_back(cv::norm(q - p - cv::Point2f(3, 2)));
            }
        }
        test::require(errors.size() >= 20, "Insufficient interior matches");
        std::sort(errors.begin(), errors.end());
        test::require(errors[errors.size() / 2] < 0.5, "Median displacement error too large");
        auto reject = [&](const cv::Mat& a, const cv::Mat& b, int threshold)
        {
            matches.previous = {{1, 1}};
            matches.current = {{1, 1}};
            test::require(!vo::track_features(a, b, threshold, matches), "Invalid input accepted");
            test::require(matches.previous.empty() && matches.current.empty(), "Stale matches");
        };
        reject(cv::Mat(), current, 20);
        reject(previous, cv::Mat(), 20);
        reject(previous, current, 0);
        reject(previous, cv::Mat::zeros(120, 160, CV_8UC1), 20);
        reject(previous, cv::Mat::zeros(previous.size(), CV_8UC3), 20);
        const cv::Mat blank = cv::Mat::zeros(previous.size(), CV_8UC1);
        reject(blank, blank, 20);
        vo::FeatureTrackerConfig tracker_config;
        tracker_config.min_tracks = 50;
        tracker_config.max_tracks = 200;
        vo::FeatureTracker tracker(tracker_config);
        tracker.initialize(previous);
        test::require(tracker.active_count() >= 50 && tracker.active_count() <= 200,
                      "Persistent tracker initialization failed");
        vo::FeatureAnchor anchor;
        anchor.capture(tracker);
        vo::FeatureMatches first, second;
        test::require(tracker.advance(current, first), "First persistent tracking pair failed");
        cv::Mat third;
        cv::warpAffine(current, third, transform, current.size());
        test::require(tracker.advance(third, second), "Second persistent tracking pair failed");
        test::require(first.ids.size() == first.size() && second.ids.size() == second.size(),
                      "Missing feature IDs");
        std::unordered_map<std::uint64_t, cv::Point2f> endpoints;
        for (std::size_t i = 0; i < first.size(); ++i)
            endpoints.emplace(first.ids[i], first.current[i]);
        std::size_t surviving = 0;
        for (std::size_t i = 0; i < second.size(); ++i)
        {
            const auto found = endpoints.find(second.ids[i]);
            if (found != endpoints.end())
            {
                test::require(cv::norm(found->second - second.previous[i]) < 1e-6,
                              "A persistent ID changed its starting position");
                ++surviving;
            }
        }
        test::require(surviving >= 50, "Too few persistent IDs across adjacent pairs");

        // No pose was committed between the first and third images.
        const auto recovered = anchor.match(tracker);
        std::unordered_map<std::uint64_t, cv::Point2f> initial_points;
        for (std::size_t i = 0; i < first.size(); ++i)
        {
            initial_points.emplace(first.ids[i], first.previous[i]);
        }
        test::require(recovered.size() >= 50, "Anchor could not recover persistent correspondences");
        for (std::size_t i = 0; i < recovered.size(); ++i)
        {
            const auto found = initial_points.find(recovered.ids[i]);
            test::require(found != initial_points.end()
                              && cv::norm(found->second - recovered.previous[i]) < 1e-6,
                          "Rejected frame changed the reference coordinates");
        }
        anchor.capture(tracker);
        const auto refreshed = anchor.match(tracker);
        test::require(refreshed.size() == tracker.active_count(),
                      "Anchor did not include all active features");
        for (std::size_t i = 0; i < refreshed.size(); ++i)
        {
            test::require(cv::norm(refreshed.previous[i] - refreshed.current[i]) < 1e-6,
                          "Accepted frame did not refresh reference coordinates");
        }
        if (first.size() >= tracker_config.min_tracks)
        {
            test::require(surviving == second.size(), "Features replenished above threshold");
        }

        tracker.initialize(blank);
        test::require(tracker.active_count() == 0, "Blank image produced FAST points");
        test::require(!tracker.advance(previous, first) && first.size() == 0,
                      "Newly detected points appeared in the wrong frame pair");
        test::require(tracker.active_count() >= tracker_config.min_tracks,
                      "Tracker failed to replenish lost features");
        test::require(tracker.advance(current, second), "Tracker did not recover after replenishment");

        std::cout << "Feature tracking tests passed. Median error: " << errors[errors.size() / 2]
                  << " px\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
