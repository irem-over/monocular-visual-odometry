#include "vo/frame_metrics.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace
{

std::vector<std::string> fields(const std::string& line)
{
    std::stringstream input(line);
    std::vector<std::string> values;
    for (std::string field; std::getline(input, field, ',');)
    {
        values.push_back(field);
    }
    return values;
}

} // namespace

int main()
{
    try
    {
        test::TemporaryDirectory dir;
        const auto path = dir.path / "metrics.csv";

        vo::FrameMetrics valid;
        valid.frame = 1;
        valid.attempted_tracks = 100;
        valid.tracked = 80;
        valid.active_tracks = 120;
        valid.reference_tracks = 100;
        valid.matched = 80;
        valid.inliers = 60;
        valid.positive_depth_count = 55;
        valid.essential_valid = true;
        Eigen::Matrix3d E;
        E << 0.0, -1.0, 0.0, 1.0, 0.0, -2.0, 0.0, 2.0, 0.0;
        valid.essential_matrix = E;
        valid.pose_valid = true;
        valid.scale_valid = true;
        valid.applied = true;
        valid.mean_sampson_error_pixels_squared = 0.25;
        valid.scale = 1.2;
        valid.scale_inliers = 50;
        valid.mean_reprojection_error_pixels = 0.5;
        valid.local_landmarks = 90;
        valid.scale_eligible_points = 75;
        valid.scale_required_inliers = 19;
        valid.scale_best_consensus = 50;
        valid.load_ms = 10;
        valid.tracking_ms = 2;
        valid.pose_ms = 3;
        valid.scale_ms = 4;
        valid.update_ms = 1;
        valid.anchor_ms = 0.5;

        vo::FrameMetrics rejected;
        rejected.frame = 2;
        rejected.reference_frame = 1;
        rejected.scale_valid = false;
        rejected.rejection_reason = "essential";
        rejected.local_landmarks = 90;
        rejected.scale_eligible_points = 40;
        rejected.scale_required_inliers = 10;
        rejected.scale_best_consensus = 5;

        vo::FrameMetrics unit = valid;
        unit.frame = 3;
        unit.scale_valid.reset();
        unit.scale = 1.0;
        unit.scale_inliers.reset();
        unit.mean_reprojection_error_pixels.reset();
        unit.scale_eligible_points.reset();
        unit.scale_required_inliers.reset();
        unit.scale_best_consensus.reset();

        vo::save_frame_metrics(path, {valid, rejected, unit});

        std::ifstream input(path);
        std::string line;
        std::getline(input, line);
        const auto header = fields(line);
        test::require(header.size() == 41 && header.back() == "processing_ms",
                      "Incorrect CSV header");
        std::getline(input, line);
        const auto first = fields(line);
        test::require(first.size() == header.size(), "Incorrect valid row column count");
        test::require(first[4] == "0.8" && first[11] == "0.75", "Incorrect feature/inlier ratios");
        test::require(first[19] == "0.5" && first.back() == "10.5", "Incorrect reprojection/time");
        test::require(header[30] == "E00" && header[38] == "E22" &&
                          header[39] == "rejection_reason" && first[31] == "-1" &&
                          first[35] == "-2" && first[37] == "2" && first[39].empty(),
                      "Selected E must be serialized in row-major order");
        test::require(std::abs(valid.processing_ms() - 10.5) < 1e-12,
                      "Processing time includes loading or excludes a stage");

        std::getline(input, line);
        const auto second = fields(line);
        test::require(second.size() == header.size() && second[4].empty() && second[11].empty()
                          && second[14] == "0" && second[15] == "0" && second[19].empty(),
                      "Failed frame must have explicit flags and undefined metrics");

        for (std::size_t i = 30; i < 39; ++i)
        {
            test::require(second[i].empty(), "Rejected E must not contain fabricated values");
        }
        test::require(second[39] == "essential", "Rejection reason was not recorded");

        test::require(second[21] == "40" && second[22] == "10" && second[23] == "5",
                      "Rejected scale must preserve consensus diagnostics");
        std::getline(input, line);
        const auto third = fields(line);
        test::require(third.size() == header.size() && third[14].empty() && third[17] == "1"
                          && third[18].empty() && third[19].empty(),
                      "Unit mode must not claim a local scale or 3D reprojection estimate");
        test::require(!std::getline(input, line), "Unexpected extra rows");
        std::cout << "Frame metrics tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
