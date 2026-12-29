#include "vo/baseline_vo.hpp"
#include "vo/shared_vo.hpp"
#include "vo/vo_utils.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{

struct Options
{
    std::filesystem::path root = "data/kitti";
    std::string sequence = "00";
    std::filesystem::path output_dir = "results/rs";
    std::string version = "compare";
    vo::SharedVOConfig config;
};

template <typename T>
T read_number(std::string_view value)
{
    T number{};
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
    if (error != std::errc{} || end != value.data() + value.size())
    {
        throw std::invalid_argument("Invalid numeric argument: " + std::string(value));
    }
    return number;
}

// std::stod is used for floating-point parsing across supported C++20 standard libraries.
double read_decimal(const std::string& value)
{
    std::size_t used = 0;
    const double parsed = std::stod(value, &used);
    if (used != value.size() || !std::isfinite(parsed))
    {
        throw std::invalid_argument("Invalid numeric argument: " + value);
    }
    return parsed;
}

Options parse_options(int argc, char* argv[])
{
    Options options;
    for (int i = 1; i < argc; i += 2)
    {
        if (i + 1 >= argc)
        {
            throw std::invalid_argument("Missing value for " + std::string(argv[i]));
        }
        const std::string key = argv[i];
        const std::string value = argv[i + 1];

        if (key == "--version")
        {
            options.version = value;
        }
        else if (key == "--dataset" && value == "kitti")
        {
            continue;
        }
        else if (key == "--root")
        {
            options.root = value;
        }
        else if (key == "--sequence")
        {
            options.sequence = value;
        }
        else if (key == "--output-dir")
        {
            options.output_dir = value;
        }
        else if (key == "--frames")
        {
            options.config.max_frames = read_number<std::size_t>(value);
        }
        else if (key == "--fast-threshold")
        {
            options.config.tracking.fast_threshold = read_number<int>(value);
        }
        else if (key == "--min-tracks")
        {
            options.config.tracking.min_tracks = read_number<std::size_t>(value);
        }
        else if (key == "--max-tracks")
        {
            options.config.tracking.max_tracks = read_number<std::size_t>(value);
        }
        else if (key == "--min-inliers")
        {
            options.config.ransac.min_inliers = read_number<std::size_t>(value);
        }
        else if (key == "--ransac-threshold-px")
        {
            options.config.threshold_pixels = read_decimal(value);
        }
        else if (key == "--ransac-iterations")
        {
            options.config.ransac.max_iterations = read_number<int>(value);
        }
        else if (key == "--confidence")
        {
            options.config.confidence = read_decimal(value);
        }
        else if (key == "--seed")
        {
            options.config.ransac.random_seed = read_number<std::uint32_t>(value);
        }
        else
        {
            throw std::invalid_argument("Unknown option or unsupported dataset: " + key);
        }
    }

    if ((options.version != "v1" && options.version != "v2" && options.version != "compare")
        || options.sequence.empty() || options.root.empty() || options.output_dir.empty()
        || options.config.ransac.min_inliers < 5
        || options.config.ransac.min_inliers > options.config.tracking.max_tracks
        || options.config.tracking.max_tracks > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || options.config.ransac.max_iterations <= 0 || options.config.threshold_pixels <= 0.0
        || options.config.confidence <= 0.0 || options.config.confidence >= 1.0)
    {
        throw std::invalid_argument("Invalid shared VO configuration");
    }
    return options;
}

struct Trajectory
{
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    std::vector<Eigen::Matrix4d> poses{Eigen::Matrix4d::Identity()};
    std::size_t successful_pairs = 0;

    void append(const vo::RelativePose& pose)
    {
        if (pose.success)
        {
            vo::detail::update_world_pose(rotation, translation, pose.rotation, pose.translation);
            ++successful_pairs;
        }
        poses.push_back(vo::detail::make_pose_matrix(rotation, translation));
    }

    void save(const std::filesystem::path& path) const
    {
        if (!vo::save_kitti_trajectory(poses, path))
        {
            throw std::runtime_error("Failed to save trajectory: " + path.string());
        }
        std::cout << path << " | Successful pairs: " << successful_pairs << '/' << poses.size() - 1
                  << " | Saved poses: " << poses.size() << '\n';
    }
};

void run(const Options& options)
{
    vo::FeatureTracker tracker(options.config.tracking);
    dataset::KittiDataset dataset(options.root, options.sequence);
    auto& sequence = dataset.get_image_sequence();
    const auto& K = dataset.get_calibration().intrinsic_matrix;
    const std::size_t frames = options.config.max_frames == 0
                                   ? dataset.get_total_frames()
                                   : std::min(options.config.max_frames, dataset.get_total_frames());
    if (frames == 0)
    {
        throw std::runtime_error("Dataset contains no frames");
    }

    cv::Mat gray;
    if (!vo::detail::read_next_gray_frame(sequence, gray))
    {
        throw std::runtime_error("Cannot read first frame");
    }
    tracker.initialize(gray);

    Trajectory v1, v2;
    const bool run_v1 = options.version != "v2";
    const bool run_v2 = options.version != "v1";
    vo::PoseDifference totals;
    std::size_t compared = 0;
    std::size_t matched = 0;

    for (std::size_t frame = 1; frame < frames; ++frame)
    {
        if (!vo::detail::read_next_gray_frame(sequence, gray))
        {
            throw std::runtime_error("Cannot read frame " + std::to_string(frame));
        }

        vo::FeatureMatches matches;
        tracker.advance(gray, matches);
        matched += matches.size();
        vo::RelativePose pose1, pose2;
        if (run_v1)
        {
            vo::estimate_relative_pose(matches, K, vo::SolverVersion::V1, options.config, pose1);
            v1.append(pose1);
        }
        if (run_v2)
        {
            vo::estimate_relative_pose(matches, K, vo::SolverVersion::V2, options.config, pose2);
            v2.append(pose2);
        }
        if (pose1.success && pose2.success)
        {
            const auto difference = vo::compare_relative_poses(pose1, pose2);
            totals.essential_similarity += difference.essential_similarity;
            totals.rotation_degrees += difference.rotation_degrees;
            totals.translation_degrees += difference.translation_degrees;
            ++compared;
        }
    }

    std::filesystem::create_directories(options.output_dir);
    if (run_v1)
    {
        v1.save(options.output_dir / "v1.txt");
    }
    if (run_v2)
    {
        v2.save(options.output_dir / "v2.txt");
    }
    std::cout << "Matched observations: " << matched << '\n';
    if (run_v1 && run_v2)
    {
        std::cout << "Compared valid pairs: " << compared << '/' << frames - 1 << '\n';
        if (compared > 0)
        {
            std::cout << "Mean E similarity: " << totals.essential_similarity / compared << '\n'
                      << "Mean R difference (deg): " << totals.rotation_degrees / compared << '\n'
                      << "Mean t direction difference (deg): "
                      << totals.translation_degrees / compared << '\n';
        }
    }
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc == 2 && std::string_view(argv[1]) == "--help")
    {
        std::cout << "monocular_vo_rs --version v1|v2|compare --dataset kitti --root PATH "
                     "--sequence ID --output-dir PATH --frames N (0 = all) "
                     "--fast-threshold N --min-tracks N --max-tracks N --min-inliers N "
                     "--ransac-threshold-px PX --ransac-iterations N --confidence P --seed N\n";
        return 0;
    }
    try
    {
        run(parse_options(argc, argv));
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Shared VO failed: " << error.what() << '\n';
        return 1;
    }
}
