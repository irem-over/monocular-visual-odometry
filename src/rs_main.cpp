#include "vo/baseline_vo.hpp"
#include "vo/shared_vo.hpp"
#include "vo/vo_utils.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace
{

struct Options
{
    std::filesystem::path root = "data/kitti";
    std::string sequence = "00";
    std::filesystem::path output_dir = "results/rs";
    std::string version = "compare";
    std::string scale_mode = "local";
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
        else if (key == "--scale-mode")
        {
            options.scale_mode = value;
        }
        else if (key == "--scale-min-points")
        {
            options.config.scale.min_points = read_number<std::size_t>(value);
        }
        else if (key == "--scale-min-parallax-deg")
        {
            options.config.scale.min_parallax_degrees = read_decimal(value);
        }
        else if (key == "--scale-max-error-px")
        {
            options.config.scale.max_reprojection_error_pixels = read_decimal(value);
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
        || (options.scale_mode != "local" && options.scale_mode != "unit")
        || options.config.scale.min_points < 5
        || options.config.scale.min_points > options.config.tracking.max_tracks
        || options.config.scale.min_parallax_degrees <= 0.0
        || options.config.scale.min_parallax_degrees >= 90.0
        || options.config.scale.max_reprojection_error_pixels <= 0.0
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

struct FrameStatus
{
    std::size_t frame;
    std::size_t reference_frame;
    bool pose_valid;
    bool scale_valid;
    bool applied;
    double scale;
    std::size_t scale_inliers;
    double mean_reprojection_error_pixels;
    std::size_t landmarks;
};

struct Trajectory
{
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    std::vector<Eigen::Matrix4d> poses{Eigen::Matrix4d::Identity()};
    vo::LandmarkMap landmarks;
    std::vector<FrameStatus> statuses;
    std::size_t successful_pairs = 0;
    std::size_t valid_scale_proposals = 0;
    std::size_t transferred_scales = 0;
    double min_scale = std::numeric_limits<double>::infinity();
    double max_scale = 0.0;
    double total_scale = 0.0;

    bool propose_scale(const vo::FeatureMatches& matches, const Eigen::Matrix3d& K,
                       const vo::RelativePose& pose, const vo::ScaleConfig& config,
                       vo::ScaleUpdate& update) const
    {
        if (!pose.success || matches.ids.size() != matches.size()
            || pose.essential.inlier_mask.size() != matches.size())
        {
            return false;
        }
        std::vector<vo::ScaleObservation> observations;
        observations.reserve(pose.essential.inlier_count);
        for (std::size_t i = 0; i < matches.size(); ++i)
        {
            if (pose.essential.inlier_mask[i])
            {
                const auto p = matches.previous[i];
                const auto q = matches.current[i];
                observations.push_back({matches.ids[i], {p.x, p.y}, {q.x, q.y}});
            }
        }
        return vo::estimate_local_scale(landmarks, observations, K, pose.rotation, pose.translation,
                                        config, update);
    }

    void append(const vo::RelativePose& pose, bool accept, double scale)
    {
        if (accept)
        {
            vo::detail::update_world_pose(rotation, translation, pose.rotation,
                                          scale * pose.translation);
            ++successful_pairs;
        }
        poses.push_back(vo::detail::make_pose_matrix(rotation, translation));
    }

    void append_local(std::size_t frame, std::size_t reference_frame, const vo::RelativePose& pose,
                      bool scale_valid, bool accept, vo::ScaleUpdate&& update)
    {
        if (scale_valid)
        {
            ++valid_scale_proposals;
        }
        append(pose, accept, update.scale);
        if (accept)
        {
            if (!landmarks.empty())
            {
                ++transferred_scales;
                min_scale = std::min(min_scale, update.scale);
                max_scale = std::max(max_scale, update.scale);
                total_scale += update.scale;
            }
            landmarks = std::move(update.landmarks);
        }
        statuses.push_back({frame, reference_frame, pose.success, scale_valid, accept,
                            update.scale, update.inlier_count,
                            update.mean_reprojection_error_pixels, landmarks.size()});
    }

    void save(const std::filesystem::path& path, bool use_local_scale) const
    {
        if (!vo::save_kitti_trajectory(poses, path))
        {
            throw std::runtime_error("Failed to save trajectory: " + path.string());
        }
        std::cout << path << " | Successful pairs: " << successful_pairs << '/' << poses.size() - 1
                  << " | Saved poses: " << poses.size() << '\n';
        if (!use_local_scale)
        {
            return;
        }
        auto status_path = path;
        status_path.replace_filename(path.stem().string() + "_status.csv");
        std::ofstream output(status_path);
        output << "frame,reference_frame,pose_valid,scale_valid,applied,scale,scale_inliers,"
                  "mean_reprojection_error_px,local_landmarks\n";
        output << std::setprecision(12);
        for (const auto& status : statuses)
        {
            output << status.frame << ',' << status.reference_frame << ',' << status.pose_valid
                   << ',' << status.scale_valid << ',' << status.applied << ',';
            if (status.scale_valid)
            {
                output << status.scale << ',' << status.scale_inliers << ','
                       << status.mean_reprojection_error_pixels;
            }
            else
            {
                output << ",,";
            }
            output << ',' << status.landmarks << '\n';
        }
        if (!output)
        {
            throw std::runtime_error("Failed to save frame status: " + status_path.string());
        }
        std::cout << "  Valid scale proposals: " << valid_scale_proposals
                  << " | Scale initialized: " << (successful_pairs > 0 ? "yes" : "no")
                  << " | Transferred scales: " << transferred_scales
                  << " | Local landmarks: " << landmarks.size() << '\n';
        if (!statuses.empty() && successful_pairs == 0)
        {
            std::cerr << "Warning: no valid scale initialization for " << path << '\n';
        }
        if (transferred_scales > 0)
        {
            std::cout << "  Transferred scale min/mean/max: " << min_scale << '/'
                      << total_scale / transferred_scales << '/' << max_scale << '\n';
        }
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
    const bool use_local_scale = options.scale_mode == "local";
    vo::FeatureAnchor anchor;
    anchor.capture(tracker);
    std::size_t reference_frame = 0;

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
        if (use_local_scale)
        {
            matches = anchor.match(tracker);
        }
        matched += matches.size();
        vo::RelativePose pose1, pose2;
        if (run_v1)
        {
            vo::estimate_relative_pose(matches, K, vo::SolverVersion::V1, options.config, pose1);
        }
        if (run_v2)
        {
            vo::estimate_relative_pose(matches, K, vo::SolverVersion::V2, options.config, pose2);
        }
        if (use_local_scale)
        {
            vo::ScaleUpdate update1, update2;
            const bool valid1 =
                run_v1 && v1.propose_scale(matches, K, pose1, options.config.scale, update1);
            const bool valid2 =
                run_v2 && v2.propose_scale(matches, K, pose2, options.config.scale, update2);
            // Synchronize acceptance in compare mode so both solvers keep the same reference.
            const bool accept = (!run_v1 || valid1) && (!run_v2 || valid2);
            if (run_v1)
            {
                v1.append_local(frame, reference_frame, pose1, valid1, accept, std::move(update1));
            }
            if (run_v2)
            {
                v2.append_local(frame, reference_frame, pose2, valid2, accept, std::move(update2));
            }
            if (accept)
            {
                anchor.capture(tracker);
                reference_frame = frame;
            }
        }
        else
        {
            if (run_v1)
            {
                v1.append(pose1, pose1.success, 1.0);
            }
            if (run_v2)
            {
                v2.append(pose2, pose2.success, 1.0);
            }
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
        v1.save(options.output_dir / "v1.txt", use_local_scale);
    }
    if (run_v2)
    {
        v2.save(options.output_dir / "v2.txt", use_local_scale);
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
                     "--ransac-threshold-px PX --ransac-iterations N --confidence P --seed N "
                     "--scale-mode local|unit --scale-min-points N --scale-min-parallax-deg DEG "
                     "--scale-max-error-px PX\n";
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
