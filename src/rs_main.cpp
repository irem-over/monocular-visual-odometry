#include "dataset/tum_dataset.hpp"
#include "vo/baseline_vo.hpp"
#include "vo/frame_metrics.hpp"
#include "vo/shared_vo.hpp"
#include "vo/trajectory_output.hpp"
#include "vo/vo_utils.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/version.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace
{

struct Options
{
    std::string dataset = "kitti";
    std::filesystem::path root;
    std::string sequence;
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
        else if (key == "--dataset")
        {
            options.dataset = value;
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
        else if (key == "--scale-min-inlier-ratio")
        {
            options.config.scale.min_inlier_ratio = read_decimal(value);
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

    if (options.root.empty())
    {
        options.root = options.dataset == "tum" ? "data/tum" : "data/kitti";
    }
    if (options.sequence.empty())
    {
        options.sequence = options.dataset == "tum" ? "freiburg1_xyz" : "00";
    }
    if ((options.dataset != "kitti" && options.dataset != "tum")
        || (options.dataset == "tum" && options.sequence != "freiburg1_xyz"
            && options.sequence != "rgbd_dataset_freiburg1_xyz")
        || (options.version != "v1" && options.version != "v2" && options.version != "compare")
        || (options.scale_mode != "local" && options.scale_mode != "unit")
        || options.config.scale.min_points < 5
        || options.config.scale.min_points > options.config.tracking.max_tracks
        || options.config.scale.min_parallax_degrees <= 0.0
        || options.config.scale.min_parallax_degrees >= 90.0
        || options.config.scale.max_reprojection_error_pixels <= 0.0
        || options.config.scale.min_inlier_ratio <= 0.0 || options.config.scale.min_inlier_ratio > 1.0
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

template <typename Action>
double measure_ms(Action&& action)
{
    const auto start = std::chrono::steady_clock::now();
    action();
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start).count();
}

struct SolverMeasurement
{
    vo::RelativePose pose;
    vo::ScaleUpdate scale;
    bool scale_valid = false;
    bool applied = false;
    double pose_ms = 0.0;
    double scale_ms = 0.0;
    double update_ms = 0.0;
};

struct Trajectory
{
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    std::vector<Eigen::Matrix4d> poses{Eigen::Matrix4d::Identity()};
    vo::LandmarkMap landmarks;
    std::vector<vo::FrameMetrics> metrics;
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

    void append_local(const vo::RelativePose& pose, bool scale_valid, bool accept,
                      vo::ScaleUpdate& update)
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
    }

    void save(const std::filesystem::path& output_dir, const std::string& version,
              bool use_local_scale, std::span<const double> timestamps) const
    {
        const auto directory = output_dir / version;
        std::filesystem::create_directories(directory);
        const auto path = directory / (version + ".txt");
        if (!timestamps.empty())
        {
            vo::save_tum_trajectory(poses, timestamps, path);
        }
        else if (!vo::save_kitti_trajectory(poses, path))
        {
            throw std::runtime_error("Failed to save trajectory: " + path.string());
        }
        std::cout << path << " | Successful pairs: " << successful_pairs << '/' << poses.size() - 1
                  << " | Saved poses: " << poses.size() << '\n';
        auto metrics_path = path;
        metrics_path.replace_filename(path.stem().string() + "_metrics.csv");
        vo::save_frame_metrics(metrics_path, metrics);
        std::cout << "  Frame metrics: " << metrics_path << '\n';
        if (!use_local_scale)
        {
            return;
        }
        const auto ply_path = directory / "local_landmarks.ply";
        vo::save_local_landmarks_ply(landmarks, poses.back(), ply_path);
        std::cout << "  Local point cloud: " << ply_path << '\n';
        std::cout << "  Valid scale proposals: " << valid_scale_proposals
                  << " | Scale initialized: " << (successful_pairs > 0 ? "yes" : "no")
                  << " | Transferred scales: " << transferred_scales
                  << " | Local landmarks: " << landmarks.size() << '\n';
        if (!metrics.empty() && successful_pairs == 0)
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

void save_run_config(const Options& options, std::size_t frames, const Eigen::Matrix3d& K,
                     std::span<const double> distortion)
{
    const auto path = options.output_dir / "run_config.txt";
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    const auto& config = options.config;
    out << "dataset=" << options.dataset << '\n'
        << "root=" << std::filesystem::absolute(options.root).lexically_normal().string() << '\n'
        << "sequence=" << options.sequence << '\n'
        << "version=" << options.version << '\n'
        << "scale_mode=" << options.scale_mode << '\n'
        << "requested_frames=" << config.max_frames << '\n'
        << "actual_frames=" << frames << '\n'
        << "fast_threshold=" << config.tracking.fast_threshold << '\n'
        << "min_tracks=" << config.tracking.min_tracks << '\n'
        << "max_tracks=" << config.tracking.max_tracks << '\n'
        << "min_inliers=" << config.ransac.min_inliers << '\n'
        << "ransac_threshold_px=" << config.threshold_pixels << '\n'
        << "ransac_iterations=" << config.ransac.max_iterations << '\n'
        << "confidence=" << config.confidence << '\n'
        << "seed=" << config.ransac.random_seed << '\n'
        << "scale_min_points=" << config.scale.min_points << '\n'
        << "scale_min_parallax_deg=" << config.scale.min_parallax_degrees << '\n'
        << "scale_max_error_px=" << config.scale.max_reprojection_error_pixels << '\n'
        << "scale_min_inlier_ratio=" << config.scale.min_inlier_ratio << '\n'
        << "opencv_version=" << CV_VERSION << '\n'
        << "opencv_threads=" << cv::getNumThreads() << '\n'
        << "eigen_version=" << EIGEN_WORLD_VERSION << '.' << EIGEN_MAJOR_VERSION
        << '.' << EIGEN_MINOR_VERSION << '\n'
        << "K=";
    for (int row = 0; row < 3; ++row)
    {
        for (int col = 0; col < 3; ++col)
        {
            if (row != 0 || col != 0)
            {
                out << ',';
            }
            out << K(row, col);
        }
    }
    out << '\n' << "trajectory_format=" << options.dataset << '\n';
    if (!distortion.empty())
    {
        out << "rgb_distortion=";
        for (std::size_t i = 0; i < distortion.size(); ++i)
        {
            if (i != 0)
            {
                out << ',';
            }
            out << distortion[i];
        }
        out << '\n';
    }
    out.close();
    if (!out)
    {
        throw std::runtime_error("Failed to save run configuration: " + path.string());
    }
}

void record_metrics(Trajectory& trajectory, const vo::FrameMetrics& common,
                    const SolverMeasurement& measurement, bool use_local_scale)
{
    auto metrics = common;
    const auto& pose = measurement.pose;
    metrics.essential_valid = pose.essential.success;
    metrics.inliers = pose.essential.inlier_count;
    metrics.positive_depth_count = pose.positive_depth_count;
    metrics.pose_valid = pose.success;
    metrics.applied = measurement.applied;
    if (pose.essential.success)
    {
        metrics.essential_matrix = pose.essential.essential_matrix;
    }
    if (!measurement.applied)
    {
        if (!pose.essential.success)
        {
            metrics.rejection_reason = "essential";
        }
        else if (!pose.success)
        {
            metrics.rejection_reason = "pose";
        }
        else if (use_local_scale && !measurement.scale_valid)
        {
            metrics.rejection_reason = "scale";
        }
        else
        {
            metrics.rejection_reason = "paired_scale";
        }
    }
    if (metrics.inliers > 0 && std::isfinite(pose.essential.mean_sampson_error))
    {
        metrics.mean_sampson_error_pixels_squared = pose.essential.mean_sampson_error;
    }
    if (use_local_scale)
    {
        metrics.scale_valid = measurement.scale_valid;
        if (pose.success)
        {
            metrics.scale_eligible_points = measurement.scale.eligible_points;
            metrics.scale_required_inliers = measurement.scale.required_inliers;
            metrics.scale_best_consensus = measurement.scale.best_consensus;
        }
        if (measurement.scale_valid)
        {
            metrics.scale = measurement.scale.scale;
            metrics.scale_inliers = measurement.scale.inlier_count;
            metrics.mean_reprojection_error_pixels =
                measurement.scale.mean_reprojection_error_pixels;
        }
    }
    else if (measurement.applied)
    {
        metrics.scale = 1.0;
    }

    metrics.local_landmarks = trajectory.landmarks.size();
    metrics.pose_ms = measurement.pose_ms;
    metrics.scale_ms = measurement.scale_ms;
    metrics.update_ms = measurement.update_ms;
    trajectory.metrics.push_back(metrics);
}

void run_sequence(const Options& options, dataset::ImageSequence& sequence,
                  const Eigen::Matrix3d& K, std::span<const double> timestamps = {},
                  std::span<const double> distortion = {})
{
    vo::FeatureTracker tracker(options.config.tracking);
    const std::size_t total_frames = sequence.get_frame_count();
    const std::size_t frames = options.config.max_frames == 0
                                   ? total_frames
                                   : std::min(options.config.max_frames, total_frames);
    if (frames == 0 || (!timestamps.empty() && timestamps.size() != total_frames))
    {
        throw std::runtime_error("Invalid dataset frame count");
    }
    if (!timestamps.empty())
    {
        timestamps = timestamps.first(frames);
    }

    cv::Mat map_x, map_y;
    if (!distortion.empty())
    {
        const cv::Matx33d camera(K(0, 0), K(0, 1), K(0, 2), K(1, 0), K(1, 1), K(1, 2),
                                K(2, 0), K(2, 1), K(2, 2));
        const std::vector<double> coefficients(distortion.begin(), distortion.end());
        cv::initUndistortRectifyMap(camera, coefficients, cv::Mat(), camera, cv::Size(640, 480),
                                    CV_32FC1, map_x, map_y);
    }
    const auto read_frame = [&](cv::Mat& gray)
    {
        if (!vo::detail::read_next_gray_frame(sequence, gray))
        {
            return false;
        }
        if (!map_x.empty())
        {
            if (gray.size() != map_x.size())
            {
                throw std::runtime_error("Freiburg 1 RGB images must be 640 x 480");
            }
            cv::Mat undistorted;
            cv::remap(gray, undistorted, map_x, map_y, cv::INTER_LINEAR);
            gray = std::move(undistorted);
        }
        return true;
    };

    cv::Mat gray;
    if (!read_frame(gray))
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
        vo::FrameMetrics common;
        common.frame = frame;
        common.reference_frame = use_local_scale ? reference_frame : frame - 1;
        common.load_ms = measure_ms([&]
        {
            if (!read_frame(gray))
            {
                throw std::runtime_error("Cannot read frame " + std::to_string(frame));
            }
        });

        vo::FeatureMatches matches;
        common.tracking_ms = measure_ms([&]
        {
            tracker.advance(gray, matches);
            common.attempted_tracks = matches.attempted_count;
            common.tracked = matches.size();
            common.active_tracks = tracker.active_count();
            if (use_local_scale)
            {
                matches = anchor.match(tracker);
            }
            common.reference_tracks = matches.attempted_count;
            common.matched = matches.size();
        });
        matched += matches.size();

        SolverMeasurement measurement1, measurement2;
        const auto estimate = [&](Trajectory& trajectory, vo::SolverVersion version,
                                  SolverMeasurement& measurement)
        {
            measurement.pose_ms = measure_ms([&]
            {
                vo::estimate_relative_pose(matches, K, version, options.config, measurement.pose);
            });
            if (use_local_scale)
            {
                measurement.scale_ms = measure_ms([&]
                {
                    measurement.scale_valid = trajectory.propose_scale(
                        matches, K, measurement.pose, options.config.scale, measurement.scale);
                });
            }
        };

        // Alternate solver order to reduce systematic cache/order effects.
        if (run_v2 && frame % 2 == 0)
        {
            estimate(v2, vo::SolverVersion::V2, measurement2);
        }
        if (run_v1)
        {
            estimate(v1, vo::SolverVersion::V1, measurement1);
        }
        if (run_v2 && frame % 2 != 0)
        {
            estimate(v2, vo::SolverVersion::V2, measurement2);
        }

        // Synchronized local-scale acceptance preserves identical references.
        const bool accept_local = (!run_v1 || measurement1.scale_valid)
                                  && (!run_v2 || measurement2.scale_valid);
        const auto commit = [&](Trajectory& trajectory, SolverMeasurement& measurement)
        {
            measurement.applied = use_local_scale ? accept_local : measurement.pose.success;
            measurement.update_ms = measure_ms([&]
            {
                if (use_local_scale)
                {
                    trajectory.append_local(measurement.pose, measurement.scale_valid,
                                            measurement.applied, measurement.scale);
                }
                else
                {
                    trajectory.append(measurement.pose, measurement.applied, 1.0);
                }
            });
        };
        if (run_v1)
        {
            commit(v1, measurement1);
        }
        if (run_v2)
        {
            commit(v2, measurement2);
        }
        if (use_local_scale && accept_local)
        {
            common.anchor_ms = measure_ms([&]
            {
                anchor.capture(tracker);
                reference_frame = frame;
            });
        }

        if (run_v1)
        {
            record_metrics(v1, common, measurement1, use_local_scale);
        }
        if (run_v2)
        {
            record_metrics(v2, common, measurement2, use_local_scale);
        }

        if (measurement1.pose.success && measurement2.pose.success)
        {
            const auto difference =
                vo::compare_relative_poses(measurement1.pose, measurement2.pose);
            totals.essential_similarity += difference.essential_similarity;
            totals.rotation_degrees += difference.rotation_degrees;
            totals.translation_degrees += difference.translation_degrees;
            ++compared;
        }
    }

    std::filesystem::create_directories(options.output_dir);
    save_run_config(options, frames, K, distortion);
    if (run_v1)
    {
        v1.save(options.output_dir, "v1", use_local_scale, timestamps);
    }
    if (run_v2)
    {
        v2.save(options.output_dir, "v2", use_local_scale, timestamps);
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

void run(const Options& options)
{
    if (options.dataset == "kitti")
    {
        dataset::KittiDataset input(options.root, options.sequence);
        run_sequence(options, input.get_image_sequence(), input.get_calibration().intrinsic_matrix);
        return;
    }

    auto directory = options.root;
    const auto standard = options.root / "rgbd_dataset_freiburg1_xyz";
    const auto short_name = options.root / "freiburg1_xyz";
    if (std::filesystem::is_directory(standard))
    {
        directory = standard;
    }
    else if (std::filesystem::is_directory(short_name))
    {
        directory = short_name;
    }
    dataset::TumDataset input(directory);
    run_sequence(options, input.get_image_sequence(), input.get_calibration().intrinsic_matrix,
                 input.get_timestamps(), input.get_distortion());
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc == 2 && std::string_view(argv[1]) == "--help")
    {
        std::cout << "monocular_vo_rs --version v1|v2|compare --dataset kitti|tum --root PATH "
                     "--sequence ID --output-dir PATH --frames N (0 = all) "
                     "--fast-threshold N --min-tracks N --max-tracks N --min-inliers N "
                     "--ransac-threshold-px PX --ransac-iterations N --confidence P --seed N "
                     "--scale-mode local|unit --scale-min-points N --scale-min-parallax-deg DEG "
                     "--scale-max-error-px PX --scale-min-inlier-ratio RATIO\n"
                     "TUM: freiburg1_xyz RGB images only; root is the sequence or RGB folder.\n"
                     "Outputs: v1/ and v2/ subdirectories; local mode also exports PLY.\n";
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
