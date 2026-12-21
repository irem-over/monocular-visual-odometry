#include "vo/baseline_vo.hpp"
#include "vo/custom_vo.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    const std::filesystem::path dataset_root =
        (argc > 1) ? argv[1] : "data/kitti";
    const std::string sequence_id =
        (argc > 2) ? argv[2] : "00";

    const std::filesystem::path output_path =
        (argc > 3) ? argv[3]
                   : "results/sequence_" + sequence_id + "_custom.txt";

    // Default to a 100-frame smoke run. Pass 0 as the fourth argument for all frames.
    vo::CustomVOConfig config;
    config.max_frames = (argc > 4) ? std::stoull(argv[4]) : 100;

    config.sampson_threshold =
    (argc > 5) ? std::stod(argv[5]) : config.sampson_threshold;

    config.use_opencv_essential =
        (argc > 6) && (std::string(argv[6]) == "opencv");

    config.use_opencv_pose_recovery =
        (argc > 7) && (std::string(argv[7]) == "opencv");

    try {
        dataset::KittiDataset kitti_dataset(dataset_root, sequence_id);

        std::cout << "Custom VO | Sequence: " << sequence_id << '\n';
        std::cout << "Dataset frames: " << kitti_dataset.get_total_frames() << '\n';
        std::cout << "Frames to process: "
                  << (config.max_frames == 0 ? kitti_dataset.get_total_frames()
                                             : std::min(config.max_frames, kitti_dataset.get_total_frames()))
                  << '\n';

        const vo::CustomVOResult result =
            vo::run_custom_vo(kitti_dataset, config);

        if (!vo::save_kitti_trajectory(result.poses, output_path)) {
            std::cerr << "Failed to save trajectory.\n";
            return 1;
        }

        std::cout << "Attempted pairs: " << result.attempted_pairs << '\n';
        std::cout << "Successful pairs: " << result.successful_pairs << '\n';
        std::cout << "Skipped pairs: " << result.skipped_pairs << '\n';
        std::cout << "Total RANSAC inliers: " << result.total_inliers << '\n';
        std::cout << "Saved poses: " << result.poses.size() << '\n';
        std::cout << "Trajectory: " << output_path << '\n';
    } catch (const std::exception& exception) {
        std::cerr << "Custom VO failed: " << exception.what() << '\n';
        return 1;
    }

    return 0;
}
