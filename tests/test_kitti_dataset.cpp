#include "dataset/kitti_dataset.hpp"
#include "test_utils.hpp"
#include <iostream>

int main()
{
    try
    {
        test::TemporaryDirectory temp;
        const auto sequence = temp.path / "sequences/00";
        const auto images = sequence / "image_0";
        const auto poses = temp.path / "poses/00.txt";
        test::fs::create_directories(images);
        test::fs::create_directories(poses.parent_path());
        test::write_text(sequence / "calib.txt", "P0: 700 0 320 0 0 710 240 0 0 0 1 0\n");
        const std::string pose = "1 0 0 0 0 1 0 0 0 0 1 0\n";
        test::write_text(poses, pose + pose);
        for (const auto* name : {"000000.png", "000001.png"})
        {
            test::require(
                cv::imwrite((images / name).string(), cv::Mat(8, 12, CV_8UC1, cv::Scalar(30))),
                "Could not write image");
        }
        dataset::KittiDataset data(temp.path);
        test::require(data.get_total_frames() == 2 && data.get_ground_truth_poses().size() == 2
                          && data.get_image_sequence().get_frame_count() == 2,
                      "Incorrect dataset counts");
        test::require(data.get_calibration().fx == 700, "Incorrect calibration");
        cv::Mat frame;
        test::require(data.get_image_sequence().get_next_frame(frame) && frame.type() == CV_8UC1,
                      "Could not read dataset frame");
        test::write_text(poses, pose);
        test::require_failure([&] { dataset::KittiDataset invalid(temp.path); },
                              "Frame count mismatch accepted");
        test::fs::remove(poses);
        test::require_failure([&] { dataset::KittiDataset invalid(temp.path); },
                              "Missing poses accepted");
        test::require_failure([&] { dataset::KittiDataset invalid(temp.path, "99"); },
                              "Missing sequence accepted");
        std::cout << "KITTI dataset tests passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
