#include "dataset/pose.hpp"
#include "test_utils.hpp"
#include <iostream>

int main()
{
    try
    {
        test::TemporaryDirectory temp;
        const auto file = temp.path / "poses.txt";
        test::write_text(file, "1 0 0 0 0 1 0 0 0 0 1 0\n\n0 -1 0 2 1 0 0 3 0 0 1 4\n");
        const auto poses = dataset::load_ground_truth_poses(file.string());
        test::require(poses.size() == 2, "Incorrect pose count");
        test::require(poses[0].isApprox(Eigen::Matrix4d::Identity()), "Incorrect first pose");
        Eigen::Matrix4d expected;
        expected << 0, -1, 0, 2, 1, 0, 0, 3, 0, 0, 1, 4, 0, 0, 0, 1;
        test::require(poses[1].isApprox(expected), "Incorrect second pose");
        for (const auto* invalid :
             {"", "1 0 0\n", "1 0 0 0 0 1 0 0 0 0 1 0 extra\n", "nan 0 0 0 0 1 0 0 0 0 1 0\n"})
        {
            test::write_text(file, invalid);
            test::require_failure([&] { dataset::load_ground_truth_poses(file.string()); },
                                  "Invalid pose file accepted");
        }
        test::require_failure(
            [&] { dataset::load_ground_truth_poses((temp.path / "missing").string()); },
            "Missing file accepted");
        std::cout << "Pose tests passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
