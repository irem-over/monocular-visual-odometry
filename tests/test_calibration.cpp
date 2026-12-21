#include "dataset/calibration.hpp"
#include "test_utils.hpp"
#include <iostream>

int main()
{
    try
    {
        test::TemporaryDirectory temp;
        const auto file = temp.path / "calib.txt";
        test::write_text(file,
                         "P1: 1 0 0 0 0 1 0 0 0 0 1 0\nP0: 700 0 320 0 0 710 240 0 0 0 1 0\n");
        const auto calibration = dataset::load_camera_calibration(file.string());
        Eigen::Matrix3d expected;
        expected << 700, 0, 320, 0, 710, 240, 0, 0, 1;
        test::require(calibration.intrinsic_matrix.isApprox(expected),
                      "Incorrect intrinsic matrix");
        test::require(calibration.fx == 700 && calibration.fy == 710 && calibration.cx == 320
                          && calibration.cy == 240,
                      "Incorrect intrinsic parameters");
        test::require_failure([&] { dataset::load_camera_calibration(file.string(), "P2"); },
                              "Missing camera accepted");
        for (const auto* invalid : {"P0: 1 2\n", "P0: 0 0 320 0 0 710 240 0 0 0 1 0\n",
                                    "P0: 700 0 320 0 0 710 240 0 0 0 1 0 extra\n",
                                    "P0: nan 0 320 0 0 710 240 0 0 0 1 0\n"})
        {
            test::write_text(file, invalid);
            test::require_failure([&] { dataset::load_camera_calibration(file.string()); },
                                  "Invalid calibration accepted");
        }
        test::require_failure(
            [&] { dataset::load_camera_calibration((temp.path / "missing").string()); },
            "Missing file accepted");
        std::cout << "Calibration tests passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
