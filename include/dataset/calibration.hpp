#pragma once

#include <string>
#include <Eigen/Dense>

namespace dataset
{
struct CameraCalibration
{
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    Eigen::Matrix3d intrinsic_matrix = Eigen::Matrix3d::Zero();
};

CameraCalibration load_camera_calibration(const std::string& file_path,
                                          const std::string& camera_id = "P0");
}
