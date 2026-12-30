cmake_minimum_required(VERSION 3.20)
project(monocular_visual_odometry LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

add_library(dataset_lib
    src/dataset/kitti_loader.cpp
    src/dataset/calibration.cpp
    src/dataset/pose.cpp
    src/dataset/kitti_dataset.cpp
    src/dataset/tum_dataset.cpp
)

target_include_directories(dataset_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}
)

target_link_libraries(dataset_lib PUBLIC
    ${OpenCV_LIBS}
    Eigen3::Eigen
)

add_library(vo_lib
    src/vo/baseline_vo.cpp
    src/vo/five_point_solver.cpp
    src/vo/essential_ransac.cpp
    src/vo/pose_recovery.cpp
    src/vo/feature_tracking.cpp
    src/vo/custom_vo.cpp
    src/vo/shared_vo.cpp
    src/vo/local_scale.cpp
    src/vo/frame_metrics.cpp
    src/vo/trajectory_output.cpp
)

target_link_libraries(vo_lib PUBLIC dataset_lib)

add_executable(monocular_vo src/main.cpp)
target_link_libraries(monocular_vo PRIVATE vo_lib)

add_executable(monocular_vo_custom src/custom_main.cpp)
target_link_libraries(monocular_vo_custom PRIVATE vo_lib)

add_executable(monocular_vo_rs src/rs_main.cpp)
target_link_libraries(monocular_vo_rs PRIVATE vo_lib)

add_executable(test_kitti_loader tests/test_kitti_loader.cpp)
target_link_libraries(test_kitti_loader PRIVATE dataset_lib)

add_executable(test_calibration tests/test_calibration.cpp)
target_link_libraries(test_calibration PRIVATE dataset_lib)

add_executable(test_pose tests/test_pose.cpp)
target_link_libraries(test_pose PRIVATE dataset_lib)

add_executable(test_kitti_dataset tests/test_kitti_dataset.cpp)
target_link_libraries(test_kitti_dataset PRIVATE dataset_lib)

add_executable(test_five_point_solver
    tests/test_five_point_solver.cpp
)
target_link_libraries(test_five_point_solver PRIVATE vo_lib)

add_executable(test_essential_ransac
    tests/test_essential_ransac.cpp
)
target_link_libraries(test_essential_ransac PRIVATE vo_lib)

add_executable(test_pose_recovery
    tests/test_pose_recovery.cpp
)
target_link_libraries(test_pose_recovery PRIVATE vo_lib)

add_executable(test_feature_tracking tests/test_feature_tracking.cpp)
target_link_libraries(test_feature_tracking PRIVATE vo_lib)

add_executable(test_pose_chaining tests/test_pose_chaining.cpp)
target_link_libraries(test_pose_chaining PRIVATE vo_lib)

add_executable(test_shared_vo tests/test_shared_vo.cpp)
target_link_libraries(test_shared_vo PRIVATE vo_lib)

add_executable(test_local_scale tests/test_local_scale.cpp)
target_link_libraries(test_local_scale PRIVATE vo_lib)

add_executable(test_frame_metrics tests/test_frame_metrics.cpp)
target_link_libraries(test_frame_metrics PRIVATE vo_lib)

add_executable(test_tum_dataset tests/test_tum_dataset.cpp)
target_link_libraries(test_tum_dataset PRIVATE dataset_lib)

add_executable(test_trajectory_output tests/test_trajectory_output.cpp)
target_link_libraries(test_trajectory_output PRIVATE vo_lib)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME test_kitti_loader COMMAND test_kitti_loader)
    add_test(NAME test_calibration COMMAND test_calibration)
    add_test(NAME test_pose COMMAND test_pose)
    add_test(NAME test_kitti_dataset COMMAND test_kitti_dataset)
    add_test(NAME test_five_point_solver COMMAND test_five_point_solver)
    add_test(NAME test_essential_ransac COMMAND test_essential_ransac)
    add_test(NAME test_pose_recovery COMMAND test_pose_recovery)
    add_test(NAME test_feature_tracking COMMAND test_feature_tracking)
    add_test(NAME test_pose_chaining COMMAND test_pose_chaining)
    add_test(NAME test_shared_vo COMMAND test_shared_vo)
    add_test(NAME test_local_scale COMMAND test_local_scale)
    add_test(NAME test_frame_metrics COMMAND test_frame_metrics)
    add_test(NAME test_tum_dataset COMMAND test_tum_dataset)
    add_test(NAME test_trajectory_output COMMAND test_trajectory_output)
endif()
