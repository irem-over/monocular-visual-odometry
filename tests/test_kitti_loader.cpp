#include "dataset/kitti_loader.hpp"
#include "test_utils.hpp"
#include <iostream>

int main()
{
    try
    {
        test::TemporaryDirectory temp;
        test::require(cv::imwrite((temp.path / "000001.png").string(),
                                  cv::Mat(8, 12, CV_8UC1, cv::Scalar(90))),
                      "Could not write image");
        test::require(cv::imwrite((temp.path / "000000.png").string(),
                                  cv::Mat(8, 12, CV_8UC1, cv::Scalar(30))),
                      "Could not write image");
        test::write_text(temp.path / "notes.txt", "ignored");
        auto paths = dataset::scan_image_directory(temp.path);
        test::require(paths.size() == 2 && paths[0].filename() == "000000.png",
                      "Incorrect image filtering or order");
        dataset::ImageSequence sequence(paths);
        cv::Mat frame;
        test::require(sequence.get_frame_count() == 2 && sequence.has_next_frame(),
                      "Incorrect initial stream state");
        test::require(sequence.get_frame_by_index(1, frame) && frame.at<unsigned char>(0, 0) == 90,
                      "Incorrect indexed frame");
        test::require(sequence.get_next_frame(frame) && frame.type() == CV_8UC1 && frame.rows == 8
                          && frame.cols == 12 && frame.at<unsigned char>(0, 0) == 30,
                      "Incorrect first frame");
        test::require(sequence.get_next_frame(frame) && frame.at<unsigned char>(0, 0) == 90,
                      "Incorrect second frame");
        test::require(!sequence.has_next_frame() && !sequence.get_next_frame(frame)
                          && frame.empty(),
                      "Incorrect end of stream");
        sequence.reset_stream();
        test::require(sequence.get_next_frame(frame) && frame.at<unsigned char>(0, 0) == 30,
                      "Reset failed");
        test::require(!sequence.get_frame_by_index(2, frame) && frame.empty(),
                      "Invalid index accepted");
        test::write_text(temp.path / "broken.png", "not an image");
        dataset::ImageSequence broken({temp.path / "broken.png", paths[0]});
        test::require(!broken.get_next_frame(frame) && frame.empty(), "Corrupt image accepted");
        test::require(broken.get_next_frame(frame), "Stream did not advance after corrupt image");
        test::require_failure([&] { dataset::scan_image_directory(temp.path / "missing"); },
                              "Missing directory accepted");
        std::cout << "Image loader tests passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
