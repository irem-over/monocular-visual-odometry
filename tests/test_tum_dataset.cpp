#include "dataset/tum_dataset.hpp"
#include "test_utils.hpp"

#include <iostream>
#include <opencv2/imgcodecs.hpp>

int main()
{
    try
    {
        test::TemporaryDirectory dir;
        const auto rgb = dir.path / "rgb";
        std::filesystem::create_directory(rgb);
        test::require(cv::imwrite((rgb / "2.5.png").string(),
                                 cv::Mat(8, 8, CV_8UC1, cv::Scalar(25))),
                      "Cannot create RGB fixture");
        test::require(cv::imwrite((rgb / "10.0.png").string(),
                                 cv::Mat(8, 8, CV_8UC1, cv::Scalar(100))),
                      "Cannot create RGB fixture");

        const auto verify = [](dataset::TumDataset& input)
        {
            test::require(input.get_timestamps() == std::vector<double>{2.5, 10.0},
                          "RGB ordering must use numeric timestamps");
            test::require(input.get_calibration().fx == 517.3 &&
                              input.get_distortion()[0] == 0.2624,
                          "Incorrect Freiburg 1 calibration");
            cv::Mat image;
            auto& sequence = input.get_image_sequence();
            test::require(sequence.get_next_frame(image) && image.at<unsigned char>(0, 0) == 25,
                          "First timestamp image is wrong");
            test::require(sequence.get_next_frame(image) && image.at<unsigned char>(0, 0) == 100,
                          "Second timestamp image is wrong");
            test::require(!sequence.get_next_frame(image), "Unexpected third frame");
        };

        dataset::TumDataset folder(dir.path);
        verify(folder);

        const auto index = dir.path / "rgb.txt";
        test::write_text(index, "# TUM RGB index\n10.0 rgb/10.0.png\n2.5 rgb/2.5.png\n");
        dataset::TumDataset indexed(dir.path);
        verify(indexed);

        test::write_text(index, "2.5 rgb/2.5.png\n2.5 rgb/10.0.png\n");
        test::require_failure([&] { dataset::TumDataset input(dir.path); },
                              "Duplicate timestamps accepted");
        test::write_text(index, "2.5 rgb/missing.png\n");
        test::require_failure([&] { dataset::TumDataset input(dir.path); },
                              "Missing image accepted");
        test::write_text(index, "nan rgb/2.5.png\n");
        test::require_failure([&] { dataset::TumDataset input(dir.path); },
                              "Non-finite timestamp accepted");
        test::write_text(index, "2.5 ../2.5.png\n");
        test::require_failure([&] { dataset::TumDataset input(dir.path); },
                              "Parent path accepted");

        std::cout << "TUM dataset tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
