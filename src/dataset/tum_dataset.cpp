#include "dataset/tum_dataset.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace dataset
{
namespace
{

struct RgbEntry
{
    double timestamp;
    fs::path path;
};

double parse_timestamp(const std::string& value)
{
    std::size_t used = 0;
    double timestamp = 0.0;
    try
    {
        timestamp = std::stod(value, &used);
    }
    catch (const std::logic_error&)
    {
        throw std::runtime_error("Invalid RGB timestamp: " + value);
    }
    if (used != value.size() || !std::isfinite(timestamp) || timestamp < 0.0)
    {
        throw std::runtime_error("Invalid RGB timestamp: " + value);
    }
    return timestamp;
}

std::vector<RgbEntry> read_rgb_entries(const fs::path& directory)
{
    std::vector<RgbEntry> entries;
    const auto index = directory / "rgb.txt";
    if (fs::exists(index))
    {
        std::ifstream input(index);
        if (!input)
        {
            throw std::runtime_error("Cannot read RGB index: " + index.string());
        }
        for (std::string line; std::getline(input, line);)
        {
            line = line.substr(0, line.find('#'));
            std::istringstream row(line);
            std::string timestamp, name, extra;
            if (!(row >> timestamp))
            {
                continue;
            }
            if (!(row >> name) || (row >> extra))
            {
                throw std::runtime_error("Invalid RGB index row: " + line);
            }
            const fs::path relative(name);
            if (relative.is_absolute()
                || std::find(relative.begin(), relative.end(), fs::path("..")) != relative.end())
            {
                throw std::runtime_error("Invalid RGB image path: " + name);
            }
            const auto path = directory / relative;
            if (!fs::is_regular_file(path))
            {
                throw std::runtime_error("Missing RGB image: " + path.string());
            }
            entries.push_back({parse_timestamp(timestamp), path});
        }
        if (input.bad())
        {
            throw std::runtime_error("Failed to read RGB index: " + index.string());
        }
    }
    else
    {
        // The earlier vo-practice experiment kept only the timestamp-named RGB images.
        const auto rgb = fs::is_directory(directory / "rgb") ? directory / "rgb" : directory;
        for (const auto& path : scan_image_directory(rgb))
        {
            entries.push_back({parse_timestamp(path.stem().string()), path});
        }
    }
    std::sort(entries.begin(), entries.end(),
              [](const RgbEntry& a, const RgbEntry& b) { return a.timestamp < b.timestamp; });
    if (entries.empty())
    {
        throw std::runtime_error("No RGB images found: " + directory.string());
    }
    for (std::size_t i = 1; i < entries.size(); ++i)
    {
        if (entries[i].timestamp <= entries[i - 1].timestamp)
        {
            throw std::runtime_error("Duplicate RGB timestamp: " + entries[i].path.string());
        }
    }
    return entries;
}

} // namespace

TumDataset::TumDataset(const fs::path& directory)
{
    // Freiburg 1 RGB intrinsics and distortion:
    // https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats
    calibration_.fx = 517.3;
    calibration_.fy = 516.5;
    calibration_.cx = 318.6;
    calibration_.cy = 255.3;
    calibration_.intrinsic_matrix << calibration_.fx, 0.0, calibration_.cx,
        0.0, calibration_.fy, calibration_.cy, 0.0, 0.0, 1.0;

    auto entries = read_rgb_entries(directory);
    std::vector<fs::path> paths;
    paths.reserve(entries.size());
    timestamps_.reserve(entries.size());
    for (auto& entry : entries)
    {
        timestamps_.push_back(entry.timestamp);
        paths.push_back(std::move(entry.path));
    }
    image_sequence_ = std::make_unique<ImageSequence>(std::move(paths));
}

ImageSequence& TumDataset::get_image_sequence()
{
    return *image_sequence_;
}

const CameraCalibration& TumDataset::get_calibration() const
{
    return calibration_;
}

const std::vector<double>& TumDataset::get_timestamps() const
{
    return timestamps_;
}

const std::array<double, 5>& TumDataset::get_distortion() const
{
    return distortion_;
}

} // namespace dataset
