#pragma once

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace test
{
namespace fs = std::filesystem;

inline void require(bool condition, const std::string& message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

template <typename Function> void require_failure(Function function, const std::string& message)
{
    try
    {
        function();
    }
    catch (const std::runtime_error&)
    {
        return;
    }
    throw std::runtime_error(message);
}

class TemporaryDirectory
{
  public:
    TemporaryDirectory()
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i)
        {
            auto candidate =
                fs::temp_directory_path()
                / ("monocular_vo_test_" + std::to_string(stamp) + "_" + std::to_string(i));
            if (fs::create_directory(candidate))
            {
                path = candidate;
                return;
            }
        }
        throw std::runtime_error("Could not create temporary directory");
    }
    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
    ~TemporaryDirectory()
    {
        std::error_code error;
        fs::remove_all(path, error);
    }
    fs::path path;
};

inline void write_text(const fs::path& path, const std::string& content)
{
    std::ofstream output(path);
    output << content;
    output.close();
    require(static_cast<bool>(output), "Could not write test file");
}
}
