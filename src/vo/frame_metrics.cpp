#include "vo/frame_metrics.hpp"

#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>

namespace vo
{
namespace
{

template <typename T>
void write_optional(std::ostream& out, const std::optional<T>& value)
{
    if (value.has_value())
    {
        out << *value;
    }
}

void write_ratio(std::ostream& out, std::size_t numerator, std::size_t denominator)
{
    if (denominator > 0)
    {
        out << static_cast<double>(numerator) / static_cast<double>(denominator);
    }
}

} // namespace

double FrameMetrics::processing_ms() const
{
    return tracking_ms + pose_ms + scale_ms + update_ms + anchor_ms;
}

void save_frame_metrics(const std::filesystem::path& path,
                        const std::vector<FrameMetrics>& metrics)
{
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    out << std::setprecision(12);
    out << "frame,reference_frame,attempted_tracks,tracked,tracking_ratio,active_tracks,"
           "reference_tracks,matched,reference_match_ratio,essential_valid,inliers,inlier_ratio,"
           "positive_depth_count,pose_valid,scale_valid,applied,mean_sampson_error_px2,"
           "scale,scale_inliers,mean_reprojection_error_px,local_landmarks,"
           "scale_eligible_points,scale_required_inliers,scale_best_consensus,"
           "load_ms,tracking_ms,pose_ms,scale_ms,update_ms,anchor_ms,processing_ms\n";

    for (const auto& m : metrics)
    {
        out << m.frame << ',' << m.reference_frame << ',' << m.attempted_tracks << ','
            << m.tracked << ',';
        write_ratio(out, m.tracked, m.attempted_tracks);
        out << ',' << m.active_tracks << ',' << m.reference_tracks << ',' << m.matched << ',';
        write_ratio(out, m.matched, m.reference_tracks);
        out << ',' << m.essential_valid << ',' << m.inliers << ',';
        write_ratio(out, m.inliers, m.matched);
        out << ',' << m.positive_depth_count << ',' << m.pose_valid << ',';
        write_optional(out, m.scale_valid);
        out << ',' << m.applied << ',';
        write_optional(out, m.mean_sampson_error_pixels_squared);
        out << ',';
        write_optional(out, m.scale);
        out << ',';
        write_optional(out, m.scale_inliers);
        out << ',';
        write_optional(out, m.mean_reprojection_error_pixels);
        out << ',' << m.local_landmarks << ',';
        write_optional(out, m.scale_eligible_points);
        out << ',';
        write_optional(out, m.scale_required_inliers);
        out << ',';
        write_optional(out, m.scale_best_consensus);
        out << ',' << m.load_ms << ',' << m.tracking_ms << ','
            << m.pose_ms << ',' << m.scale_ms << ',' << m.update_ms << ',' << m.anchor_ms
            << ',' << m.processing_ms() << '\n';
    }

    out.close();
    if (!out)
    {
        throw std::runtime_error("Failed to save frame metrics: " + path.string());
    }
}

} // namespace vo
