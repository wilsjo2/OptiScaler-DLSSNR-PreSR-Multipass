#pragma once
#include <shaders/dlssnr/DlssNr_Common.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <string>

namespace DlssNr
{
// The parsed, sorted, de-duplicated anchor curve of one anchor string.
struct ExposureAnchorCurve
{
    unsigned count = 0;
    std::array<float, 16> anchors {}; // count float2 pairs
};

// Parses an anchor string ("point:value point:value ..."). Invalid entries are ignored; at most eight are read.
inline ExposureAnchorCurve ParseExposureAnchors(const std::string& source)
{
    std::istringstream text(source);
    std::array<std::pair<float, float>, 8> anchors {};
    unsigned count = 0;
    float point, value;
    char colon;
    while (count < anchors.size() && text >> point >> colon >> value)
        if (colon == ':' && std::isfinite(point) && point > 0 && std::isfinite(value) && value > 0)
            anchors[count++] = { point, std::clamp(value, 0.001f, 1000.0f) };
    std::stable_sort(anchors.begin(), anchors.begin() + count);
    ExposureAnchorCurve curve;
    for (unsigned i = 0; i < count; ++i)
    {
        if (i + 1 < count && anchors[i].first == anchors[i + 1].first)
            continue;
        curve.anchors[2 * curve.count] = anchors[i].first;
        curve.anchors[2 * curve.count++ + 1] = anchors[i].second;
    }
    return curve;
}

// The same, cached per thread by the input string: the config strings rarely change, but are read every frame.
// Two entries, one for each of the two anchor strings (white-point and auto-exposure trim).
inline const ExposureAnchorCurve& CachedExposureAnchors(const std::string& source)
{
    struct Entry
    {
        bool valid = false;
        std::string key;
        ExposureAnchorCurve curve;
    };
    thread_local std::array<Entry, 2> cache;
    thread_local unsigned next = 0;
    for (const auto& entry : cache)
        if (entry.valid && entry.key == source)
            return entry.curve;
    auto& entry = cache[next];
    next = (next + 1) % cache.size();
    entry.curve = ParseExposureAnchors(source);
    entry.key = source;
    entry.valid = true;
    return entry.curve;
}

// Both backends consume the same bounded, sorted curve. Invalid entries are ignored.
template <typename ConfigType>
void ExposureConstants(DlssNrConstants& c, const ConfigType& config, unsigned source, float preExposure)
{
    c.ExposureMode = source;
    c.PreExposure = std::isfinite(preExposure) && preExposure > 1e-6f ? preExposure : 1.0f;
    const float trim =
        source == 3 ? config.DlssNrAutoExposureTrim.value_or_default() : config.DlssNrWhitePointTrim.value_or_default();
    c.ExposureTrim = std::isfinite(trim) ? std::clamp(trim, 0.001f, 1000.0f) : 1.0f;
    const float protection = config.DlssNrAutoExposureHighlightProtection.value_or_default();
    c.ExposureProtection = std::isfinite(protection) ? std::clamp(protection, 0.0f, 100.0f) : 0.0f;
    const std::string& anchorText = source == 3 ? config.DlssNrAutoExposureTrimAnchors.value_or_default()
                                                : config.DlssNrExposureTrimAnchors.value_or_default();
    const ExposureAnchorCurve& curve = CachedExposureAnchors(anchorText);
    // Only the curve's own pairs are written (the rest of the array keeps what the caller had), as before.
    c.ExposureAnchorCount = curve.count;
    for (unsigned i = 0; i < 2 * curve.count; ++i)
        c.ExposureAnchors[i] = curve.anchors[i];
}
} // namespace DlssNr
