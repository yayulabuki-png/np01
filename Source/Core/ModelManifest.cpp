#include "ModelManifest.h"

#include <algorithm>
#include <cmath>
#include <set>

namespace pssm
{
std::int64_t TensorSpec::elementCount() const noexcept
{
    std::int64_t n = 1;
    for (auto d : shape)
        n *= d;
    return n;
}

std::int64_t StateSpec::elementCount() const noexcept
{
    std::int64_t n = 1;
    for (auto d : shape)
        n *= d;
    return n;
}

namespace
{
    bool readInt (const juce::var& v, std::int64_t& out)
    {
        if (v.isInt())
        {
            out = (int) v;
            return true;
        }

        if (v.isInt64())
        {
            out = (std::int64_t) (juce::int64) v;
            return true;
        }

        if (v.isDouble())
        {
            const double d = (double) v;

            if (std::floor (d) != d)
                return false;

            out = (std::int64_t) d;
            return true;
        }

        return false;
    }

    bool readShape (const juce::var& v, std::vector<std::int64_t>& shape, const juce::String& ctx, juce::String& error)
    {
        if (! v.isArray() || v.size() == 0)
        {
            error = ctx + ": \"shape\" must be a non-empty array of positive integers";
            return false;
        }

        shape.clear();

        for (int i = 0; i < v.size(); ++i)
        {
            std::int64_t d = 0;

            if (! readInt (v[i], d) || d <= 0)
            {
                error = ctx + ": \"shape\" must contain only positive integers (dynamic dimensions are not supported)";
                return false;
            }

            shape.push_back (d);
        }

        return true;
    }

    bool readName (const juce::var& v, const char* key, const juce::String& ctx, juce::String& out, juce::String& error)
    {
        const juce::var n = v.getProperty (key, juce::var());

        if (! n.isString() || n.toString().isEmpty())
        {
            error = ctx + ": \"" + key + "\" must be a non-empty string";
            return false;
        }

        out = n.toString();
        return true;
    }

    bool parseTensor (const juce::var& v, TensorSpec& spec, const juce::String& ctx, juce::String& error)
    {
        if (! v.isObject())
        {
            error = ctx + " must be an object with \"name\" and \"shape\"";
            return false;
        }

        return readName (v, "name", ctx, spec.name, error)
            && readShape (v.getProperty ("shape", juce::var()), spec.shape, ctx, error);
    }

    bool parseState (const juce::var& v, StateSpec& spec, const juce::String& ctx, juce::String& error)
    {
        if (! v.isObject())
        {
            error = ctx + " must be an object with \"input\", \"output\" and \"shape\"";
            return false;
        }

        return readName (v, "input", ctx, spec.inputName, error)
            && readName (v, "output", ctx, spec.outputName, error)
            && readShape (v.getProperty ("shape", juce::var()), spec.shape, ctx, error);
    }

    bool applyIO (const juce::var& v, ModelIO& io, bool isBase, const juce::String& ctx, juce::String& error)
    {
        if (! v.isObject())
        {
            error = ctx + " must be an object";
            return false;
        }

        std::int64_t n = 0;

        if (v.hasProperty ("frame_size"))
        {
            if (! readInt (v.getProperty ("frame_size", juce::var()), n) || n <= 0 || n > (1 << 20))
            {
                error = ctx + ": \"frame_size\" must be an integer between 1 and 1048576";
                return false;
            }

            if (isBase)
                io.frameSize = (int) n;
            else if (n != io.frameSize)
            {
                error = ctx + ": \"frame_size\" cannot be overridden per head";
                return false;
            }
        }

        if (v.hasProperty ("channels"))
        {
            if (! readInt (v.getProperty ("channels", juce::var()), n) || n <= 0 || n > 8)
            {
                error = ctx + ": \"channels\" must be an integer between 1 and 8";
                return false;
            }

            if (isBase)
                io.channels = (int) n;
            else if (n != io.channels)
            {
                error = ctx + ": \"channels\" cannot be overridden per head";
                return false;
            }
        }

        if (v.hasProperty ("audio_layout"))
        {
            const juce::String s = v.getProperty ("audio_layout", juce::var()).toString();
            AudioLayout layout;

            if (s == "channels_first")
                layout = AudioLayout::channelsFirst;
            else if (s == "channels_last")
                layout = AudioLayout::channelsLast;
            else
            {
                error = ctx + ": \"audio_layout\" must be \"channels_first\" or \"channels_last\"";
                return false;
            }

            if (isBase)
                io.layout = layout;
            else if (layout != io.layout)
            {
                error = ctx + ": \"audio_layout\" cannot be overridden per head";
                return false;
            }
        }

        if (v.hasProperty ("audio_input"))
        {
            const juce::var ai = v.getProperty ("audio_input", juce::var());

            if (ai.isVoid())
            {
                io.hasAudioInput = false;
                io.audioInput = {};
            }
            else
            {
                TensorSpec spec;

                if (! parseTensor (ai, spec, ctx + ".audio_input", error))
                    return false;

                io.audioInput = spec;
                io.hasAudioInput = true;
            }
        }

        if (v.hasProperty ("audio_output"))
        {
            TensorSpec spec;

            if (! parseTensor (v.getProperty ("audio_output", juce::var()), spec, ctx + ".audio_output", error))
                return false;

            io.audioOutput = spec;
        }

        if (v.hasProperty ("control_inputs"))
        {
            const juce::var arr = v.getProperty ("control_inputs", juce::var());

            if (! arr.isArray())
            {
                error = ctx + ": \"control_inputs\" must be an array";
                return false;
            }

            std::vector<TensorSpec> list;

            for (int i = 0; i < arr.size(); ++i)
            {
                TensorSpec spec;

                if (! parseTensor (arr[i], spec, ctx + ".control_inputs[" + juce::String (i) + "]", error))
                    return false;

                list.push_back (spec);
            }

            io.controlInputs = std::move (list);
        }

        if (v.hasProperty ("states"))
        {
            const juce::var arr = v.getProperty ("states", juce::var());

            if (! arr.isArray())
            {
                error = ctx + ": \"states\" must be an array";
                return false;
            }

            std::vector<StateSpec> list;

            for (int i = 0; i < arr.size(); ++i)
            {
                StateSpec spec;

                if (! parseState (arr[i], spec, ctx + ".states[" + juce::String (i) + "]", error))
                    return false;

                list.push_back (spec);
            }

            io.states = std::move (list);
        }

        return true;
    }

    bool validateIO (const ModelIO& io, const juce::String& ctx, juce::String& error)
    {
        if (io.frameSize <= 0)
        {
            error = ctx + ": \"frame_size\" is required";
            return false;
        }

        if (io.channels <= 0)
        {
            error = ctx + ": \"channels\" is required";
            return false;
        }

        if (io.audioOutput.name.isEmpty())
        {
            error = ctx + ": \"audio_output\" is required";
            return false;
        }

        const std::int64_t expected = (std::int64_t) io.frameSize * io.channels;

        if (io.audioOutput.elementCount() != expected)
        {
            error = ctx + ": \"audio_output\" shape must hold exactly channels * frame_size elements";
            return false;
        }

        if (io.hasAudioInput && io.audioInput.elementCount() != expected)
        {
            error = ctx + ": \"audio_input\" shape must hold exactly channels * frame_size elements";
            return false;
        }

        std::set<juce::String> inputNames, outputNames;

        auto addInput = [&] (const juce::String& name)
        {
            return inputNames.insert (name).second;
        };

        auto addOutput = [&] (const juce::String& name)
        {
            return outputNames.insert (name).second;
        };

        if (io.hasAudioInput && ! addInput (io.audioInput.name))
        {
            error = ctx + ": duplicate input tensor name \"" + io.audioInput.name + "\"";
            return false;
        }

        for (const auto& c : io.controlInputs)
        {
            if (! addInput (c.name))
            {
                error = ctx + ": duplicate input tensor name \"" + c.name + "\"";
                return false;
            }
        }

        for (const auto& s : io.states)
        {
            if (! addInput (s.inputName))
            {
                error = ctx + ": duplicate input tensor name \"" + s.inputName + "\"";
                return false;
            }
        }

        if (! addOutput (io.audioOutput.name))
        {
            error = ctx + ": duplicate output tensor name \"" + io.audioOutput.name + "\"";
            return false;
        }

        for (const auto& s : io.states)
        {
            if (! addOutput (s.outputName))
            {
                error = ctx + ": duplicate output tensor name \"" + s.outputName + "\"";
                return false;
            }
        }

        return true;
    }

    bool isHex64 (const juce::String& s)
    {
        return s.length() == 64 && s.containsOnly ("0123456789abcdef");
    }

    bool isSafeRelativePath (const juce::String& p)
    {
        if (p.isEmpty() || p.startsWithChar ('/') || p.startsWithChar ('\\') || p.containsChar (':'))
            return false;

        const auto parts = juce::StringArray::fromTokens (p.replaceCharacter ('\\', '/'), "/", "");

        for (const auto& part : parts)
            if (part == "..")
                return false;

        return true;
    }
} // namespace

std::optional<ModelManifest> ModelManifest::loadFromFile (const juce::File& file, juce::String& error)
{
    if (! file.existsAsFile())
    {
        error = "Manifest not found: " + file.getFullPathName();
        return std::nullopt;
    }

    return parse (file.loadFileAsString(), error);
}

std::optional<ModelManifest> ModelManifest::parse (const juce::String& jsonText, juce::String& error)
{
    juce::var root;
    const auto result = juce::JSON::parse (jsonText, root);

    if (result.failed())
    {
        error = "Invalid JSON: " + result.getErrorMessage();
        return std::nullopt;
    }

    if (! root.isObject())
    {
        error = "Manifest root must be an object";
        return std::nullopt;
    }

    ModelManifest m;
    std::int64_t n = 0;

    if (! readInt (root.getProperty ("schema_version", juce::var()), n) || n != 1)
    {
        error = "\"schema_version\" must be 1";
        return std::nullopt;
    }

    m.schemaVersion = (int) n;

    const juce::var family = root.getProperty ("model_family", juce::var());
    m.modelFamily = family.isString() && family.toString().isNotEmpty() ? family.toString() : juce::String ("Piano-SSM XL");

    if (! readInt (root.getProperty ("sample_rate", juce::var()), n) || n <= 0)
    {
        error = "\"sample_rate\" must be a positive integer";
        return std::nullopt;
    }

    m.sampleRate = (int) n;

    if (! root.hasProperty ("io") || ! applyIO (root.getProperty ("io", juce::var()), m.baseIO, true, "io", error))
    {
        if (error.isEmpty())
            error = "\"io\" is required";

        return std::nullopt;
    }

    if (! validateIO (m.baseIO, "io", error))
        return std::nullopt;

    const juce::var years = root.getProperty ("years", juce::var());

    if (! years.isArray() || years.size() == 0)
    {
        error = "\"years\" must be a non-empty array";
        return std::nullopt;
    }

    std::set<std::pair<int, int>> seen;

    for (int yi = 0; yi < years.size(); ++yi)
    {
        const juce::var& y = years[yi];
        const juce::String yctx = "years[" + juce::String (yi) + "]";

        if (! y.isObject() || ! readInt (y.getProperty ("year", juce::var()), n) || n < 0 || n > 9999)
        {
            error = yctx + ": \"year\" must be an integer between 0 and 9999";
            return std::nullopt;
        }

        const int year = (int) n;
        const juce::var heads = y.getProperty ("heads", juce::var());

        if (! heads.isArray() || heads.size() == 0)
        {
            error = yctx + ": \"heads\" must be a non-empty array";
            return std::nullopt;
        }

        for (int hi = 0; hi < heads.size(); ++hi)
        {
            const juce::var& h = heads[hi];
            const juce::String hctx = yctx + ".heads[" + juce::String (hi) + "]";

            if (! h.isObject() || ! readInt (h.getProperty ("id", juce::var()), n) || n < 0 || n > 9999)
            {
                error = hctx + ": \"id\" must be an integer between 0 and 9999";
                return std::nullopt;
            }

            HeadInfo head;
            head.year = year;
            head.headId = (int) n;

            if (! seen.insert ({ head.year, head.headId }).second)
            {
                error = hctx + ": duplicate head " + juce::String (head.headId) + " for year " + juce::String (year);
                return std::nullopt;
            }

            const juce::var name = h.getProperty ("name", juce::var());
            head.displayName = name.isString() && name.toString().isNotEmpty()
                                   ? name.toString()
                                   : juce::String (year) + " / Head " + juce::String (head.headId);

            if (! readName (h, "file", hctx, head.file, error))
                return std::nullopt;

            if (! isSafeRelativePath (head.file))
            {
                error = hctx + ": \"file\" must be a relative path without \"..\" or drive letters";
                return std::nullopt;
            }

            const juce::var url = h.getProperty ("url", juce::var());
            head.url = url.isString() ? url.toString() : juce::String();

            head.sha256 = h.getProperty ("sha256", juce::var()).toString().toLowerCase();

            if (! isHex64 (head.sha256))
            {
                error = hctx + ": \"sha256\" must be 64 hexadecimal characters";
                return std::nullopt;
            }

            if (h.hasProperty ("size_bytes"))
            {
                if (! readInt (h.getProperty ("size_bytes", juce::var()), head.sizeBytes) || head.sizeBytes < 0)
                {
                    error = hctx + ": \"size_bytes\" must be a non-negative integer";
                    return std::nullopt;
                }
            }

            head.io = m.baseIO;

            if (h.hasProperty ("io"))
            {
                if (! applyIO (h.getProperty ("io", juce::var()), head.io, false, hctx + ".io", error))
                    return std::nullopt;

                if (! validateIO (head.io, hctx + ".io", error))
                    return std::nullopt;
            }

            m.heads.push_back (std::move (head));
        }
    }

    std::sort (m.heads.begin(), m.heads.end(), [] (const HeadInfo& a, const HeadInfo& b)
    {
        return a.year != b.year ? a.year < b.year : a.headId < b.headId;
    });

    m.defaultYear = m.heads.front().year;
    m.defaultHead = m.heads.front().headId;

    if (root.hasProperty ("default"))
    {
        const juce::var d = root.getProperty ("default", juce::var());
        std::int64_t dy = 0, dh = 0;

        if (! d.isObject()
            || ! readInt (d.getProperty ("year", juce::var()), dy)
            || ! readInt (d.getProperty ("head", juce::var()), dh)
            || m.find ((int) dy, (int) dh) == nullptr)
        {
            error = "\"default\" must name an existing year and head";
            return std::nullopt;
        }

        m.defaultYear = (int) dy;
        m.defaultHead = (int) dh;
    }

    return m;
}

std::vector<int> ModelManifest::getYears() const
{
    std::vector<int> years;

    for (const auto& h : heads)
        if (years.empty() || years.back() != h.year)
            years.push_back (h.year);

    return years;
}

std::vector<const HeadInfo*> ModelManifest::getHeadsForYear (int year) const
{
    std::vector<const HeadInfo*> out;

    for (const auto& h : heads)
        if (h.year == year)
            out.push_back (&h);

    return out;
}

const HeadInfo* ModelManifest::find (int year, int headId) const noexcept
{
    for (const auto& h : heads)
        if (h.year == year && h.headId == headId)
            return &h;

    return nullptr;
}

juce::File ModelManifest::resolveModelFile (const juce::File& modelsRoot, const HeadInfo& head) const
{
    return modelsRoot.getChildFile (head.file.replaceCharacter ('\\', '/'));
}
} // namespace pssm
