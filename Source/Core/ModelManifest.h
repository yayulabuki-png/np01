#pragma once

#include <juce_core/juce_core.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace pssm
{
enum class AudioLayout
{
    channelsFirst,  // flattened as [channel][time]
    channelsLast    // flattened as [time][channel]
};

struct TensorSpec
{
    juce::String name;
    std::vector<std::int64_t> shape;

    std::int64_t elementCount() const noexcept;
};

struct StateSpec
{
    juce::String inputName;
    juce::String outputName;
    std::vector<std::int64_t> shape;

    std::int64_t elementCount() const noexcept;
};

// Describes how one inference call maps onto the model's tensors.
struct ModelIO
{
    int frameSize = 0;     // samples per channel handled by one inference call (at the model sample rate)
    int channels = 0;
    AudioLayout layout = AudioLayout::channelsFirst;

    bool hasAudioInput = false;
    TensorSpec audioInput;
    TensorSpec audioOutput;

    std::vector<TensorSpec> controlInputs;  // extra float32 inputs fed by InferenceEngine::setControl
    std::vector<StateSpec> states;          // hidden state: <output> of call N is fed to <input> of call N+1
};

struct HeadInfo
{
    int year = 0;
    int headId = 0;
    juce::String displayName;
    juce::String file;       // path relative to the models folder
    juce::String url;        // download location (used by the CI / installer, optional here)
    juce::String sha256;     // lower-case hex
    std::int64_t sizeBytes = 0;
    ModelIO io;              // manifest-wide "io" merged with this head's overrides
};

class ModelManifest
{
public:
    static std::optional<ModelManifest> loadFromFile (const juce::File& file, juce::String& error);
    static std::optional<ModelManifest> parse (const juce::String& jsonText, juce::String& error);

    int getSchemaVersion() const noexcept                { return schemaVersion; }
    const juce::String& getModelFamily() const noexcept  { return modelFamily; }
    int getSampleRate() const noexcept                   { return sampleRate; }
    int getDefaultYear() const noexcept                  { return defaultYear; }
    int getDefaultHead() const noexcept                  { return defaultHead; }
    const ModelIO& getBaseIO() const noexcept            { return baseIO; }
    const std::vector<HeadInfo>& getHeads() const noexcept { return heads; }

    std::vector<int> getYears() const;
    std::vector<const HeadInfo*> getHeadsForYear (int year) const;
    const HeadInfo* find (int year, int headId) const noexcept;

    juce::File resolveModelFile (const juce::File& modelsRoot, const HeadInfo& head) const;

private:
    int schemaVersion = 0;
    juce::String modelFamily;
    int sampleRate = 0;
    int defaultYear = 0;
    int defaultHead = 0;
    ModelIO baseIO;
    std::vector<HeadInfo> heads;
};
} // namespace pssm
