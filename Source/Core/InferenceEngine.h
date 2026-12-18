#pragma once

#include "ModelManifest.h"

#include <juce_core/juce_core.h>

#include <functional>
#include <memory>

namespace pssm
{
// Real-time streaming inference for the Piano-SSM XL model family.
//
//  * Runs the ONNX model one fixed-size frame at a time (frame size, tensor names and shapes come from the
//    manifest) and keeps the SSM hidden state between calls by feeding every state output back to its input.
//  * Accepts any host block size. Samples are collected into frames, so the engine adds exactly
//    getLatencySamples() (= one frame) of latency.
//  * Switching to another year / head is loaded on a background thread and swapped in on the audio thread with
//    an atomic pointer exchange, followed by a short crossfade. The audio thread never loads, allocates or
//    frees a model.
//
// Threading: prepare / requestHead / setLoadCallback / collectGarbage / getLastError are message-thread calls.
// reset / setControl / process belong to the audio thread (reset may also be called while audio is stopped).
// The destructor must run while the audio thread is not calling process().
class InferenceEngine
{
public:
    struct Options
    {
        bool verifyHashOnLoad = true;   // compare the model file with the manifest SHA-256 before loading
        int intraOpThreads = 1;
        int crossfadeFrames = 2;        // frames over which the previous head fades out after a swap (0 = hard cut)

        // When a new head replaces the active one, start it with the SSM state of the active head instead of a zero
        // state. Only valid for heads that share one backbone (as the year heads of Piano-SSM do): the new head then
        // continues the sound that is ringing instead of starting from silence.
        bool carryStateOnSwap = false;
    };

    enum class LoadState
    {
        idle,
        loading,
        ready,
        failed
    };

    struct LoadEvent
    {
        int year = 0;
        int headId = 0;
        bool success = false;
        juce::String message;
    };

    // Called on the loader thread when a requested head finished loading (or failed).
    using LoadCallback = std::function<void (const LoadEvent&)>;

    InferenceEngine();
    ~InferenceEngine();

    InferenceEngine (const InferenceEngine&) = delete;
    InferenceEngine& operator= (const InferenceEngine&) = delete;

    // Validates the manifest, makes sure onnxruntime.dll is loaded from the plugin's own folder and starts the
    // loader thread. Call once; further calls return true without changing anything.
    bool prepare (const ModelManifest& manifest, const juce::File& modelsRoot, const Options& options, juce::String& error);

    void setLoadCallback (LoadCallback callback);

    // Starts loading a head in the background. A newer request replaces an older one that has not started yet.
    void requestHead (int year, int headId);

    // Audio thread (or while stopped): adopts a finished load, clears frame buffers and the SSM state.
    void reset() noexcept;

    // Audio thread: values for control input `index` (see "control_inputs" in the manifest); applied to the
    // next frame that is run.
    void setControl (int index, const float* values, int count) noexcept;

    // Audio thread. `inputs` may be null / numInputs 0 for models without audio input. The model output is
    // spread over `numOutputs` channels (the last model channel is repeated if the host has more channels).
    void process (const float* const* inputs, int numInputs, float* const* outputs, int numOutputs, int numSamples) noexcept;

    // Any thread.
    bool isPrepared() const noexcept;
    int getModelSampleRate() const noexcept;
    int getFrameSize() const noexcept;
    int getChannels() const noexcept;
    int getLatencySamples() const noexcept;
    int getNumControlInputs() const noexcept;
    bool isHeadActive() const noexcept;
    int getActiveYear() const noexcept;     // -1 while no head is active
    int getActiveHead() const noexcept;     // -1 while no head is active
    LoadState getLoadState() const noexcept;
    juce::String getLastError() const;

    // Message thread: frees heads the audio thread has already stopped using (also done by the loader thread).
    void collectGarbage();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace pssm
