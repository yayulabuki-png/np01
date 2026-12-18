#include "InferenceEngine.h"

#include <juce_cryptography/juce_cryptography.h>

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#if JUCE_WINDOWS
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
 #endif
 #include <windows.h>
#endif

namespace pssm
{
namespace
{
    constexpr int kModelSampleRate = 44100;
    constexpr int kRetiredSlots = 8;

    // onnxruntime.dll is delay-loaded. Load it from the folder of this module (plugin bundle or exe) by full
    // path before the first ONNX Runtime call, so an older onnxruntime.dll in System32 can never be picked up.
    bool ensureOrtRuntimeLoaded (juce::String& error)
    {
       #if JUCE_WINDOWS
        static std::once_flag once;
        static bool ok = false;
        static juce::String failure;

        std::call_once (once, []
        {
            HMODULE self = nullptr;

            if (GetModuleHandleExW (GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                    reinterpret_cast<LPCWSTR> (&ensureOrtRuntimeLoaded), &self))
            {
                std::vector<wchar_t> buffer (32768);
                const DWORD length = GetModuleFileNameW (self, buffer.data(), (DWORD) buffer.size());

                if (length > 0 && length < buffer.size())
                {
                    const juce::File dll = juce::File (juce::String (buffer.data())).getSiblingFile ("onnxruntime.dll");

                    if (dll.existsAsFile())
                        LoadLibraryExW (dll.getFullPathName().toWideCharPointer(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
                }
            }

            if (GetModuleHandleW (L"onnxruntime.dll") != nullptr)
                ok = true;
            else
                failure = "onnxruntime.dll was not found next to the plugin / application";
        });

        error = failure;
        return ok;
       #else
        juce::ignoreUnused (error);
        return true;
       #endif
    }

    Ort::Env& ortEnv()
    {
        // Intentionally leaked: destroying it during DLL unload could call into an already unloaded runtime.
        static Ort::Env* env = new Ort::Env (ORT_LOGGING_LEVEL_WARNING, "PianoSSM");
        return *env;
    }

    bool checkTensor (const Ort::TypeInfo& info, const std::vector<std::int64_t>& expected,
                      const juce::String& what, juce::String& error)
    {
        if (info.GetONNXType() != ONNX_TYPE_TENSOR)
        {
            error = what + " is not a tensor";
            return false;
        }

        const auto tensorInfo = info.GetTensorTypeAndShapeInfo();

        if (tensorInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        {
            error = what + " must be float32";
            return false;
        }

        const std::vector<std::int64_t> shape = tensorInfo.GetShape();

        if (shape.size() != expected.size())
        {
            error = what + " has a different rank than the manifest shape";
            return false;
        }

        for (size_t i = 0; i < shape.size(); ++i)
        {
            if (shape[i] > 0 && shape[i] != expected[i])
            {
                error = what + " has shape dimension " + juce::String ((juce::int64) shape[i]) + " at position "
                        + juce::String ((int) i) + ", but the manifest says " + juce::String ((juce::int64) expected[i]);
                return false;
            }
        }

        return true;
    }
} // namespace

struct InferenceEngine::Impl : public juce::Thread
{
    // One loaded head: ONNX session plus every buffer the real-time path touches.
    struct Instance
    {
        HeadInfo head;

        std::vector<float> audioIn;
        std::vector<float> audioOut;
        std::vector<std::vector<float>> controls;
        std::vector<std::vector<float>> stateIn;
        std::vector<std::vector<float>> stateOut;

        Ort::Session session { nullptr };
        Ort::IoBinding binding { nullptr };
        std::vector<Ort::Value> values;
        Ort::RunOptions runOptions;

        bool failed = false;

        void resetStates() noexcept
        {
            for (auto& s : stateIn)
                std::fill (s.begin(), s.end(), 0.0f);

            for (auto& s : stateOut)
                std::fill (s.begin(), s.end(), 0.0f);
        }

        bool run() noexcept
        {
            try
            {
                session.Run (runOptions, binding);
            }
            catch (...)
            {
                failed = true;
                return false;
            }

            for (size_t i = 0; i < stateIn.size(); ++i)
                std::memcpy (stateIn[i].data(), stateOut[i].data(), stateIn[i].size() * sizeof (float));

            return true;
        }
    };

    Impl() : juce::Thread ("PianoSSM model loader")
    {
        for (auto& slot : retired)
            slot.store (nullptr);
    }

    ~Impl() override
    {
        signalThreadShouldExit();
        wakeEvent.signal();
        stopThread (30000);

        delete pending.exchange (nullptr);
        delete active;
        delete fading;

        for (auto& slot : retired)
            delete slot.exchange (nullptr);
    }

    // ------------------------------------------------------------------ message thread

    bool prepare (const ModelManifest& m, const juce::File& root, const Options& opts, juce::String& error)
    {
        if (prepared.load())
            return true;

        if (m.getSampleRate() != kModelSampleRate)
        {
            error = "The manifest sample_rate must be 44100 (got " + juce::String (m.getSampleRate()) + ")";
            return false;
        }

        if (! ensureOrtRuntimeLoaded (error))
            return false;

        if (! root.isDirectory())
        {
            error = "Models folder not found: " + root.getFullPathName();
            return false;
        }

        manifest = m;
        modelsRoot = root;
        options = opts;
        options.intraOpThreads = std::max (1, options.intraOpThreads);
        options.crossfadeFrames = std::max (0, options.crossfadeFrames);

        const ModelIO& io = manifest.getBaseIO();
        frameSize = io.frameSize;
        channels = io.channels;
        hasAudioInput = io.hasAudioInput;
        layout = io.layout;
        fadeLen = options.crossfadeFrames * frameSize;

        const size_t frameElements = (size_t) frameSize * (size_t) channels;
        inAcc.assign (frameElements, 0.0f);
        outCur.assign (frameElements, 0.0f);
        outNext.assign (frameElements, 0.0f);
        fadeScratch.assign (frameElements, 0.0f);

        controls.clear();

        for (const auto& c : io.controlInputs)
            controls.emplace_back ((size_t) c.elementCount(), 0.0f);

        fill = 0;
        prepared.store (true);
        startThread();
        return true;
    }

    void setLoadCallback (LoadCallback cb)
    {
        const juce::ScopedLock sl (callbackLock);
        loadCallback = std::move (cb);
    }

    void notify (const LoadEvent& event)
    {
        LoadCallback cb;

        {
            const juce::ScopedLock sl (callbackLock);
            cb = loadCallback;
        }

        if (cb)
            cb (event);
    }

    void setLastError (const juce::String& message)
    {
        const juce::ScopedLock sl (errorLock);
        lastError = message;
    }

    juce::String getLastError() const
    {
        const juce::ScopedLock sl (errorLock);
        return lastError;
    }

    void requestHead (int year, int headId)
    {
        if (! prepared.load())
        {
            setLastError ("requestHead() called before a successful prepare()");
            return;
        }

        const HeadInfo* head = manifest.find (year, headId);

        if (head == nullptr)
        {
            const juce::String message = "Unknown head: year " + juce::String (year) + ", head " + juce::String (headId);
            setLastError (message);
            loadState.store ((int) LoadState::failed);

            LoadEvent event;
            event.year = year;
            event.headId = headId;
            event.success = false;
            event.message = message;
            notify (event);
            return;
        }

        {
            const juce::ScopedLock sl (requestLock);
            request = *head;
            hasRequest = true;
            loadState.store ((int) LoadState::loading);
        }

        wakeEvent.signal();
    }

    void collectGarbage()
    {
        for (auto& slot : retired)
            delete slot.exchange (nullptr);
    }

    // ------------------------------------------------------------------ loader thread

    void run() override
    {
        while (! threadShouldExit())
        {
            wakeEvent.wait (100);

            if (threadShouldExit())
                break;

            collectGarbage();

            std::optional<HeadInfo> job;

            {
                const juce::ScopedLock sl (requestLock);

                if (hasRequest)
                {
                    job = request;
                    hasRequest = false;
                }
            }

            if (! job.has_value())
                continue;

            juce::String error;
            std::unique_ptr<Instance> instance = loadInstance (*job, error);
            const bool success = instance != nullptr;

            LoadEvent event;
            event.year = job->year;
            event.headId = job->headId;
            event.success = success;

            if (success)
            {
                // A pending instance that the audio thread never adopted is still ours to delete.
                delete pending.exchange (instance.release(), std::memory_order_acq_rel);
                event.message = "Loaded " + job->displayName;
            }
            else
            {
                event.message = error;
                setLastError (error);
            }

            {
                const juce::ScopedLock sl (requestLock);
                loadState.store (hasRequest ? (int) LoadState::loading
                                            : (success ? (int) LoadState::ready : (int) LoadState::failed));
            }

            notify (event);
        }
    }

    std::unique_ptr<Instance> loadInstance (const HeadInfo& head, juce::String& error)
    {
        const juce::File file = manifest.resolveModelFile (modelsRoot, head);

        if (! file.existsAsFile())
        {
            error = "Model file not found: " + file.getFullPathName();
            return nullptr;
        }

        if (head.sizeBytes > 0 && file.getSize() != (juce::int64) head.sizeBytes)
        {
            error = "Model file size does not match the manifest: " + file.getFullPathName();
            return nullptr;
        }

        if (options.verifyHashOnLoad)
        {
            const juce::SHA256 sha (file);

            if (sha.toHexString().toLowerCase() != head.sha256)
            {
                error = "SHA-256 mismatch for " + file.getFullPathName();
                return nullptr;
            }
        }

        const ModelIO& io = head.io;

        if (io.frameSize != frameSize || io.channels != channels || io.layout != layout
            || io.hasAudioInput != hasAudioInput || io.controlInputs.size() != controls.size())
        {
            error = "Head " + head.displayName + " does not match the manifest-wide frame size, channel count, "
                    "audio layout or control input count";
            return nullptr;
        }

        for (size_t i = 0; i < controls.size(); ++i)
        {
            if ((size_t) io.controlInputs[i].elementCount() != controls[i].size())
            {
                error = "Head " + head.displayName + " changes the size of control input " + juce::String ((int) i);
                return nullptr;
            }
        }

        auto instance = std::make_unique<Instance>();
        instance->head = head;

        try
        {
            Ort::SessionOptions sessionOptions;
            sessionOptions.SetIntraOpNumThreads (options.intraOpThreads);
            sessionOptions.SetInterOpNumThreads (1);
            sessionOptions.SetGraphOptimizationLevel (GraphOptimizationLevel::ORT_ENABLE_ALL);
            sessionOptions.SetExecutionMode (ExecutionMode::ORT_SEQUENTIAL);
            sessionOptions.AddConfigEntry ("session.intra_op.allow_spinning", "0");

           #if JUCE_WINDOWS
            const wchar_t* modelPath = file.getFullPathName().toWideCharPointer();
           #else
            const char* modelPath = file.getFullPathName().toRawUTF8();
           #endif

            instance->session = Ort::Session (ortEnv(), modelPath, sessionOptions);

            Ort::AllocatorWithDefaultOptions allocator;
            std::set<std::string> modelInputs, modelOutputs;

            const size_t numInputs = instance->session.GetInputCount();
            const size_t numOutputs = instance->session.GetOutputCount();

            std::vector<std::string> inputNames, outputNames;

            for (size_t i = 0; i < numInputs; ++i)
            {
                auto name = instance->session.GetInputNameAllocated (i, allocator);
                inputNames.emplace_back (name.get());
                modelInputs.insert (inputNames.back());
            }

            for (size_t i = 0; i < numOutputs; ++i)
            {
                auto name = instance->session.GetOutputNameAllocated (i, allocator);
                outputNames.emplace_back (name.get());
                modelOutputs.insert (outputNames.back());
            }

            std::set<std::string> described;

            auto checkInput = [&] (const juce::String& name, const std::vector<std::int64_t>& shape) -> bool
            {
                const auto it = std::find (inputNames.begin(), inputNames.end(), std::string (name.toRawUTF8()));

                if (it == inputNames.end())
                {
                    error = "The model has no input named \"" + name + "\"";
                    return false;
                }

                described.insert (*it);
                return checkTensor (instance->session.GetInputTypeInfo ((size_t) (it - inputNames.begin())),
                                    shape, "Input \"" + name + "\"", error);
            };

            auto checkOutput = [&] (const juce::String& name, const std::vector<std::int64_t>& shape) -> bool
            {
                const auto it = std::find (outputNames.begin(), outputNames.end(), std::string (name.toRawUTF8()));

                if (it == outputNames.end())
                {
                    error = "The model has no output named \"" + name + "\"";
                    return false;
                }

                return checkTensor (instance->session.GetOutputTypeInfo ((size_t) (it - outputNames.begin())),
                                    shape, "Output \"" + name + "\"", error);
            };

            if (io.hasAudioInput && ! checkInput (io.audioInput.name, io.audioInput.shape))
                return nullptr;

            for (const auto& c : io.controlInputs)
                if (! checkInput (c.name, c.shape))
                    return nullptr;

            for (const auto& s : io.states)
                if (! checkInput (s.inputName, s.shape))
                    return nullptr;

            if (! checkOutput (io.audioOutput.name, io.audioOutput.shape))
                return nullptr;

            for (const auto& s : io.states)
                if (! checkOutput (s.outputName, s.shape))
                    return nullptr;

            for (const auto& name : modelInputs)
            {
                if (described.find (name) == described.end())
                {
                    error = "The model input \"" + juce::String (name) + "\" is not described in the manifest";
                    return nullptr;
                }
            }

            // Buffers. They are created once and stay at fixed addresses, bound to the session through IoBinding,
            // so a call to Run() does not allocate input or output tensors.
            const size_t frameElements = (size_t) frameSize * (size_t) channels;

            if (io.hasAudioInput)
                instance->audioIn.assign (frameElements, 0.0f);

            instance->audioOut.assign (frameElements, 0.0f);

            for (const auto& c : io.controlInputs)
                instance->controls.emplace_back ((size_t) c.elementCount(), 0.0f);

            for (const auto& s : io.states)
            {
                instance->stateIn.emplace_back ((size_t) s.elementCount(), 0.0f);
                instance->stateOut.emplace_back ((size_t) s.elementCount(), 0.0f);
            }

            const Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault);

            instance->values.reserve (2 + io.controlInputs.size() + 2 * io.states.size());
            instance->binding = Ort::IoBinding (instance->session);

            auto bindInput = [&] (const juce::String& name, std::vector<float>& buffer, const std::vector<std::int64_t>& shape)
            {
                instance->values.push_back (Ort::Value::CreateTensor<float> (memoryInfo, buffer.data(), buffer.size(),
                                                                            shape.data(), shape.size()));
                instance->binding.BindInput (name.toRawUTF8(), instance->values.back());
            };

            auto bindOutput = [&] (const juce::String& name, std::vector<float>& buffer, const std::vector<std::int64_t>& shape)
            {
                instance->values.push_back (Ort::Value::CreateTensor<float> (memoryInfo, buffer.data(), buffer.size(),
                                                                            shape.data(), shape.size()));
                instance->binding.BindOutput (name.toRawUTF8(), instance->values.back());
            };

            if (io.hasAudioInput)
                bindInput (io.audioInput.name, instance->audioIn, io.audioInput.shape);

            for (size_t i = 0; i < io.controlInputs.size(); ++i)
                bindInput (io.controlInputs[i].name, instance->controls[i], io.controlInputs[i].shape);

            for (size_t i = 0; i < io.states.size(); ++i)
                bindInput (io.states[i].inputName, instance->stateIn[i], io.states[i].shape);

            bindOutput (io.audioOutput.name, instance->audioOut, io.audioOutput.shape);

            for (size_t i = 0; i < io.states.size(); ++i)
                bindOutput (io.states[i].outputName, instance->stateOut[i], io.states[i].shape);

            // Warm-up run: surfaces runtime errors now and primes ONNX Runtime's internal allocations.
            if (! instance->run())
            {
                error = "The warm-up inference of " + head.displayName + " failed";
                return nullptr;
            }

            instance->resetStates();
            std::fill (instance->audioOut.begin(), instance->audioOut.end(), 0.0f);
        }
        catch (const Ort::Exception& e)
        {
            error = "ONNX Runtime error while loading " + head.displayName + ": " + juce::String::fromUTF8 (e.what());
            return nullptr;
        }
        catch (const std::exception& e)
        {
            error = "Error while loading " + head.displayName + ": " + juce::String::fromUTF8 (e.what());
            return nullptr;
        }

        return instance;
    }

    // ------------------------------------------------------------------ audio thread

    int freeRetiredSlots() const noexcept
    {
        int n = 0;

        for (const auto& slot : retired)
            if (slot.load (std::memory_order_acquire) == nullptr)
                ++n;

        return n;
    }

    bool retire (Instance* instance) noexcept
    {
        for (auto& slot : retired)
        {
            Instance* expected = nullptr;

            if (slot.compare_exchange_strong (expected, instance, std::memory_order_acq_rel))
                return true;
        }

        return false;
    }

    void adoptPending() noexcept
    {
        if (fading != nullptr && fadeDone && retire (fading))
        {
            fading = nullptr;
            fadeDone = false;
        }

        if (pending.load (std::memory_order_acquire) == nullptr)
            return;

        // A swap may retire two instances. If the garbage slots are still full, try again on the next block.
        if (freeRetiredSlots() < 2)
            return;

        Instance* next = pending.exchange (nullptr, std::memory_order_acq_rel);

        if (next == nullptr)
            return;

        if (fading != nullptr)
        {
            retire (fading);
            fading = nullptr;
            fadeDone = false;
        }

        if (options.carryStateOnSwap && active != nullptr && ! active->failed
            && active->stateIn.size() == next->stateIn.size())
        {
            bool sameLayout = true;

            for (size_t i = 0; i < next->stateIn.size(); ++i)
                sameLayout = sameLayout && active->stateIn[i].size() == next->stateIn[i].size();

            if (sameLayout)
                for (size_t i = 0; i < next->stateIn.size(); ++i)
                    std::memcpy (next->stateIn[i].data(), active->stateIn[i].data(),
                                 next->stateIn[i].size() * sizeof (float));
        }

        if (active != nullptr)
        {
            if (fadeLen > 0 && ! active->failed)
            {
                fading = active;
                fadePos = 0;
                fadeDone = false;
            }
            else
            {
                retire (active);
            }
        }

        active = next;
        activeYear.store (next->head.year, std::memory_order_release);
        activeHead.store (next->head.headId, std::memory_order_release);
    }

    void reset() noexcept
    {
        if (! prepared.load())
            return;

        adoptPending();

        std::fill (inAcc.begin(), inAcc.end(), 0.0f);
        std::fill (outCur.begin(), outCur.end(), 0.0f);
        std::fill (outNext.begin(), outNext.end(), 0.0f);
        fill = 0;

        if (active != nullptr)
            active->resetStates();

        if (fading != nullptr && retire (fading))
        {
            fading = nullptr;
            fadeDone = false;
        }
    }

    void setControl (int index, const float* values, int count) noexcept
    {
        if (index < 0 || (size_t) index >= controls.size() || values == nullptr || count <= 0)
            return;

        auto& dst = controls[(size_t) index];
        std::memcpy (dst.data(), values, sizeof (float) * (size_t) std::min ((int) dst.size(), count));
    }

    void packAudio (const std::vector<float>& planar, std::vector<float>& model) const noexcept
    {
        if (layout == AudioLayout::channelsFirst)
        {
            std::memcpy (model.data(), planar.data(), planar.size() * sizeof (float));
            return;
        }

        for (int c = 0; c < channels; ++c)
            for (int t = 0; t < frameSize; ++t)
                model[(size_t) t * (size_t) channels + (size_t) c] = planar[(size_t) c * (size_t) frameSize + (size_t) t];
    }

    void unpackAudio (const std::vector<float>& model, std::vector<float>& planar) const noexcept
    {
        if (layout == AudioLayout::channelsFirst)
        {
            std::memcpy (planar.data(), model.data(), planar.size() * sizeof (float));
            return;
        }

        for (int c = 0; c < channels; ++c)
            for (int t = 0; t < frameSize; ++t)
                planar[(size_t) c * (size_t) frameSize + (size_t) t] = model[(size_t) t * (size_t) channels + (size_t) c];
    }

    bool runInstance (Instance& instance, std::vector<float>& planarOut) noexcept
    {
        if (instance.failed)
            return false;

        if (hasAudioInput)
            packAudio (inAcc, instance.audioIn);

        for (size_t i = 0; i < controls.size(); ++i)
            std::memcpy (instance.controls[i].data(), controls[i].data(), controls[i].size() * sizeof (float));

        if (! instance.run())
            return false;

        unpackAudio (instance.audioOut, planarOut);
        return true;
    }

    void runFrame() noexcept
    {
        const bool ok = active != nullptr && runInstance (*active, outNext);

        if (! ok)
            std::fill (outNext.begin(), outNext.end(), 0.0f);

        if (fading != nullptr && ! fadeDone)
        {
            if (! runInstance (*fading, fadeScratch))
                std::fill (fadeScratch.begin(), fadeScratch.end(), 0.0f);

            for (int t = 0; t < frameSize; ++t)
            {
                const float gain = std::min (1.0f, (float) (fadePos + t + 1) / (float) fadeLen);

                for (int c = 0; c < channels; ++c)
                {
                    const size_t index = (size_t) c * (size_t) frameSize + (size_t) t;
                    outNext[index] = gain * outNext[index] + (1.0f - gain) * fadeScratch[index];
                }
            }

            fadePos += frameSize;

            if (fadePos >= fadeLen)
            {
                if (retire (fading))
                    fading = nullptr;
                else
                    fadeDone = true;
            }
        }

        outCur.swap (outNext);
    }

    void process (const float* const* inputs, int numInputs, float* const* outputs, int numOutputs, int numSamples) noexcept
    {
        if (! prepared.load (std::memory_order_acquire) || numSamples <= 0 || numOutputs <= 0 || outputs == nullptr)
            return;

        adoptPending();

        int done = 0;

        while (done < numSamples)
        {
            const int n = std::min (numSamples - done, frameSize - fill);

            for (int c = 0; c < numOutputs; ++c)
            {
                const int modelChannel = std::min (c, channels - 1);
                std::memcpy (outputs[c] + done,
                             outCur.data() + (size_t) modelChannel * (size_t) frameSize + (size_t) fill,
                             sizeof (float) * (size_t) n);
            }

            for (int c = 0; c < channels; ++c)
            {
                float* dst = inAcc.data() + (size_t) c * (size_t) frameSize + (size_t) fill;

                if (inputs != nullptr && numInputs > 0 && inputs[std::min (c, numInputs - 1)] != nullptr)
                    std::memcpy (dst, inputs[std::min (c, numInputs - 1)] + done, sizeof (float) * (size_t) n);
                else
                    std::fill (dst, dst + n, 0.0f);
            }

            fill += n;
            done += n;

            if (fill == frameSize)
            {
                runFrame();
                fill = 0;
            }
        }
    }

    // ------------------------------------------------------------------ state

    std::atomic<bool> prepared { false };
    ModelManifest manifest;
    juce::File modelsRoot;
    Options options;

    int frameSize = 0;
    int channels = 0;
    bool hasAudioInput = false;
    AudioLayout layout = AudioLayout::channelsFirst;
    int fadeLen = 0;

    // audio thread only
    std::vector<float> inAcc, outCur, outNext, fadeScratch;
    std::vector<std::vector<float>> controls;
    int fill = 0;
    Instance* active = nullptr;
    Instance* fading = nullptr;
    int fadePos = 0;
    bool fadeDone = false;

    std::atomic<Instance*> pending { nullptr };
    std::array<std::atomic<Instance*>, kRetiredSlots> retired;

    std::atomic<int> activeYear { -1 };
    std::atomic<int> activeHead { -1 };
    std::atomic<int> loadState { (int) LoadState::idle };

    juce::WaitableEvent wakeEvent;
    juce::CriticalSection requestLock, callbackLock;
    mutable juce::CriticalSection errorLock;
    std::optional<HeadInfo> request;
    bool hasRequest = false;
    LoadCallback loadCallback;
    juce::String lastError;
};

// ---------------------------------------------------------------------------------------------------------------
InferenceEngine::InferenceEngine() : impl (std::make_unique<Impl>()) {}
InferenceEngine::~InferenceEngine() = default;

bool InferenceEngine::prepare (const ModelManifest& manifest, const juce::File& modelsRoot, const Options& options, juce::String& error)
{
    return impl->prepare (manifest, modelsRoot, options, error);
}

void InferenceEngine::setLoadCallback (LoadCallback callback)    { impl->setLoadCallback (std::move (callback)); }
void InferenceEngine::requestHead (int year, int headId)         { impl->requestHead (year, headId); }
void InferenceEngine::reset() noexcept                           { impl->reset(); }
void InferenceEngine::setControl (int index, const float* values, int count) noexcept { impl->setControl (index, values, count); }

void InferenceEngine::process (const float* const* inputs, int numInputs, float* const* outputs, int numOutputs, int numSamples) noexcept
{
    impl->process (inputs, numInputs, outputs, numOutputs, numSamples);
}

bool InferenceEngine::isPrepared() const noexcept        { return impl->prepared.load(); }
int InferenceEngine::getModelSampleRate() const noexcept { return kModelSampleRate; }
int InferenceEngine::getFrameSize() const noexcept       { return impl->prepared.load() ? impl->frameSize : 0; }
int InferenceEngine::getChannels() const noexcept        { return impl->prepared.load() ? impl->channels : 0; }
int InferenceEngine::getLatencySamples() const noexcept  { return getFrameSize(); }
int InferenceEngine::getNumControlInputs() const noexcept { return impl->prepared.load() ? (int) impl->controls.size() : 0; }
bool InferenceEngine::isHeadActive() const noexcept      { return impl->activeYear.load (std::memory_order_acquire) >= 0; }
int InferenceEngine::getActiveYear() const noexcept      { return impl->activeYear.load (std::memory_order_acquire); }
int InferenceEngine::getActiveHead() const noexcept      { return impl->activeHead.load (std::memory_order_acquire); }
InferenceEngine::LoadState InferenceEngine::getLoadState() const noexcept { return (LoadState) impl->loadState.load(); }
juce::String InferenceEngine::getLastError() const       { return impl->getLastError(); }
void InferenceEngine::collectGarbage()                   { impl->collectGarbage(); }
} // namespace pssm
