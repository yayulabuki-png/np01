#include "Core/InferenceEngine.h"
#include "Core/ModelManifest.h"

#include <juce_core/juce_core.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

// End-to-end tests with the converted Piano-SSM XL models. They need
//   PSSM_MODEL_DIR   folder written by tools/convert_pianossm.py (models_manifest.json + <year>/head_0.onnx)
//   PSSM_PARITY_DIR  folder with midi.f32 / audio.f32 / parity.json from the same run (PyTorch reference output)
// and are skipped when PSSM_MODEL_DIR is not set.
struct RealModelTests : public juce::UnitTest
{
    RealModelTests() : juce::UnitTest ("PianoSSM real models", "pssm") {}

    static std::vector<float> readFloats (const juce::File& file)
    {
        std::vector<float> data;
        juce::FileInputStream stream (file);

        if (! stream.openedOk())
            return data;

        data.resize ((size_t) (stream.getTotalLength() / (juce::int64) sizeof (float)));
        stream.read (data.data(), (int) (data.size() * sizeof (float)));
        return data;
    }

    static bool waitReady (pssm::InferenceEngine& engine)
    {
        const auto end = juce::Time::getMillisecondCounter() + 60000u;

        while (juce::Time::getMillisecondCounter() < end)
        {
            const auto state = engine.getLoadState();

            if (state == pssm::InferenceEngine::LoadState::ready)
                return true;

            if (state == pssm::InferenceEngine::LoadState::failed)
                return false;

            juce::Thread::sleep (10);
        }

        return false;
    }

    void runTest() override
    {
        const juce::String modelDir = juce::SystemStats::getEnvironmentVariable ("PSSM_MODEL_DIR", {});

        if (modelDir.isEmpty())
        {
            beginTest ("skipped");
            logMessage ("PSSM_MODEL_DIR is not set, real model tests skipped");
            return;
        }

        const juce::File root (modelDir);
        juce::String error;
        const auto manifest = pssm::ModelManifest::loadFromFile (root.getChildFile ("models_manifest.json"), error);

        beginTest ("generated manifest loads and describes 10 year heads");
        expect (manifest.has_value(), error);

        if (! manifest.has_value())
            return;

        expectEquals (manifest->getSampleRate(), 44100);
        expectEquals ((int) manifest->getYears().size(), 10);
        expectEquals (manifest->getBaseIO().channels, 1);
        expect (! manifest->getBaseIO().hasAudioInput);
        expectEquals ((int) manifest->getBaseIO().states.size(), 4);

        const int frame = manifest->getBaseIO().frameSize;
        const auto& midiSpec = manifest->getBaseIO().controlInputs.at (0);
        const int midiValues = (int) midiSpec.elementCount();
        expectEquals (midiValues % 88, 0);

        testParity (*manifest, root, frame, midiValues);
        testAllHeadsAndSwap (*manifest, root, frame, midiValues);
        testSpeed (*manifest, root, frame, midiValues);
    }

    void testParity (const pssm::ModelManifest& manifest, const juce::File& root, int frame, int midiValues)
    {
        beginTest ("C++ engine reproduces the PyTorch model");

        const juce::String parityDir = juce::SystemStats::getEnvironmentVariable ("PSSM_PARITY_DIR", {});

        if (parityDir.isEmpty())
        {
            logMessage ("PSSM_PARITY_DIR is not set, skipped");
            return;
        }

        const juce::File dir (parityDir);
        const auto midi = readFloats (dir.getChildFile ("midi.f32"));
        const auto reference = readFloats (dir.getChildFile ("audio.f32"));
        const auto info = juce::JSON::parse (dir.getChildFile ("parity.json").loadFileAsString());

        const int year = (int) info.getProperty ("year", 0);
        const int head = (int) info.getProperty ("head", 0);
        const int frames = (int) info.getProperty ("frames", 0);

        expect (frames > 0 && (int) reference.size() == frames * frame, "reference audio size does not match the manifest frame size");
        expect ((int) midi.size() == frames * midiValues, "reference MIDI size does not match the manifest");

        if (frames <= 0 || (int) reference.size() != frames * frame || (int) midi.size() != frames * midiValues)
            return;

        pssm::InferenceEngine engine;
        pssm::InferenceEngine::Options options;
        juce::String error;
        expect (engine.prepare (manifest, root, options, error), error);

        engine.requestHead (year, head);
        expect (waitReady (engine), engine.getLastError());
        engine.reset();

        // The audio of frame k is played during call k + 1 (one frame of latency).
        std::vector<float> produced;
        std::vector<float> block ((size_t) frame, 0.0f);
        float* outPtr[1] = { block.data() };

        for (int k = 0; k <= frames; ++k)
        {
            std::vector<float> controls ((size_t) midiValues, 0.0f);

            if (k < frames)
                std::copy_n (midi.data() + (size_t) k * (size_t) midiValues, midiValues, controls.begin());

            engine.setControl (0, controls.data(), midiValues);
            engine.process (nullptr, 0, outPtr, 1, frame);

            if (k >= 1)
                produced.insert (produced.end(), block.begin(), block.end());
        }

        double sumSquares = 0.0;
        float maxError = 0.0f;

        for (size_t i = 0; i < reference.size(); ++i)
        {
            sumSquares += (double) reference[i] * (double) reference[i];
            maxError = std::max (maxError, std::abs (produced[i] - reference[i]));
        }

        const double rms = std::sqrt (sumSquares / (double) reference.size());
        logMessage ("parity: reference rms " + juce::String (rms, 6) + ", max abs error " + juce::String (maxError, 9));

        expect (rms > 1.0e-3, "reference is (nearly) silent");
        expect ((double) maxError < 1.0e-3 * rms, "C++ engine output differs from the PyTorch reference");
    }

    void testAllHeadsAndSwap (const pssm::ModelManifest& manifest, const juce::File& root, int frame, int midiValues)
    {
        beginTest ("every year loads and swapping keeps the sound going");

        pssm::InferenceEngine engine;
        pssm::InferenceEngine::Options options;
        options.carryStateOnSwap = true;
        juce::String error;
        expect (engine.prepare (manifest, root, options, error), error);

        // A sustained chord so that there is always something ringing.
        std::vector<float> controls ((size_t) midiValues, 0.0f);

        for (int step = 0; step < midiValues / 88; ++step)
            for (int note : { 39, 43, 46, 51 })
                controls[(size_t) step * 88 + (size_t) note] = 80.0f / 127.0f;

        std::vector<float> block ((size_t) frame, 0.0f);
        float* outPtr[1] = { block.data() };
        bool first = true;

        for (int year : manifest.getYears())
        {
            engine.requestHead (year, 0);
            expect (waitReady (engine), "year " + juce::String (year) + ": " + engine.getLastError());

            if (first)
            {
                engine.reset();
                first = false;
            }

            double energy = 0.0;

            for (int k = 0; k < 6; ++k)
            {
                engine.setControl (0, controls.data(), midiValues);
                engine.process (nullptr, 0, outPtr, 1, frame);

                for (float s : block)
                {
                    expect (std::isfinite (s), "non-finite output");
                    energy += (double) s * (double) s;
                }
            }

            expectEquals (engine.getActiveYear(), year);
            expect (energy > 1.0e-6, "year " + juce::String (year) + " is silent");
        }

        engine.collectGarbage();
    }

    void testSpeed (const pssm::ModelManifest& manifest, const juce::File& root, int frame, int midiValues)
    {
        beginTest ("runs faster than real time on one thread");

        pssm::InferenceEngine engine;
        pssm::InferenceEngine::Options options;
        options.intraOpThreads = 1;
        juce::String error;
        expect (engine.prepare (manifest, root, options, error), error);

        engine.requestHead (manifest.getDefaultYear(), manifest.getDefaultHead());
        expect (waitReady (engine), engine.getLastError());
        engine.reset();

        std::vector<float> controls ((size_t) midiValues, 0.0f);

        for (int step = 0; step < midiValues / 88; ++step)
            for (int note : { 30, 42, 54, 66, 78 })
                controls[(size_t) step * 88 + (size_t) note] = 90.0f / 127.0f;

        engine.setControl (0, controls.data(), midiValues);

        std::vector<float> block ((size_t) frame, 0.0f);
        float* outPtr[1] = { block.data() };

        for (int k = 0; k < 20; ++k)
            engine.process (nullptr, 0, outPtr, 1, frame);

        const int frames = std::max (20, 6 * 44100 / frame);
        const auto start = std::chrono::steady_clock::now();

        for (int k = 0; k < frames; ++k)
            engine.process (nullptr, 0, outPtr, 1, frame);

        const double seconds = std::chrono::duration<double> (std::chrono::steady_clock::now() - start).count();
        const double audioSeconds = (double) frames * (double) frame / 44100.0;
        const double rtf = seconds / audioSeconds;

        logMessage ("C++ engine: frame " + juce::String (frame) + " samples (" + juce::String (1000.0 * frame / 44100.0, 2)
                    + " ms), real-time factor " + juce::String (rtf, 3) + " on one thread");
        expect (rtf < 1.0, "the model does not run in real time on this machine");
    }
};

static RealModelTests realModelTests;
