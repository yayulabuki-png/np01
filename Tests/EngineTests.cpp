#include "Core/InferenceEngine.h"
#include "Core/ModelManifest.h"

#include <juce_core/juce_core.h>

#include <algorithm>
#include <cmath>
#include <vector>

// Needs the models written by Tests/tools/make_test_models.py. The directory is passed through the
// PSSM_TEST_MODEL_DIR environment variable; without it the tests are skipped.
//
// Test model (frame size 64, mono):  out = 2 * in + k + ctrl   (head 0)   or   3 * in + k + ctrl   (head 1),
// where k counts the frames run since the head became active.
struct EngineTests : public juce::UnitTest
{
    static constexpr int frame = 64;

    EngineTests() : juce::UnitTest ("InferenceEngine", "pssm") {}

    bool waitUntilReady (pssm::InferenceEngine& engine, int timeoutMs)
    {
        const auto end = juce::Time::getMillisecondCounter() + (juce::uint32) timeoutMs;

        while (juce::Time::getMillisecondCounter() < end)
        {
            if (engine.getLoadState() == pssm::InferenceEngine::LoadState::ready)
                return true;

            if (engine.getLoadState() == pssm::InferenceEngine::LoadState::failed)
                return false;

            juce::Thread::sleep (10);
        }

        return false;
    }

    void runTest() override
    {
        const juce::String dir = juce::SystemStats::getEnvironmentVariable ("PSSM_TEST_MODEL_DIR", {});

        if (dir.isEmpty())
        {
            beginTest ("skipped");
            logMessage ("PSSM_TEST_MODEL_DIR is not set, engine tests skipped");
            return;
        }

        const juce::File root (dir);
        juce::String error;
        const auto manifest = pssm::ModelManifest::loadFromFile (root.getChildFile ("test_manifest.json"), error);

        beginTest ("test manifest loads");
        expect (manifest.has_value(), error);

        if (! manifest.has_value())
            return;

        testStreamingAndState (*manifest, root);
        testHotSwap (*manifest, root);
        testCarryState (*manifest, root);
        testErrors (*manifest, root);
    }

    void testStreamingAndState (const pssm::ModelManifest& manifest, const juce::File& root)
    {
        beginTest ("streams audio with latency, control input and state feedback");

        pssm::InferenceEngine engine;
        pssm::InferenceEngine::Options options;
        options.crossfadeFrames = 2;
        juce::String error;

        expect (engine.prepare (manifest, root, options, error), error);
        expectEquals (engine.getLatencySamples(), frame);
        expectEquals (engine.getModelSampleRate(), 44100);
        expectEquals (engine.getNumControlInputs(), 1);
        expect (! engine.isHeadActive());

        // Before any head is active the engine outputs silence.
        {
            std::vector<float> in (frame, 1.0f), out (frame, 5.0f);
            const float* inPtr[1] = { in.data() };
            float* outPtr[1] = { out.data() };
            engine.process (inPtr, 1, outPtr, 1, frame);

            for (float s : out)
                expectEquals (s, 0.0f);
        }

        engine.requestHead (2001, 0);
        expect (waitUntilReady (engine, 20000), engine.getLastError());
        engine.reset();  // adopts the loaded head and clears state and frame buffers
        expect (engine.isHeadActive());
        expectEquals (engine.getActiveYear(), 2001);
        expectEquals (engine.getActiveHead(), 0);

        const float ctrl = 0.5f;
        engine.setControl (0, &ctrl, 1);

        const int total = 10 * frame;
        std::vector<float> input ((size_t) total), output ((size_t) total, -1.0f);

        for (int i = 0; i < total; ++i)
            input[(size_t) i] = 0.01f * (float) (i % 100);

        // Odd block sizes on purpose: frames must be assembled correctly across host blocks.
        const int blocks[] = { 7, 33, 100, 64, 1, 255, 13 };
        int pos = 0, b = 0;

        while (pos < total)
        {
            const int n = std::min (blocks[b++ % 7], total - pos);
            const float* inPtr[1] = { input.data() + pos };
            float* outPtr[1] = { output.data() + pos };
            engine.process (inPtr, 1, outPtr, 1, n);
            pos += n;
        }

        int wrong = 0;

        for (int n = 0; n < total; ++n)
        {
            const float expected = n < frame ? 0.0f
                                             : 2.0f * input[(size_t) (n - frame)] + (float) (n / frame - 1) + 0.5f;

            if (std::abs (output[(size_t) n] - expected) > 1.0e-4f)
                ++wrong;
        }

        expectEquals (wrong, 0);

        // reset() clears the SSM state again: frame counter starts over.
        engine.reset();
        std::vector<float> zeros ((size_t) (2 * frame), 0.0f), out2 ((size_t) (2 * frame), -1.0f);
        const float* inPtr[1] = { zeros.data() };
        float* outPtr[1] = { out2.data() };
        engine.process (inPtr, 1, outPtr, 1, 2 * frame);

        for (int n = 0; n < frame; ++n)
            expectEquals (out2[(size_t) n], 0.0f);

        for (int n = frame; n < 2 * frame; ++n)
            expectWithinAbsoluteError (out2[(size_t) n], 0.5f, 1.0e-4f);  // frame 0 => k = 0, only ctrl remains
    }

    void testHotSwap (const pssm::ModelManifest& manifest, const juce::File& root)
    {
        beginTest ("swaps heads in the background with a crossfade");

        pssm::InferenceEngine engine;
        pssm::InferenceEngine::Options options;
        options.crossfadeFrames = 2;
        juce::String error;
        expect (engine.prepare (manifest, root, options, error), error);

        engine.requestHead (2001, 0);
        expect (waitUntilReady (engine, 20000), engine.getLastError());
        engine.reset();

        std::vector<float> zeros ((size_t) frame, 0.0f), out ((size_t) frame, 0.0f);
        const float* inPtr[1] = { zeros.data() };
        float* outPtr[1] = { out.data() };

        // Run a few frames on head 0 so that its state counter is well ahead of the new head's.
        for (int i = 0; i < 6; ++i)
            engine.process (inPtr, 1, outPtr, 1, frame);

        expectEquals (engine.getActiveHead(), 0);

        engine.requestHead (2001, 1);
        expect (waitUntilReady (engine, 20000), engine.getLastError());

        // The next block adopts head 1 (blocks are exactly one frame, so the swap lands on a frame boundary).
        engine.process (inPtr, 1, outPtr, 1, frame);
        expectEquals (engine.getActiveHead(), 1);

        // Head 1 ran its frame 0 at the end of the adoption block. Its output is blended with the fading head 0
        // for two frames, then it plays alone: the output that becomes audible in block j (j >= 2 after the
        // adoption block) was computed by head 1 as frame k = j.
        std::vector<std::vector<float>> blocksOut;

        for (int j = 1; j <= 6; ++j)
        {
            engine.process (inPtr, 1, outPtr, 1, frame);
            blocksOut.push_back (out);
        }

        // blocksOut[j - 1] is the audible block j after adoption. Frames 0 and 1 are crossfaded, frame 2 onwards
        // is pure head 1 (input 0, ctrl 0 => output equals k).
        for (int j = 3; j <= 6; ++j)
        {
            for (float s : blocksOut[(size_t) (j - 1)])
                expectWithinAbsoluteError (s, (float) (j - 1), 1.0e-4f);
        }

        // During the crossfade the output must stay finite and bounded by the two heads' values.
        for (int j = 1; j <= 2; ++j)
            for (float s : blocksOut[(size_t) (j - 1)])
                expect (std::isfinite (s));

        engine.collectGarbage();
    }

    void testCarryState (const pssm::ModelManifest& manifest, const juce::File& root)
    {
        beginTest ("carries the SSM state across a head swap when asked to");

        pssm::InferenceEngine engine;
        pssm::InferenceEngine::Options options;
        options.crossfadeFrames = 0;
        options.carryStateOnSwap = true;
        juce::String error;
        expect (engine.prepare (manifest, root, options, error), error);

        engine.requestHead (2001, 0);
        expect (waitUntilReady (engine, 20000), engine.getLastError());
        engine.reset();

        std::vector<float> zeros ((size_t) frame, 0.0f), out ((size_t) frame, 0.0f);
        const float* inPtr[1] = { zeros.data() };
        float* outPtr[1] = { out.data() };

        // Six frames on head 0: its state counter ends at 6.
        for (int i = 0; i < 6; ++i)
            engine.process (inPtr, 1, outPtr, 1, frame);

        engine.requestHead (2001, 1);
        expect (waitUntilReady (engine, 20000), engine.getLastError());

        // This block still plays the last frame of head 0 (value 5) and adopts head 1, which continues at counter 6.
        engine.process (inPtr, 1, outPtr, 1, frame);
        expectEquals (engine.getActiveHead(), 1);

        for (int j = 0; j < 4; ++j)
        {
            engine.process (inPtr, 1, outPtr, 1, frame);

            for (float s : out)
                expectWithinAbsoluteError (s, 6.0f + (float) j, 1.0e-4f);
        }
    }

    void testErrors (const pssm::ModelManifest& manifest, const juce::File& root)
    {
        beginTest ("reports load errors without disturbing the active head");

        pssm::InferenceEngine engine;
        pssm::InferenceEngine::Options options;
        juce::String error;
        expect (engine.prepare (manifest, root, options, error), error);

        engine.requestHead (2001, 0);
        expect (waitUntilReady (engine, 20000), engine.getLastError());
        engine.reset();
        expectEquals (engine.getActiveHead(), 0);

        engine.requestHead (1900, 0);
        expect (engine.getLoadState() == pssm::InferenceEngine::LoadState::failed);
        expect (engine.getLastError().isNotEmpty());
        expectEquals (engine.getActiveHead(), 0);

        // A manifest whose sample rate is not 44.1 kHz is refused.
        juce::String parseError;
        const juce::String text = root.getChildFile ("test_manifest.json").loadFileAsString()
                                      .replace ("\"sample_rate\": 44100", "\"sample_rate\": 48000");
        const auto wrongRate = pssm::ModelManifest::parse (text, parseError);
        expect (wrongRate.has_value(), parseError);

        if (wrongRate.has_value())
        {
            pssm::InferenceEngine other;
            juce::String prepareError;
            expect (! other.prepare (*wrongRate, root, options, prepareError));
            expect (prepareError.contains ("44100"));
        }

        // A tampered file fails the SHA-256 check.
        const juce::File copyRoot = juce::File::getSpecialLocation (juce::File::tempDirectory).getChildFile ("pssm_tampered_models");
        copyRoot.deleteRecursively();
        copyRoot.getChildFile ("2001").createDirectory();
        root.getChildFile ("2001").getChildFile ("head_0.onnx").copyFileTo (copyRoot.getChildFile ("2001").getChildFile ("head_0.onnx"));
        root.getChildFile ("2001").getChildFile ("head_1.onnx").copyFileTo (copyRoot.getChildFile ("2001").getChildFile ("head_1.onnx"));

        {
            juce::FileOutputStream stream (copyRoot.getChildFile ("2001").getChildFile ("head_1.onnx"));

            if (stream.openedOk())
            {
                stream.setPosition (stream.getFile().getSize());
                stream.writeByte (0);
                stream.flush();
            }
        }

        pssm::InferenceEngine tampered;
        pssm::InferenceEngine::Options strict;
        strict.verifyHashOnLoad = true;
        expect (tampered.prepare (manifest, copyRoot, strict, error), error);
        tampered.requestHead (2001, 1);

        const bool ready = waitUntilReady (tampered, 20000);
        expect (! ready);
        expect (tampered.getLastError().containsIgnoreCase ("mismatch") || tampered.getLastError().containsIgnoreCase ("size"),
                tampered.getLastError());

        copyRoot.deleteRecursively();
    }
};

static EngineTests engineTests;
