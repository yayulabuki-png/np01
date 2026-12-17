#include "Core/ModelManifest.h"

#include <juce_core/juce_core.h>

namespace
{
    juce::String validManifest()
    {
        return R"json({
          "schema_version": 1,
          "model_family": "Test",
          "sample_rate": 44100,
          "default": { "year": 2002, "head": 1 },
          "io": {
            "frame_size": 64,
            "channels": 1,
            "audio_input": { "name": "audio_in", "shape": [1, 1, 64] },
            "audio_output": { "name": "audio_out", "shape": [1, 1, 64] },
            "control_inputs": [ { "name": "ctrl", "shape": [1, 1, 1] } ],
            "states": [ { "input": "state_in", "output": "state_out", "shape": [1, 1, 1] } ]
          },
          "years": [
            { "year": 2002, "heads": [
              { "id": 1, "file": "2002/b.onnx", "sha256": "1111111111111111111111111111111111111111111111111111111111111111" },
              { "id": 0, "file": "2002/a.onnx", "sha256": "2222222222222222222222222222222222222222222222222222222222222222" }
            ] },
            { "year": 2001, "heads": [
              { "id": 0, "name": "Custom", "file": "2001/a.onnx", "sha256": "3333333333333333333333333333333333333333333333333333333333333333",
                "size_bytes": 10 }
            ] }
          ]
        })json";
    }

    juce::String replaced (const juce::String& from, const juce::String& to)
    {
        return validManifest().replace (from, to);
    }
}

struct ManifestTests : public juce::UnitTest
{
    ManifestTests() : juce::UnitTest ("ModelManifest", "pssm") {}

    bool parseFails (const juce::String& json, const juce::String& expectedFragment)
    {
        juce::String error;
        const auto m = pssm::ModelManifest::parse (json, error);

        if (m.has_value())
            return false;

        return error.containsIgnoreCase (expectedFragment);
    }

    void runTest() override
    {
        beginTest ("parses a valid manifest and sorts years and heads");
        {
            juce::String error;
            const auto m = pssm::ModelManifest::parse (validManifest(), error);
            expect (m.has_value(), "valid manifest should parse: " + error);

            if (m.has_value())
            {
                expectEquals (m->getSampleRate(), 44100);
                expectEquals (m->getDefaultYear(), 2002);
                expectEquals (m->getDefaultHead(), 1);

                const auto years = m->getYears();
                expectEquals ((int) years.size(), 2);
                expectEquals (years[0], 2001);
                expectEquals (years[1], 2002);

                const auto heads = m->getHeadsForYear (2002);
                expectEquals ((int) heads.size(), 2);
                expectEquals (heads[0]->headId, 0);
                expectEquals (heads[1]->headId, 1);

                const auto* custom = m->find (2001, 0);
                expect (custom != nullptr);

                if (custom != nullptr)
                {
                    expectEquals (custom->displayName, juce::String ("Custom"));
                    expectEquals ((int) custom->sizeBytes, 10);
                    expectEquals (custom->io.frameSize, 64);
                    expect (custom->io.hasAudioInput);
                    expectEquals ((int) custom->io.states.size(), 1);
                    expectEquals ((int) custom->io.controlInputs.size(), 1);
                }

                expect (m->find (1999, 0) == nullptr);
            }
        }

        beginTest ("the sample manifest in models/ is valid");
        {
            const juce::String sourceDir = juce::SystemStats::getEnvironmentVariable ("PSSM_SOURCE_DIR", {});

            if (sourceDir.isEmpty())
            {
                logMessage ("PSSM_SOURCE_DIR is not set, skipping");
            }
            else
            {
                juce::String error;
                const auto m = pssm::ModelManifest::loadFromFile (
                    juce::File (sourceDir).getChildFile ("models").getChildFile ("models_manifest.json"), error);
                expect (m.has_value(), "sample manifest should parse: " + error);

                if (m.has_value())
                {
                    expectEquals (m->getSampleRate(), 44100);
                    expect (m->getHeads().size() >= 2);
                    expect (m->find (m->getDefaultYear(), m->getDefaultHead()) != nullptr);
                }
            }
        }

        beginTest ("rejects invalid manifests");
        {
            expect (parseFails ("{ not json", "json"));
            expect (parseFails (replaced ("\"schema_version\": 1", "\"schema_version\": 2"), "schema_version"));
            expect (parseFails (replaced ("\"frame_size\": 64,", ""), "frame_size"));
            expect (parseFails (replaced ("\"audio_output\": { \"name\": \"audio_out\", \"shape\": [1, 1, 64] }",
                                          "\"audio_output\": { \"name\": \"audio_out\", \"shape\": [1, 1, 32] }"),
                                "audio_output"));
            expect (parseFails (replaced ("\"shape\": [1, 1, 64] },\n            \"audio_output\"",
                                          "\"shape\": [1, -1, 64] },\n            \"audio_output\""),
                                "positive"));
            expect (parseFails (replaced ("\"file\": \"2002/b.onnx\"", "\"file\": \"../evil.onnx\""), "relative path"));
            expect (parseFails (replaced ("\"file\": \"2002/b.onnx\"", "\"file\": \"C:/evil.onnx\""), "relative path"));
            expect (parseFails (replaced ("1111111111111111111111111111111111111111111111111111111111111111", "abc"), "sha256"));
            expect (parseFails (replaced ("\"id\": 1, \"file\": \"2002/b.onnx\"", "\"id\": 0, \"file\": \"2002/b.onnx\""), "duplicate head"));
            expect (parseFails (replaced ("\"default\": { \"year\": 2002, \"head\": 1 }", "\"default\": { \"year\": 1900, \"head\": 0 }"), "default"));
            expect (parseFails (replaced ("\"name\": \"ctrl\"", "\"name\": \"audio_in\""), "duplicate input"));
        }

        beginTest ("per-head io overrides are merged and checked");
        {
            const juce::String overridden = replaced ("\"file\": \"2002/a.onnx\"",
                                                      "\"file\": \"2002/a.onnx\", \"io\": { \"states\": [] }");
            juce::String error;
            const auto m = pssm::ModelManifest::parse (overridden, error);
            expect (m.has_value(), error);

            if (m.has_value())
            {
                expectEquals ((int) m->find (2002, 0)->io.states.size(), 0);
                expectEquals ((int) m->find (2002, 1)->io.states.size(), 1);
            }

            const juce::String badOverride = replaced ("\"file\": \"2002/a.onnx\"",
                                                       "\"file\": \"2002/a.onnx\", \"io\": { \"frame_size\": 128 }");
            expect (parseFails (badOverride, "frame_size"));
        }
    }
};

static ManifestTests manifestTests;
