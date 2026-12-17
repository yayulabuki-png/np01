#include <juce_core/juce_core.h>

#include <iostream>

namespace
{
    // JUCE's default logger writes to the debugger output only; send test output to stdout so CI logs show it.
    struct ConsoleLogger : public juce::Logger
    {
        void logMessage (const juce::String& message) override
        {
            std::cout << message << std::endl;
        }
    };
}

int main()
{
    ConsoleLogger logger;
    juce::Logger::setCurrentLogger (&logger);

    juce::UnitTestRunner runner;
    runner.setAssertOnFailure (false);
    runner.runAllTests();

    int failures = 0;

    for (int i = 0; i < runner.getNumResults(); ++i)
    {
        if (auto* result = runner.getResult (i))
        {
            failures += result->failures;
            std::cout << "[" << result->unitTestName << "] " << result->subcategoryName
                      << ": " << result->passes << " passed, " << result->failures << " failed" << std::endl;

            for (const auto& message : result->messages)
                std::cout << "    " << message << std::endl;
        }
    }

    std::cout << (failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED") << std::endl;
    juce::Logger::setCurrentLogger (nullptr);
    return failures == 0 ? 0 : 1;
}
