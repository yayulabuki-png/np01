cmake_minimum_required(VERSION 3.22)

project(PianoSSM VERSION 1.0.0 LANGUAGES C CXX)

if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Piano-SSM XL supports Windows x64 only.")
endif()

option(PSSM_BUILD_TESTS "Build unit tests" ON)
set(PSSM_JUCE_TAG "8.0.6" CACHE STRING "JUCE git tag")
set(PSSM_ORT_VERSION "1.20.1" CACHE STRING "ONNX Runtime version (win-x64 prebuilt package)")
set(PSSM_ORT_ROOT "" CACHE PATH "Path to a local ONNX Runtime package (skips the download)")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
add_compile_options(/utf-8 /Zc:__cplusplus)

# ---------------------------------------------------------------------------
# Dependencies: JUCE and ONNX Runtime
# ---------------------------------------------------------------------------
include(FetchContent)

FetchContent_Declare(JUCE
  GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
  GIT_TAG        ${PSSM_JUCE_TAG}
  GIT_SHALLOW    TRUE)
FetchContent_MakeAvailable(JUCE)

if(PSSM_ORT_ROOT)
  set(PSSM_ORT_DIR "${PSSM_ORT_ROOT}")
else()
  FetchContent_Declare(onnxruntime
    URL "https://github.com/microsoft/onnxruntime/releases/download/v${PSSM_ORT_VERSION}/onnxruntime-win-x64-${PSSM_ORT_VERSION}.zip"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(onnxruntime)
  set(PSSM_ORT_DIR "${onnxruntime_SOURCE_DIR}")
endif()

foreach(required "include/onnxruntime_cxx_api.h" "lib/onnxruntime.lib" "lib/onnxruntime.dll")
  if(NOT EXISTS "${PSSM_ORT_DIR}/${required}")
    message(FATAL_ERROR "ONNX Runtime package is incomplete: ${PSSM_ORT_DIR}/${required} not found.")
  endif()
endforeach()

add_library(onnxruntime::onnxruntime SHARED IMPORTED GLOBAL)
set_target_properties(onnxruntime::onnxruntime PROPERTIES
  IMPORTED_IMPLIB                   "${PSSM_ORT_DIR}/lib/onnxruntime.lib"
  IMPORTED_LOCATION                 "${PSSM_ORT_DIR}/lib/onnxruntime.dll"
  INTERFACE_INCLUDE_DIRECTORIES     "${PSSM_ORT_DIR}/include")

file(GLOB PSSM_ORT_RUNTIME_DLLS "${PSSM_ORT_DIR}/lib/*.dll")

function(pssm_copy_ort_dlls target)
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${PSSM_ORT_RUNTIME_DLLS} "$<TARGET_FILE_DIR:${target}>"
    COMMENT "Copying ONNX Runtime DLLs next to ${target}"
    VERBATIM)
endfunction()

# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
file(GLOB_RECURSE PSSM_CORE_SOURCES   CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Source/Core/*.cpp")
file(GLOB_RECURSE PSSM_PLUGIN_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Source/Plugin/*.cpp")

if(NOT PSSM_CORE_SOURCES)
  message(FATAL_ERROR "No sources found in Source/Core (*.cpp).")
endif()

# ---------------------------------------------------------------------------
# Core (engine + manifest, no GUI). An INTERFACE library: its sources are compiled into every target that
# links it (plugin, tests), together with the JUCE modules, so the JUCE module code exists exactly once per
# binary. This is the "shared code" pattern of the JUCE CMake examples.
# ---------------------------------------------------------------------------
add_library(PianoSSMCore INTERFACE)
target_sources(PianoSSMCore INTERFACE ${PSSM_CORE_SOURCES})
target_include_directories(PianoSSMCore INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/Source")
target_compile_features(PianoSSMCore INTERFACE cxx_std_20)
target_compile_definitions(PianoSSMCore INTERFACE
  JUCE_WEB_BROWSER=0
  JUCE_USE_CURL=0
  JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(PianoSSMCore INTERFACE
  juce::juce_core
  juce::juce_cryptography
  juce::juce_audio_basics
  onnxruntime::onnxruntime
  juce::juce_recommended_config_flags
  juce::juce_recommended_warning_flags)

# ---------------------------------------------------------------------------
# Plugin: Standalone (.exe) + VST3 (.vst3). Skipped until Source/Plugin contains sources.
# ---------------------------------------------------------------------------
if(PSSM_PLUGIN_SOURCES)
  juce_add_plugin(PianoSSM
    COMPANY_NAME                NP01
    BUNDLE_ID                   com.np01.pianossm
    PRODUCT_NAME                "Piano-SSM XL"
    PLUGIN_MANUFACTURER_CODE    Np01
    PLUGIN_CODE                 Pssm
    FORMATS                     Standalone VST3
    VST3_CATEGORIES             Instrument Synth
    IS_SYNTH                    TRUE
    NEEDS_MIDI_INPUT            TRUE
    NEEDS_MIDI_OUTPUT           FALSE
    IS_MIDI_EFFECT              FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD     FALSE)

  target_sources(PianoSSM PRIVATE ${PSSM_PLUGIN_SOURCES})

  target_compile_definitions(PianoSSM PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0)

  target_link_libraries(PianoSSM
    PRIVATE
      PianoSSMCore
      juce::juce_audio_utils
      juce::juce_gui_extra
    PUBLIC
      juce::juce_recommended_config_flags
      juce::juce_recommended_warning_flags)

  # onnxruntime.dll is delay-loaded; InferenceEngine::prepare() loads it by full path from the plugin's own
  # folder first (the host exe folder is searched by default, and System32 may contain an older
  # Windows-bundled onnxruntime.dll that would otherwise be picked up).
  target_link_libraries(PianoSSM PUBLIC delayimp)
  target_link_options(PianoSSM PUBLIC "/DELAYLOAD:onnxruntime.dll")

  pssm_copy_ort_dlls(PianoSSM_Standalone)
  pssm_copy_ort_dlls(PianoSSM_VST3)
else()
  message(WARNING "Source/Plugin has no .cpp files yet: the Standalone and VST3 targets are skipped.")
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(PSSM_BUILD_TESTS)
  enable_testing()

  file(GLOB_RECURSE PSSM_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Tests/*.cpp")
  if(NOT PSSM_TEST_SOURCES)
    message(FATAL_ERROR "No sources found in Tests (*.cpp).")
  endif()

  add_executable(PianoSSMTests ${PSSM_TEST_SOURCES})
  target_link_libraries(PianoSSMTests PRIVATE PianoSSMCore)
  pssm_copy_ort_dlls(PianoSSMTests)

  add_test(NAME PianoSSMTests COMMAND PianoSSMTests)
  set_tests_properties(PianoSSMTests PROPERTIES
    TIMEOUT 300
    ENVIRONMENT "PSSM_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}")
endif()
