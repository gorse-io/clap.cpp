# Keep the Ogg Opus decoder in the shipped core, including shared-library builds.
function(clap_add_opus)
    set(BUILD_SHARED_LIBS OFF)
    set(BUILD_TESTING OFF)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    set(OPUS_BUILD_SHARED_LIBRARY OFF)
    set(OPUS_BUILD_TESTING OFF)
    if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
        # The bundled Opus NEON dispatch uses 32-bit __emit probes that do not
        # compile with ClangCL on Windows ARM64. Build its portable C path.
        set(OPUS_DISABLE_INTRINSICS ON)
    endif()
    set(INSTALL_DOCS OFF)
    add_subdirectory(thirdparty/ogg EXCLUDE_FROM_ALL)
    add_subdirectory(thirdparty/opus EXCLUDE_FROM_ALL)

    # opusfile 0.12 has no CMake target. Build its local file/memory library,
    # not the separate opusurl HTTP/TLS library or the example programs.
    add_library(opusfile STATIC
        thirdparty/opusfile/src/info.c thirdparty/opusfile/src/internal.c
        thirdparty/opusfile/src/opusfile.c thirdparty/opusfile/src/stream.c)
    target_include_directories(opusfile SYSTEM PUBLIC thirdparty/opusfile/include)
    target_link_libraries(opusfile PUBLIC Ogg::ogg Opus::opus)

    add_library(clap-audio-deps INTERFACE)
    target_sources(clap-audio-deps INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/miniaudio/extras/decoders/libopus/miniaudio_libopus.c")
    target_include_directories(clap-audio-deps SYSTEM INTERFACE thirdparty/miniaudio)
    target_link_libraries(clap-audio-deps INTERFACE opusfile)
endfunction()
clap_add_opus()
