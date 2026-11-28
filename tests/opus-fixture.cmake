# Call only for a test target built with Ogg Opus support enabled.
function(clap_add_opus_fixture target)
    find_program(CLAP_FFMPEG_EXECUTABLE NAMES ffmpeg REQUIRED)
    set(fixture "${CMAKE_CURRENT_BINARY_DIR}/opus-stereo.bin")
    add_custom_command(OUTPUT "${fixture}"
        COMMAND "${CLAP_FFMPEG_EXECUTABLE}" -hide_banner -loglevel error -y
            -f lavfi -i "aevalsrc=0.4*sin(2*PI*440*t)|0.2*sin(2*PI*880*t):s=24000:d=0.125"
            -c:a libopus -b:a 128k -f opus "${fixture}"
        DEPENDS "${CMAKE_CURRENT_FUNCTION_LIST_FILE}"
        VERBATIM)
    add_custom_target(opus-test-fixture DEPENDS "${fixture}")
    add_dependencies(${target} opus-test-fixture)
    target_compile_definitions(${target} PRIVATE CLAP_TEST_OPUS="${fixture}")
endfunction()
