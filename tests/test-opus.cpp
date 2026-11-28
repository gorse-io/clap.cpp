/*
 * Copyright 2026 clap.cpp Authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "audio.h"

#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <iterator>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace {

// The fixture has a 440 Hz tone on the left and an 880 Hz tone on the right.
// Opus decodes at 48 kHz even though the encoder received 24 kHz PCM.
void expect_mono_tones(const clap::Audio &audio) {
    ASSERT_EQ(audio.sample_rate, 48000);
    ASSERT_EQ(audio.samples.size(), 6000u); // 125 ms after pre-skip and end trimming
    double squared_error = 0;
    for (size_t i = 0; i < audio.samples.size(); ++i) {
        const double phase = 2 * std::numbers::pi * i / audio.sample_rate;
        const double expected = 0.2 * std::sin(440 * phase) + 0.1 * std::sin(880 * phase);
        const double error = audio.samples[i] - expected;
        squared_error += error * error;
    }
    EXPECT_LT(std::sqrt(squared_error / audio.samples.size()), 0.025);
}

TEST(OpusDecode, FileRecognizedByContents) { expect_mono_tones(clap::decode_audio(CLAP_TEST_OPUS)); }

TEST(OpusDecode, EncodedMemory) {
    std::ifstream input(CLAP_TEST_OPUS, std::ios::binary);
    ASSERT_TRUE(input);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(input), {}};
    expect_mono_tones(clap::decode_audio(bytes.data(), bytes.size()));
}

TEST(OpusDecode, RejectsIncompleteIdentificationPage) {
    std::ifstream input(CLAP_TEST_OPUS, std::ios::binary);
    char prefix[32];
    ASSERT_TRUE(input.read(prefix, sizeof(prefix)));
    EXPECT_THROW(clap::decode_audio(prefix, sizeof(prefix)), std::runtime_error);
}

} // namespace
