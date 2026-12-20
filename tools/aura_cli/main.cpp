#include "options.hpp"
#include "render.hpp"
#include "wav_file.hpp"

#include <cstdio>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    const std::vector<std::string_view> arguments(argv + (argc > 0 ? 1 : 0), argv + argc);
    aura::cli::Options options;
    if (const std::string problem = aura::cli::parse_options(arguments, options);
        !problem.empty()) {
        std::fprintf(stderr, "%s\n\n%s", problem.c_str(), aura::cli::usage().c_str());
        return 2;
    }
    if (options.wants_help) {
        std::fputs(aura::cli::usage().c_str(), stdout);
        return 0;
    }
    aura::cli::WavAudio audio;
    if (const std::string problem = aura::cli::read_wav(options.input, audio); !problem.empty()) {
        std::fprintf(stderr, "%s: %s\n", options.input.c_str(), problem.c_str());
        return 1;
    }
    if (const std::string problem = aura::cli::render(options, audio); !problem.empty()) {
        std::fprintf(stderr, "%s: %s\n", options.input.c_str(), problem.c_str());
        return 1;
    }
    if (const std::string problem = aura::cli::write_wav(options.output, audio); !problem.empty()) {
        std::fprintf(stderr, "%s: %s\n", options.output.c_str(), problem.c_str());
        return 1;
    }
    return 0;
}
