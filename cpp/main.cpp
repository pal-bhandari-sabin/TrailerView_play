#include "bev.hpp"
#include "pair_buffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace {
constexpr auto windowName = "TrailerView C++ Ground BEV";

struct Options {
    std::optional<double> fps;
    std::optional<int> threads;
    std::string snapshot;
    bool preview = false;
};

Options parseOptions(int argc, char* argv[]) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cout << "Run from the TrailerView_play directory.\n"
                      << "Usage: trailerview_bev [--fps RATE] [--threads COUNT] [--preview] [--snapshot FILE.png]\n"
                      << "Default: benchmark without a window at the source rate.\n"
                      << "Preview shows Camera 1 on the left and Camera 2 on the right.\n"
                      << "Press Q or Esc to quit the preview.\n";
            std::exit(EXIT_SUCCESS);
        } else if (arg == "--fps" && i + 1 < argc) {
            std::size_t consumed = 0;
            const std::string value = argv[++i];
            const double fps = std::stod(value, &consumed);
            if (consumed != value.size() || !std::isfinite(fps) || fps < 0.1 || fps > 240.0) {
                throw std::runtime_error("--fps must be between 0.1 and 240");
            }
            options.fps = fps;
        } else if (arg == "--threads" && i + 1 < argc) {
            std::size_t consumed = 0;
            const std::string value = argv[++i];
            const int threads = std::stoi(value, &consumed);
            if (consumed != value.size() || threads <= 0) {
                throw std::runtime_error("--threads must be a positive OpenCV worker count");
            }
            options.threads = threads;
        } else if (arg == "--snapshot" && i + 1 < argc) {
            options.snapshot = argv[++i];
        } else if (arg == "--preview") {
            options.preview = true;
        } else {
            throw std::runtime_error("Unknown option or missing value: " + arg);
        }
    }
    return options;
}

double milliseconds(Clock::duration elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

struct ReplayClock {
    Clock::time_point start;
    double fps;

    Clock::time_point due(std::size_t index) const {
        // An absolute schedule avoids accumulating a frame's decode time
        // into the deadline of every subsequent frame.
        const auto offset = std::chrono::duration<double>(static_cast<double>(index) / fps);
        return start + std::chrono::duration_cast<Clock::duration>(offset);
    }
};

class CaptureWorkers {
public:
    explicit CaptureWorkers(PairBuffer& buffer) : buffer_(buffer) {}

    ~CaptureWorkers() {
        buffer_.stop();
        for (auto& thread : threads_) {
            thread.join();
        }
    }

    void start(std::size_t camera, cv::VideoCapture& video, cv::Mat firstFrame,
               double firstDecodeMs, std::size_t count, ReplayClock clock) {
        threads_.emplace_back([this, camera, &video, first = std::move(firstFrame),
                               firstDecodeMs, count, clock]() mutable {
            try {
                // The main thread warms up the decoder and transfers its
                // first frame to this worker. From here on, only this worker
                // accesses its VideoCapture.
                buffer_.submit(camera, {0, std::move(first), Clock::now(), firstDecodeMs});
                for (std::size_t index = 1; index < count; ++index) {
                    if (!buffer_.waitUntil(clock.due(index))) {
                        break;
                    }
                    // Decode into a fresh Mat. A shallow copy of a Mat only
                    // shares its reference-counted storage. Reusing the same
                    // destination here could overwrite a published frame
                    // while the render thread was still reading it.
                    cv::Mat pixels;
                    const auto decodeStart = Clock::now();
                    if (!video.read(pixels)) {
                        throw std::runtime_error("Could not decode frame " + std::to_string(index));
                    }
                    const auto ready = Clock::now();
                    buffer_.submit(camera, {index, std::move(pixels), ready, milliseconds(ready - decodeStart)});
                }
                buffer_.finish();
            } catch (const std::exception& error) {
                buffer_.finish("Camera " + std::to_string(camera + 1) + ": " + error.what());
            }
        });
    }

private:
    PairBuffer& buffer_;
    std::vector<std::thread> threads_;
};

bool previewClosed(int delay) {
    const int key = cv::waitKey(delay);
    return key == 'q' || key == 'Q' || key == 27 ||
           cv::getWindowProperty(windowName, cv::WND_PROP_VISIBLE) < 1.0;
}

int run(const Options& options) {
#ifdef __linux__
    if (options.preview && !std::getenv("DISPLAY") && !std::getenv("WAYLAND_DISPLAY")) {
        throw std::runtime_error("A desktop display is required for --preview");
    }
#endif
    // Keep OpenCV's own worker pool small. The two decoders also create
    // threads, and too many workers can compete for the same CPU cores.
    const int threads = options.threads.value_or(std::min(8, cv::getNumberOfCPUs()));
    cv::setNumThreads(threads);
    const auto startup = Clock::now();
    const auto project = std::filesystem::current_path();
    const auto setup = prepareBev(project, project.parent_path() / "TrailerView_zero_to_one");
    const auto mapReady = Clock::now();
    const auto videos = project / "DATA/raw_video_test";
    std::array<cv::VideoCapture, 2> captures;
    std::array<cv::Mat, 2> firstFrames;
    std::array<double, 2> firstDecodeMs;
    double sourceFps = 0;

    for (std::size_t camera = 0; camera < captures.size(); ++camera) {
        const auto filename = "camera" + std::to_string(camera + 1) + "_fisheye_1fps.mp4";
        auto& capture = captures[camera];
        if (!capture.open((videos / filename).string())) {
            throw std::runtime_error("Cannot open " + filename);
        }
        const double fps = capture.get(cv::CAP_PROP_FPS);
        const double count = capture.get(cv::CAP_PROP_FRAME_COUNT);
        if (!std::isfinite(fps) || fps <= 0 || (camera > 0 && std::abs(sourceFps - fps) > 1e-6) ||
            count != static_cast<double>(setup.pairCount)) {
            throw std::runtime_error("Camera videos must match each other and the exported pair count");
        }
        sourceFps = fps;
        const auto decodeStart = Clock::now();
        if (!capture.read(firstFrames[camera])) {
            throw std::runtime_error("Cannot decode first frame of " + filename);
        }
        firstDecodeMs[camera] = milliseconds(Clock::now() - decodeStart);
    }

    if (options.preview) {
        try {
            cv::namedWindow(windowName, cv::WINDOW_NORMAL);
            cv::resizeWindow(windowName, 1200, 600);
        } catch (const cv::Exception&) {
            throw std::runtime_error(
                "Cannot open the OpenCV preview window. Check your desktop display "
                "or omit --preview and use --snapshot to save the last pair.");
        }
    }

    const double fps = options.fps.value_or(sourceFps);
    const double budget = 1000.0 / fps;
    std::cout << std::fixed << std::setprecision(2)
              << "Ground BEV " << setup.runId << ", " << setup.pairCount << " pairs at "
              << fps << " simulated pairs/s (budget " << budget << " ms), OpenCV " << CV_VERSION
              << ", " << threads << " OpenCV workers\n"
              << "Projection maps " << milliseconds(mapReady - startup)
              << " ms, startup before replay " << milliseconds(Clock::now() - startup) << " ms\n";

    std::size_t rendered = 0;
    std::size_t late = 0;
    std::vector<double> renderSamples;
    double totalRender = 0;
    double maxRender = 0;
    double maxAge = 0;
    double maxReadyGap = 0;
    bool quit = false;
    const auto outputSize = setup.cameras[0].coordinates.size();
    cv::Mat joined(outputSize.height, outputSize.width * 2, CV_8UC3);
    std::array<cv::Mat, 2> views{
        joined.colRange(0, outputSize.width), joined.colRange(outputSize.width, joined.cols)};
    PairBuffer buffer;
    {
        CaptureWorkers workers(buffer);
        const ReplayClock clock{Clock::now(), fps};
        for (std::size_t camera = 0; camera < captures.size(); ++camera) {
            workers.start(camera, captures[camera], std::move(firstFrames[camera]),
                          firstDecodeMs[camera], setup.pairCount, clock);
        }

        // Render directly into the two halves of the reusable display buffer.
        while (!buffer.done() && !quit) {
            const auto pair = buffer.take();
            if (!pair) {
                quit = options.preview && previewClosed(1);
                continue;
            }
            const auto& [first, second] = *pair;
            const auto begin = Clock::now();
            // Remapping both cameras. BevMap::render writes into each half
            // of the same output buffer used throughout replay.
            setup.cameras[0].render(first.pixels, views[0]);
            setup.cameras[1].render(second.pixels, views[1]);
            const auto renderReady = Clock::now();
            if (options.preview) {
                cv::imshow(windowName, joined);
                quit = previewClosed(1);
            }

            // Replay age measures from when this pair was scheduled to
            // arrive. Headless age ends when pixels are ready. Preview
            // age includes submitting the image and pumping window events.
            // Neither measures real sensor exposure or monitor scanout.
            const auto presented = options.preview ? Clock::now() : renderReady;
            const double render = milliseconds(renderReady - begin);
            const double age = milliseconds(presented - clock.due(first.index));
            const double queue = milliseconds(begin - std::max(first.readyAt, second.readyAt));
            const double readyGap = first.index == 0 ? 0 : std::abs(milliseconds(first.readyAt - second.readyAt));
            ++rendered;
            late += age > budget;
            renderSamples.push_back(render);
            totalRender += render;
            maxRender = std::max(maxRender, render);
            maxAge = std::max(maxAge, age);
            maxReadyGap = std::max(maxReadyGap, readyGap);
            std::cout << "Pair " << first.index << "  render " << render << " ms"
                      << "  replay age " << age << " ms";
            if (first.index == 0) {
                std::cout << "  queue n/a  decoder ready gap n/a";
            } else {
                std::cout << "  queue " << queue << " ms  decoder ready gap " << readyGap << " ms";
            }
            std::cout << "  decode camera 1/2 " << first.decodeMs << " / " << second.decodeMs
                      << " ms" << std::endl;
        }
    } // Stop and join the capture workers even if processing or the user quits early.

    const auto error = buffer.error();
    if (!error.empty()) {
        throw std::runtime_error(error);
    }
    const auto stats = buffer.stats();
    std::cout << "Rendered " << rendered << '/' << setup.pairCount
              << " pairs, matched " << stats.paired
              << ", replaced pending pairs " << stats.replacedPairs
              << ", unpaired camera frames " << stats.unpairedFrames << '\n';
    if (rendered == 0) {
        if (quit) {
            return EXIT_SUCCESS;
        }
        throw std::runtime_error("No synchronized pairs reached the renderer");
    }
    std::sort(renderSamples.begin(), renderSamples.end());
    const auto p95 = static_cast<std::size_t>(std::ceil(0.95 * renderSamples.size())) - 1;
    std::cout << "Average / max render " << totalRender / rendered << " / " << maxRender
              << " ms, p95 render " << renderSamples[p95] << " ms, max replay age " << maxAge
              << " ms, max decoder ready gap " << maxReadyGap
              << " ms, " << late << '/' << rendered << " displayed pairs over budget\n";
    // Snapshot I/O is outside the timed path. Normal playback sends Mat
    // pixels straight to the consumer, with no PNG or Base64 round trips.
    if (!options.snapshot.empty() && !cv::imwrite(options.snapshot, joined)) {
        throw std::runtime_error("Cannot write snapshot: " + options.snapshot);
    }
    while (options.preview && !quit) {
        // Keep the last rendered pair available for inspection.
        quit = previewClosed(25);
    }
    return EXIT_SUCCESS;
}
} // namespace

int main(int argc, char* argv[]) {
    try {
        return run(parseOptions(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "TrailerView BEV: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
