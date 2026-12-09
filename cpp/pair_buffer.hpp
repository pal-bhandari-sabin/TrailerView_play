#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include <opencv2/core.hpp>

using Clock = std::chrono::steady_clock;

struct Frame {
    std::size_t index;
    cv::Mat pixels;
    Clock::time_point readyAt;
    double decodeMs;
};

using FramePair = std::array<Frame, 2>;

struct PairStats {
    std::size_t paired = 0;
    std::size_t replacedPairs = 0;
    std::size_t unpairedFrames = 0;
};

// Two producers and one consumer share only this state. The mutex protects
// the slots and counters, never video decoding, remapping, or GUI calls.
class PairBuffer {
public:
    void submit(std::size_t camera, Frame frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopped_) {
            return;
        }

        auto& slot = frames_[camera];
        if (slot) {
            ++stats_.unpairedFrames;
        }
        slot = std::move(frame);
        if (!frames_[0] || !frames_[1]) {
            return;
        }

        // The bundled clips were exported with aligned indices and equal
        // frame rates. Index equality is exact media timestamp equality here.
        // With live devices, use capture timestamps and a skew tolerance.
        if (frames_[0]->index != frames_[1]->index) {
            const auto older = frames_[0]->index < frames_[1]->index ? 0 : 1;
            frames_[older].reset();
            ++stats_.unpairedFrames;
            return;
        }

        // One pair may be rendering outside this lock. Only the newest
        // complete pair is allowed to wait behind it.
        if (pending_) {
            ++stats_.replacedPairs;
        }
        pending_ = FramePair{std::move(*frames_[0]), std::move(*frames_[1])};
        frames_[0].reset();
        frames_[1].reset();
        ++stats_.paired;
        changed_.notify_all();
    }

    std::optional<FramePair> take() {
        std::unique_lock<std::mutex> lock(mutex_);
        // Time out so the main thread can service window events when idle.
        changed_.wait_for(lock, std::chrono::milliseconds(10), [this] {
            return pending_ || stopped_ || finished_ == 2;
        });
        if (stopped_) {
            return std::nullopt;
        }
        return std::exchange(pending_, std::nullopt);
    }

    bool waitUntil(Clock::time_point deadline) {
        std::unique_lock<std::mutex> lock(mutex_);
        // Unlike sleep_until, this wait wakes immediately when the user quits.
        return !changed_.wait_until(lock, deadline, [this] { return stopped_; });
    }

    void finish(std::string error = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!error.empty() && error_.empty()) {
            error_ = std::move(error);
            stopped_ = true;
        }
        ++finished_;
        if (finished_ == 2) {
            for (auto& frame : frames_) {
                stats_.unpairedFrames += frame.has_value();
                frame.reset();
            }
        }
        changed_.notify_all();
    }

    bool done() {
        std::lock_guard<std::mutex> lock(mutex_);
        return stopped_ || (finished_ == 2 && !pending_);
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
        changed_.notify_all();
    }

    PairStats stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        return stats_;
    }

    std::string error() {
        std::lock_guard<std::mutex> lock(mutex_);
        return error_;
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::array<std::optional<Frame>, 2> frames_;
    std::optional<FramePair> pending_;
    PairStats stats_;
    std::string error_;
    int finished_ = 0;
    bool stopped_ = false;
};
