#pragma once

#include <chrono>
#include <iostream>

class Timer
{
public:
    enum class TimeUnit
    {
        SECONDS,
        MILLISECONDS,
        MICROSECONDS,
        NANOSECONDS
    };

    Timer(TimeUnit unit = TimeUnit::MILLISECONDS)
        : unit_(unit), running_(false) {}

    void reset()
    {
        start_time_ = std::chrono::high_resolution_clock::now();
        running_ = true;
    }

    void stop()
    {
        if (running_)
        {
            end_time_ = std::chrono::high_resolution_clock::now();
            running_ = false;
        }
    }

    void showInfo() const
    {
        if (running_)
        {
            std::cerr << "[Warning] Timer is still running, please stop() first\n";
            return;
        }

        auto duration = end_time_ - start_time_;

        switch (unit_)
        {
        case TimeUnit::SECONDS:
            std::cout << "Spend time: "
                      << std::chrono::duration_cast<std::chrono::seconds>(duration).count()
                      << " s\n";
            break;
        case TimeUnit::MILLISECONDS:
            // std::cout << "Spend time: "
            //           << std::chrono::duration_cast<std::chrono::milliseconds>(duration).count()
            //           << " ms\n";
            std::cout
                << std::chrono::duration_cast<std::chrono::milliseconds>(duration).count()
                << "\n";
            break;
        case TimeUnit::MICROSECONDS:
            std::cout << "Spend time: "
                      << std::chrono::duration_cast<std::chrono::microseconds>(duration).count()
                      << " us\n";
            break;
        case TimeUnit::NANOSECONDS:
            std::cout << "��ʱ: "
                      << std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count()
                      << " ns\n";
            break;
        }
    }

    long long getTime()
    {
        auto duration = end_time_ - start_time_;

        switch (unit_)
        {
        case TimeUnit::SECONDS:
            return std::chrono::duration_cast<std::chrono::seconds>(duration).count();
            break;
        case TimeUnit::MILLISECONDS:
            return std::chrono::duration_cast<std::chrono::milliseconds>(duration).count();
            break;
        case TimeUnit::MICROSECONDS:
            return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
            break;
        case TimeUnit::NANOSECONDS:
            return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
            break;
        default:
            return 0L;
            break;
        }
    }

private:
    TimeUnit unit_;
    bool running_;
    std::chrono::high_resolution_clock::time_point start_time_;
    std::chrono::high_resolution_clock::time_point end_time_;
};
