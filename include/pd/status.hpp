#pragma once

#include <string>
#include <utility>

namespace pd {

// Every public entry point returns a Status.  Failures are never signalled by
// NaN/Inf or by "a very large cost": the acceptance criteria require an
// explicit status code for every error path.
enum class ErrorCode {
    kOk = 0,
    kInvalidArgument,
    kInvalidDimension,
    kNonFiniteInput,
    kNegativeExposure,
    kInvalidMask,
    kMissingFrame,
    kNumericalFailure,
    kInsufficientMemory,
    kDeviceUnavailable,
    kPlanFailure,
    kNotConverged,
    kIoError,
    kBackendUnavailable,
    kInternal,
};

const char* to_string(ErrorCode code);

class Status {
public:
    Status() = default;
    Status(ErrorCode code, std::string message) : code_(code), message_(std::move(message)) {}

    static Status Ok() { return Status(); }

    bool ok() const { return code_ == ErrorCode::kOk; }
    ErrorCode code() const { return code_; }
    const std::string& message() const { return message_; }

    // "kInvalidMask: mask has 3 invalid entries" style rendering for logs/JSON.
    std::string to_string() const;

private:
    ErrorCode code_ = ErrorCode::kOk;
    std::string message_;
};

}  // namespace pd

#define PD_RETURN_IF_ERROR(expr)                                    \
    do {                                                            \
        ::pd::Status pd_status_##__LINE__ = (expr);                 \
        if (!pd_status_##__LINE__.ok()) return pd_status_##__LINE__; \
    } while (0)
