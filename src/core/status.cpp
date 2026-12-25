#include "pd/status.hpp"

namespace pd {

const char* to_string(ErrorCode code) {
    switch (code) {
        case ErrorCode::kOk: return "kOk";
        case ErrorCode::kInvalidArgument: return "kInvalidArgument";
        case ErrorCode::kInvalidDimension: return "kInvalidDimension";
        case ErrorCode::kNonFiniteInput: return "kNonFiniteInput";
        case ErrorCode::kNegativeExposure: return "kNegativeExposure";
        case ErrorCode::kInvalidMask: return "kInvalidMask";
        case ErrorCode::kMissingFrame: return "kMissingFrame";
        case ErrorCode::kNumericalFailure: return "kNumericalFailure";
        case ErrorCode::kInsufficientMemory: return "kInsufficientMemory";
        case ErrorCode::kDeviceUnavailable: return "kDeviceUnavailable";
        case ErrorCode::kPlanFailure: return "kPlanFailure";
        case ErrorCode::kNotConverged: return "kNotConverged";
        case ErrorCode::kIoError: return "kIoError";
        case ErrorCode::kBackendUnavailable: return "kBackendUnavailable";
        case ErrorCode::kInternal: return "kInternal";
    }
    return "kUnknown";
}

std::string Status::to_string() const {
    if (ok()) return "kOk";
    std::string out = ::pd::to_string(code_);
    if (!message_.empty()) {
        out += ": ";
        out += message_;
    }
    return out;
}

}  // namespace pd
