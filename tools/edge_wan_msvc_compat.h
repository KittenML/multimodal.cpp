#pragma once

#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif

#ifdef __cplusplus
#include <cmath>
#include <cstdlib>
#include <new>

inline int setenv(const char* name, const char* value, int overwrite) {
    if (!overwrite) {
        size_t needed = 0;
        if (const auto status = getenv_s(&needed, nullptr, 0, name)) return status;
        if (needed) return 0;
    }
    return _putenv_s(name, value);
}

inline int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif
