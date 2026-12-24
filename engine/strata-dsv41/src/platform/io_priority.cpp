// #4733: see include/strata/platform/io_priority.hpp
#include "strata/platform/io_priority.hpp"

#include <cstdlib>


namespace strata::platform {

int restore_normal_io_priority(std::FILE* log) {
    (void) log;
    return -1;
}

}  // namespace strata::platform
