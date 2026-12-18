#include "host_free_run.h"

#include <string>

bool is_unsupported_autostart_error_message(const std::string& message)
{
    return message.find("No auto-restart counters found") != std::string::npos &&
           message.find("Function not implemented") != std::string::npos;
}
