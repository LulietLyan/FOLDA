// Linux diagnostics. Measure only the caller, independent of timed rounds.
#include <cstdint>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

extern "C" int begin_event(int type, int code) {
    perf_event_attr attr{};
    attr.size = sizeof(attr);
    attr.type = type;
    attr.config = code;
    attr.disabled = attr.exclude_kernel = attr.exclude_hv = 1;
    attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    int fd = syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
    if (fd < 0) return -1;
    if (ioctl(fd, PERF_EVENT_IOC_ENABLE, 0) == 0) return fd;
    close(fd);
    return -2;
}

extern "C" int finish_event(int fd, uint64_t *out) {
    bool ok = ioctl(fd, PERF_EVENT_IOC_DISABLE, 0) == 0 && read(fd, out, 24) == 24;
    close(fd);
    return ok ? 0 : -1;
}
