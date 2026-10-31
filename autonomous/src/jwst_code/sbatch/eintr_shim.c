/* eintr_shim.so: restart epoll_wait/epoll_pwait after EINTR on every thread except the main thread.
 *
 * Why (2026-10-29): the workstation's power governor applies a GPU share to every job on the shared card by freezing
 * and thawing the job's step cgroups once a second, and every thaw wakes every blocked syscall of every thread with a
 * kernel "fake signal": epoll_wait returns -1/EINTR although no signal was delivered. NVIDIA's stream server
 * (libNvStreamServer, Poco::Net::PollSet::poll in omni.kit.livestream.webrtc 10.3.2) compares that return value
 * unsigned with its event-vector size, takes it for "more events than slots", doubles the vector and retries, so each
 * interruption doubles the vector until the worker is killed at its memory limit (1.5 -> 3 -> 6 -> 12 -> 24 GiB in
 * about ten seconds). The capture smoke is the only streamed flight in a qualification, so it was the only flight dying.
 *
 * The shim resumes an interrupted wait with the remaining timeout, which is what a signal-free wake-up should have done
 * anyway. The main thread keeps EINTR so Python's signal handlers (the SIGUSR1 stop request, SIGINT, SIGTERM) still run
 * promptly; Python's own epoll users retry EINTR themselves (PEP 475), so they behave the same either way.
 *
 * Built by sbatch/run_webrtc.sh at launch (gcc -O2 -shared -fPIC -o eintr_shim.so eintr_shim.c -ldl) and preloaded into
 * the Isaac worker; JWST_EINTR_SHIM=0 runs without it. EINTR_SHIM_VERBOSE=1 reports the first restarts on stderr. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int verbose = -1;
static int reported;

static long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000L + ts.tv_nsec / 1000000L;
}

static int should_restart(void) {
    return (pid_t)syscall(SYS_gettid) != getpid();   /* never on the main thread */
}

static void note(const char *call, int epfd, int maxevents, int restarts) {
    char line[160];
    int length;
    if (verbose < 0) verbose = getenv("EINTR_SHIM_VERBOSE") != NULL;
    if (!verbose || reported >= 20) return;
    reported++;
    length = snprintf(line, sizeof line, "[eintr_shim] %s epfd=%d maxevents=%d restarted after EINTR (%d) tid=%ld\n",
                      call, epfd, maxevents, restarts, (long)syscall(SYS_gettid));
    if (length > 0 && write(2, line, (size_t)length) < 0) { /* diagnostics only */ }
}

int epoll_wait(int epfd, struct epoll_event *events, int maxevents, int timeout) {
    static int (*real)(int, struct epoll_event *, int, int);
    long deadline = timeout > 0 ? now_ms() + timeout : 0;
    int rc, restarts = 0;
    if (!real) real = dlsym(RTLD_NEXT, "epoll_wait");
    for (;;) {
        rc = real(epfd, events, maxevents, timeout);
        if (rc >= 0 || errno != EINTR || !should_restart()) return rc;
        restarts++;
        if (timeout > 0) {
            long left = deadline - now_ms();
            if (left <= 0) { note("epoll_wait", epfd, maxevents, restarts); return 0; }   /* the timeout has passed: no events */
            timeout = (int)left;
        }
        note("epoll_wait", epfd, maxevents, restarts);
    }
}

int epoll_pwait(int epfd, struct epoll_event *events, int maxevents, int timeout, const sigset_t *sigmask) {
    static int (*real)(int, struct epoll_event *, int, int, const sigset_t *);
    long deadline = timeout > 0 ? now_ms() + timeout : 0;
    int rc, restarts = 0;
    if (!real) real = dlsym(RTLD_NEXT, "epoll_pwait");
    for (;;) {
        rc = real(epfd, events, maxevents, timeout, sigmask);
        if (rc >= 0 || errno != EINTR || !should_restart()) return rc;
        restarts++;
        if (timeout > 0) {
            long left = deadline - now_ms();
            if (left <= 0) { note("epoll_pwait", epfd, maxevents, restarts); return 0; }
            timeout = (int)left;
        }
        note("epoll_pwait", epfd, maxevents, restarts);
    }
}
