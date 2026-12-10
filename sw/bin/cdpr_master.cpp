#include <cstdio>
#include <cstdarg>
#include <cstdlib>
#include <csignal>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <ctime>
#include <string>
#include <mutex>
#include <atomic>
#include <thread>
#include <chrono>
#include <memory>
#include <functional>
#include <vector>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <fcntl.h>
#include <errno.h>
#include <termios.h>
#include <sys/stat.h>
#include <dirent.h>
#include "cdpr_geometry.h"
#include "clearpath.h"
#include "motor_hardware.h"
#include "serial_lines.h"
#include "standard_gains.h"

static volatile sig_atomic_t g_stop = 0;

// First Ctrl-C asks for the clean exit: release tension, de-energize, close.
// A SECOND one gives up and dies on the spot.
//
// Without the escape hatch a repeat Ctrl-C only re-sets a flag that is
// already set, so if the clean path ever stalls the process is unkillable
// from its own terminal and the only way out is another shell. An
// unkillable master leaves the drives energized just the same, so refusing
// to die buys no safety -- it only removes the operator's last option.
//
// The bail-out skips de-energizing, so it says so on the way out. Only
// write() and raise() are used here; neither printf nor logf is
// async-signal-safe.
void sigHandler(int sig) {
    if (g_stop) {
        static const char msg[] =
            "\n!! forced exit -- motors may still be energized, "
            "check before touching the rig\n";
        ssize_t ignored = write(STDERR_FILENO, msg, sizeof(msg) - 1);
        (void)ignored;
        signal(sig, SIG_DFL);
        raise(sig);
        return;
    }
    g_stop = 1;
}

static const int DEFAULT_PORT = 8421;
static const int TEENSY_BAUD = B115200;
static FILE *g_log = nullptr;

static void logf(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
    if (g_log) {
        va_start(args, fmt);
        vfprintf(g_log, fmt, args);
        va_end(args);
        fflush(g_log);
    }
}

// ── Teensy serial port ──────────────────────────────────────────────────

static int openTeensy(const char *path) {
    int fd = open(path, O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) return -1;

    struct termios tty;
    if (tcgetattr(fd, &tty) != 0) {
        close(fd);
        return -1;
    }

    cfsetispeed(&tty, TEENSY_BAUD);
    cfsetospeed(&tty, TEENSY_BAUD);

    // Raw mode
    cfmakeraw(&tty);

    // 8N1, no flow control
    tty.c_cflag &= ~(CSTOPB | CRTSCTS);
    tty.c_cflag |= CLOCAL | CREAD;

    // Non-blocking reads
    tty.c_cc[VMIN] = 0;
    tty.c_cc[VTIME] = 0;

    tcsetattr(fd, TCSANOW, &tty);
    tcflush(fd, TCIOFLUSH);

    return fd;
}

// Auto-detect Teensy: look for /dev/ttyACM* devices.
static std::string findTeensy() {
    DIR *dir = opendir("/dev");
    if (!dir) return "";
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (strncmp(ent->d_name, "ttyACM", 6) == 0) {
            std::string path = std::string("/dev/") + ent->d_name;
            closedir(dir);
            return path;
        }
    }
    closedir(dir);
    return "";
}

static bool sendTeensy(int fd, const char *cmd) {
    size_t len = strlen(cmd);
    ssize_t n = write(fd, cmd, len);
    if (n != (ssize_t)len) return false;
    // Ensure newline termination
    if (len == 0 || cmd[len - 1] != '\n') {
        write(fd, "\n", 1);
    }
    return true;
}

// ── Shared state from Teensy status lines ───────────────────────────────

struct TeensyStatus {
    double x, y;        // cart position (mm)
    double vx, vy;      // cart velocity (mm/s)
    int c0, c1, c2, c3; // motor step counts
    // Newer firmware appends these; older does not, so they are optional
    // and default to zero rather than making the whole line unparseable.
    double vlim, alim;  // active speed / accel limits
    int limit_flags;    // bit 0 = accel-limited, bit 1 = at the speed cap.
                        // Two bits, not four: the Teensy runs one profile
                        // along the direction of travel, not one per axis.
    double sfrac, afrac;        // 0..1 of each cap right now
    double speak, apeak;        // ... and the peak since the last reset
    bool valid;          // at least one status received
    double received_monotonic;
};

static std::mutex g_status_mutex;
static TeensyStatus g_status = {};

// Parse "S x y vx vy c0 c1 c2 c3"
static bool parseStatus(const char *line, TeensyStatus &st) {
    st = {};
    int n = sscanf(line,
                   "S %lf %lf %lf %lf %d %d %d %d %lf %lf %d %lf %lf %lf %lf",
                   &st.x, &st.y, &st.vx, &st.vy,
                   &st.c0, &st.c1, &st.c2, &st.c3,
                   &st.vlim, &st.alim, &st.limit_flags,
                   &st.sfrac, &st.afrac, &st.speak, &st.apeak);
    if (n < 8) return false;
    st.valid = true;
    st.received_monotonic = loadMonotonic();
    return true;
}

// ── TCP command handling ────────────────────────────────────────────────

static std::atomic<bool> g_motors_enabled{false};

// ── Drive fault watchdog ────────────────────────────────────────────────
//
// WHY: one ClearPath overloaded mid-game and shut itself down; the other
// three kept following their step pulses. On a cable robot that is the
// worst case -- three cables pulling against a slack fourth drag the paddle
// off the plane and the slack cable wraps. The Teensy cannot know: it
// drives step/dir open-loop and has no feedback wire from the drives. The
// only party that can see a drive quit is this process, over the SC-Hub.
//
// So a thread polls every drive's own enabled/alert bits at FAULT_POLL_MS.
// The moment one is not enabled, it DISABLES ALL FOUR right there (that is
// the urgent part: take the torque out of the three that are winning) and
// tells the Teensy to STOP. The main loop then reports it, refuses every
// motion command until the next ENABLE, and the client's next CMD comes
// back "ERR fault", which is how run_policy learns to exit.
//
// sFoundation is documented thread-safe; the wrapper's calls are serialised
// through g_robot_mutex anyway, so the watchdog never reads a drive in the
// middle of ENABLE's own disable/clear/enable dance and mistakes it for a
// fault (it only polls while g_motors_enabled, which ENABLE sets last).
static const int FAULT_POLL_MS = 20;
static std::mutex g_robot_mutex;
static std::atomic<bool> g_fault{false};
static std::atomic<int> g_fault_node{-1};
static char g_fault_why[512] = "";
static std::atomic<bool> g_fault_unreported{false};
static std::atomic<bool> g_watchdog_waiting{false};
static std::atomic<double> g_watchdog_checked{0}, g_watchdog_gap_ms{0};
static std::atomic<double> g_watchdog_max_gap_ms{0};
static MotorLoadLogger *g_motor_load = nullptr;

// True while SAMPLE owns the SC-Hub's spare bandwidth. The fault watchdog
// keeps running; only the slow telemetry and health reads stand aside.
static std::atomic<bool> g_sampling{false};
static std::thread g_sampler;

static std::string loadContext(double tension_mm) {
    std::lock_guard<std::mutex> lock(g_status_mutex);
    const auto &s = g_status;
    return "{\"startup_tension_mm\":" + loadNumber(tension_mm) +
        ",\"spool_radius_mm\":" + loadNumber(SPOOL_RADIUS_MM) +
        ",\"motors_enabled\":" + std::string(g_motors_enabled ? "true" : "false") +
        ",\"fault\":" + (g_fault ? "true" : "false") +
        ",\"fault_node\":" + std::to_string(g_fault_node.load()) +
        ",\"watchdog_checked_monotonic\":" + loadNumber(g_watchdog_checked.load()) +
        ",\"watchdog_last_gap_ms\":" + loadNumber(g_watchdog_gap_ms.load()) +
        ",\"watchdog_max_gap_ms\":" + loadNumber(g_watchdog_max_gap_ms.load()) +
        ",\"controller\":{\"valid\":" + (s.valid ? "true" : "false") +
        ",\"received_monotonic\":" + loadNumber(s.received_monotonic) +
        ",\"x_mm\":" + loadNumber(s.x) + ",\"y_mm\":" + loadNumber(s.y) +
        ",\"vx_mm_s\":" + loadNumber(s.vx) + ",\"vy_mm_s\":" + loadNumber(s.vy) +
        ",\"speed_limit_mm_s\":" + loadNumber(s.vlim) +
        ",\"accel_limit_mm_s2\":" + loadNumber(s.alim) +
        ",\"limit_flags\":" + std::to_string(s.limit_flags) +
        ",\"step_counts\":[" + std::to_string(s.c0) + "," + std::to_string(s.c1) +
        "," + std::to_string(s.c2) + "," + std::to_string(s.c3) + "]}}";
}

// The gains every drive must hold before it is energized (lib/standard_gains.h:
// the drives have twice been found back at their ringing auto-tune). Checked
// at start and before every enable; --gains <dir> picks another saved set,
// --gains none leaves the drives as they are.
static const char STANDARD_GAINS_DIR[] = "sw/drive_config/ki-x0.35-20261118";
static GainSet g_gains;
static bool g_have_gains = false;

// Caller holds g_robot_mutex and the drives are de-energized. False (with the
// reason) when the drives could not be made to hold the set: do not enable.
static bool holdStandardGains(ClearPath &robot, std::string &why) {
    if (!g_have_gains) return true;
    const GainDrives drives = {
        [&robot](unsigned node, double &serial) {
            const LoadValue v = robot.readLoad(node, LoadField::Serial);
            serial = v.value;
            return v.valid;
        },
        [&robot](unsigned node, int param, double &value) {
            return robot.readParameter(node, param, value, nullptr);
        },
        [&robot](unsigned node, int param, double value) {
            return robot.writeParameter(node, param, value, nullptr);
        },
    };
    const int written = applyGainSet(drives, g_gains, why);
    if (written < 0) {
        logf("ERROR: standard drive gains: %s\n", why.c_str());
        return false;
    }
    if (written > 0)
        logf("WARNING: the drives had lost the standard gains; %d value(s) rewritten:\n%s\n",
             written, why.c_str());
    return true;
}

static void faultWatchdog(ClearPath *robot, int teensy_fd) {
    char why[512];
    while (!g_stop) {
        std::this_thread::sleep_for(std::chrono::milliseconds(FAULT_POLL_MS));
        if (!g_motors_enabled || g_fault) { g_watchdog_checked = 0; continue; }
        int bad;
        g_watchdog_waiting = true;
        {
            std::lock_guard<std::mutex> lock(g_robot_mutex);
            g_watchdog_waiting = false;
            // DISABLE may have completed while this poll waited for the SDK
            // mutex. Do not diagnose an intentional disable as a drive fault.
            if (g_stop || !g_motors_enabled || g_fault) {
                g_watchdog_checked = 0;
                continue;
            }
            bad = robot->checkDrives(why, sizeof(why));
            const double now = loadMonotonic();
            const double previous = g_watchdog_checked.exchange(now);
            if (previous > 0) {
                const double gap = (now - previous) * 1000;
                g_watchdog_gap_ms = gap;
                if (gap > g_watchdog_max_gap_ms) g_watchdog_max_gap_ms = gap;
            }
            if (bad < 0) continue;
            // Torque off everything NOW, before anything else.
            robot->disable();
        }
        snprintf(g_fault_why, sizeof(g_fault_why), "%s", why);
        g_fault_node = bad;
        g_fault = true;
        g_motors_enabled = false;
        if (g_motor_load) g_motor_load->command(std::string("WATCHDOG DISABLED: ") + why, loadMonotonic());
        // Stop the step generator. A bare write: the main thread owns the
        // reads on this fd, and the "OK STOP" it swallows is harmless.
        const char stop[] = "STOP\n";
        ssize_t ignored = write(teensy_fd, stop, sizeof(stop) - 1);
        (void)ignored;
        g_fault_unreported = true;
    }
}

// One SDK read that gives way to the fault watchdog first. An SDK transaction
// already in progress cannot be preempted, but none starts ahead of it.
static LoadValue readYielding(ClearPath &robot, unsigned node, LoadField field) {
    while (!g_stop) {
        if (!g_watchdog_waiting) {
            std::unique_lock<std::mutex> lock(g_robot_mutex, std::try_to_lock);
            if (lock.owns_lock() && !g_watchdog_waiting)
                return robot.readLoad(node, field);
        }
        usleep(200);
    }
    LoadValue stopped;
    stopped.error = "stopping";
    stopped.start = stopped.end = loadMonotonic();
    return stopped;
}

// Read every drive's encoder in turn as fast as the bus allows, for `seconds`.
//
// WHY: a 10-25 Hz ring after a stop is invisible to the 10 Hz telemetry and to
// ENC, which reads several values per drive. Whether the SHAFTS ring or only
// the mallet does decides whether servo gains can help at all.
//
// Held in memory and written at the end, so disk latency cannot open a gap.
// Times are CLOCK_MONOTONIC. Ends early on DISABLE or a fault.
//
// `field` is Encoder (the default) or TorqueAmps. The encoder resolves 0.38 mm
// of cable per count, so a shaft ringing by less than that reads flat; the
// drive's measured current shows whether its loop is in the ring at all.
static void sampleDrives(ClearPath *robot, double seconds, std::string path, LoadField field) {
    struct Sample { double start, end, value; unsigned node; bool valid; };
    std::vector<Sample> samples;
    samples.reserve(static_cast<std::size_t>(seconds * 2000.0));
    const double deadline = loadMonotonic() + seconds;
    while (!g_stop && g_motors_enabled && loadMonotonic() < deadline) {
        for (unsigned node = 0; node < 4 && !g_stop; node++) {
            LoadValue v = readYielding(*robot, node, field);
            samples.push_back({v.start, v.end, v.value, node, v.valid});
        }
    }
    FILE *f = fopen(path.c_str(), "w");
    if (f) {
        const bool torque = field == LoadField::TorqueAmps;
        fprintf(f, "start_monotonic,end_monotonic,node,%s,valid\n", torque ? "torque_amps" : "encoder_counts");
        for (const Sample &s : samples)
            fprintf(f, torque ? "%.6f,%.6f,%u,%.4f,%d\n" : "%.6f,%.6f,%u,%.1f,%d\n",
                    s.start, s.end, s.node, s.value, s.valid);
        fclose(f);
        logf("  drive samples: %zu reads -> %s\n", samples.size(), path.c_str());
    } else {
        logf("  drive samples: cannot write %s: %s\n", path.c_str(), strerror(errno));
    }
    g_sampling = false;
}

// Human-readable diagnostics perform several slow SDK transactions. They
// must never run on the TCP/Teensy command thread: a once-per-second 40ms
// stall there interrupts a 100Hz trajectory. Keep SDK access serialized and
// yield to an already-waiting fault watchdog before starting a health poll.
// The callback also lets host tests block diagnostics without opening drives.
static void backgroundHealth(const std::function<void()> &poll) {
    double next = loadMonotonic() + 1.0;
    while (!g_stop) {
        if (g_motors_enabled && !g_fault && !g_watchdog_waiting && !g_sampling &&
            loadMonotonic() >= next) {
            std::unique_lock<std::mutex> lock(g_robot_mutex, std::try_to_lock);
            if (lock.owns_lock() && !g_stop && g_motors_enabled && !g_fault && !g_watchdog_waiting) {
                poll();
                next = loadMonotonic() + 1.0;
            }
        }
        usleep(2000);
    }
}


// Startup pretension in mm. 0 = leave the cables slack.
// Override with --tension <mm>.
static std::atomic<double> g_tension_mm{0.0};

// Both ordinary reads and command waits feed this same persistent framer.
static SerialLines g_teensy_lines;

static void receiveTeensyLine(const char *line) {
    TeensyStatus st;
    if (line[0] == 'S' && line[1] == ' ' && parseStatus(line, st)) {
        std::lock_guard<std::mutex> lock(g_status_mutex);
        g_status = st;
    } else if (*line) {
        logf("  Teensy: %s\n", line);
    }
}

// Process the ENTIRE read, including status after OK, before returning.
static bool waitTeensyOK(int teensy_fd, int timeout_ms = 5000, std::string *response = nullptr) {
    const double deadline = loadMonotonic() + timeout_ms / 1000.0;
    while (loadMonotonic() < deadline) {
        char bytes[4096];
        int n = read(teensy_fd, bytes, sizeof(bytes));
        int reply = 0;
        if (n > 0) {
            g_teensy_lines.feed(bytes, static_cast<std::size_t>(n), [&](const char *line) {
                receiveTeensyLine(line);
                if (!reply && (strncmp(line, "OK", 2) == 0 || strncmp(line, "ERR", 3) == 0)) {
                    reply = strncmp(line, "OK", 2) == 0 ? 1 : -1;
                    if (response) *response = line;
                }
            });
        }
        if (reply) return reply > 0;
        usleep(1000);
    }
    logf("  Teensy response timed out\n");
    return false;
}

// ── Slack take-up ───────────────────────────────────────────────────────
//
// WHY: the first enable after the drives are powered jerks each shaft a
// little and leaves the cables slack, and until 2026-11-18 the fix was by
// hand: enable, disable, turn the spools until the cables were taut, enable
// again. TAKEUP does the same thing with the motors: energize, then wind in
// each cable one step pulse at a time (0.38 mm; the Teensy's SLACK command,
// the same step/dir path and retract direction as TENSION) until that drive's
// own measured current says the cable pulls back, then de-energize. It ends
// where the manual procedure ended -- drives off, cables just taut -- so the
// ENABLE that follows is unchanged and still measures the mallet itself.
//
// Each motor stops on its own; a cable that goes slack again while another
// is wound in (the mallet slides) is picked up on the next pass. Measured
// 2026-11 holding currents: slack 0.0-0.16 A, 1.5 mm pretension ~1.3 A, so
// the default 0.3 A is taut at about a quarter of normal pretension, and a
// cable gains about 0.33 A per step once taut, so each ends between 0.3 and
// roughly 0.65 A. The sign of the current differs per spool; the magnitude
// is what is compared.
//
// Ends early, with all four drives disabled, on: a drive alert, an
// unreadable current, a current above TAKEUP_HARD_AMPS, a cable wound in
// past max_mm without resistance, the time limit, the master stopping, or
// ANY byte from the client (so a second command, or closing the socket, is
// the stop button).
// Mirrors TRIM_MAX_COUNTS in fw/include/cable_trim.h (the firmware refuses
// beyond it too); checked here so a bad request never reaches the Teensy.
static const int TRIM_LIMIT_COUNTS = 40;

static const int TAKEUP_STEPS = 1;
static const double TAKEUP_STEP_MM =
    TAKEUP_STEPS * SPOOL_CIRCUMFERENCE_MM / MotorHardware::STEP_INPUT_COUNTS_PER_REV;
static const double TAKEUP_TAUT_AMPS = 0.30;
static const double TAKEUP_MAX_MM = 150.0;
static const double TAKEUP_HARD_AMPS = 2.5;
static const double TAKEUP_TIMEOUT_S = 120.0;
static const int TAKEUP_SETTLE_MS = 40;
static const int TAKEUP_CONFIRM_READS = 3;

// The four things take-up needs from the drives, so the host test can run
// the real loop against a simulated rig with no SC-Hub.
struct TakeupDrives {
    std::function<bool()> enable;
    std::function<void()> disable;
    std::function<int(char *, size_t)> check;      // ClearPath::checkDrives
    std::function<LoadValue(unsigned)> current;    // measured torque, amps
};

static bool takeupTorques(const TakeupDrives &drives, double amps[4], std::string &why) {
    for (unsigned m = 0; m < 4; m++) {
        double v[3];
        for (int k = 0; k < 3; k++) {
            LoadValue r;
            {
                std::lock_guard<std::mutex> lock(g_robot_mutex);
                r = drives.current(m);
            }
            if (!r.valid) {
                why = "motor " + std::to_string(m) + " current unreadable (" + r.error + ")";
                return false;
            }
            v[k] = r.value;
        }
        // Median of three: one noisy read must not stop or restart a cable.
        if (v[0] > v[1]) std::swap(v[0], v[1]);
        if (v[1] > v[2]) std::swap(v[1], v[2]);
        if (v[0] > v[1]) std::swap(v[0], v[1]);
        amps[m] = v[1];
    }
    return true;
}

static std::string takeUpSlack(const TakeupDrives &drives, int teensy_fd, int client_fd,
                               double taut_amps, double max_mm) {
    logf("  TAKEUP: taut at %.2f A, at most %.0f mm per cable, %.2f mm steps\n",
         taut_amps, max_mm, TAKEUP_STEP_MM);
    if (g_fault) {
        logf("  clearing fault on motor %d (%s)\n", g_fault_node.load(), g_fault_why);
        g_fault = false;
        g_fault_node = -1;
    }
    // A previous session may have left the step timer running (see ENABLE).
    sendTeensy(teensy_fd, "STOP\n");
    waitTeensyOK(teensy_fd, 1000);
    {
        std::lock_guard<std::mutex> lock(g_robot_mutex);
        if (!drives.enable()) return "ERR motor enable failed\n";
    }
    double travel[4] = {0, 0, 0, 0}, amps[4] = {0, 0, 0, 0};
    auto fail = [&](const std::string &why) -> std::string {
        {
            std::lock_guard<std::mutex> lock(g_robot_mutex);
            drives.disable();
        }
        logf("  TAKEUP stopped: %s. Wound in %.1f %.1f %.1f %.1f mm; drives disabled.\n",
             why.c_str(), travel[0], travel[1], travel[2], travel[3]);
        return "ERR takeup: " + why + " -- drives disabled\n";
    };
    // Let the first-enable jerk die out before believing any current.
    for (int i = 0; i < 10 && !g_stop; i++) usleep(50000);

    const double started = loadMonotonic();
    int confirmed = 0;
    while (true) {
        if (g_stop) return fail("master stopping");
        char peek;
        ssize_t pending = recv(client_fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
        if (pending > 0) return fail("stopped by the client");
        if (pending == 0) return fail("client disconnected");
        if (loadMonotonic() - started > TAKEUP_TIMEOUT_S) return fail("time limit reached");
        char alert[512];
        int bad;
        {
            std::lock_guard<std::mutex> lock(g_robot_mutex);
            bad = drives.check(alert, sizeof(alert));
        }
        if (bad >= 0) return fail("motor " + std::to_string(bad) + " " + alert);
        std::string why;
        if (!takeupTorques(drives, amps, why)) return fail(why);

        unsigned mask = 0;
        for (int m = 0; m < 4; m++) {
            if (fabs(amps[m]) > TAKEUP_HARD_AMPS) {
                char msg[96];
                snprintf(msg, sizeof(msg), "motor %d at %.2f A, above the %.1f A ceiling",
                         m, amps[m], TAKEUP_HARD_AMPS);
                return fail(msg);
            }
            if (fabs(amps[m]) < taut_amps) mask |= 1u << m;
        }
        if (!mask) {
            if (++confirmed >= TAKEUP_CONFIRM_READS) break;
            usleep(100000);
            continue;
        }
        confirmed = 0;
        for (int m = 0; m < 4; m++) {
            if ((mask & (1u << m)) && travel[m] + TAKEUP_STEP_MM > max_mm) {
                char msg[160];
                snprintf(msg, sizeof(msg), "motor %d wound in %.0f mm without finding "
                         "tension (cable off its spool, or far more slack than expected)",
                         m, travel[m]);
                return fail(msg);
            }
        }
        char cmd[48];
        snprintf(cmd, sizeof(cmd), "SLACK %u %d\n", mask, TAKEUP_STEPS);
        std::string reply;
        sendTeensy(teensy_fd, cmd);
        if (!waitTeensyOK(teensy_fd, 2000, &reply)) {
            return fail(reply.find("unknown") != std::string::npos
                ? "this firmware has no SLACK command; flash the current image (pio run -d fw -t upload)"
                : "teensy SLACK failed" + (reply.empty() ? std::string() : " (" + reply + ")"));
        }
        for (int m = 0; m < 4; m++)
            if (mask & (1u << m)) travel[m] += TAKEUP_STEP_MM;
        usleep(TAKEUP_SETTLE_MS * 1000);
    }
    {
        std::lock_guard<std::mutex> lock(g_robot_mutex);
        drives.disable();
    }
    logf("  TAKEUP done in %.1f s: wound in %.1f %.1f %.1f %.1f mm, "
         "currents %.2f %.2f %.2f %.2f A; drives disabled, cables taut.\n",
         loadMonotonic() - started, travel[0], travel[1], travel[2], travel[3],
         amps[0], amps[1], amps[2], amps[3]);
    char resp[160];
    snprintf(resp, sizeof(resp), "OK TAKEUP %.1f %.1f %.1f %.1f %.2f %.2f %.2f %.2f\n",
             travel[0], travel[1], travel[2], travel[3], amps[0], amps[1], amps[2], amps[3]);
    return resp;
}

static int handleCommand(const char *line, ClearPath &robot, int client_fd, int teensy_fd) {
    if (!strcmp(line, "LOAD") || !strcmp(line, "LOADMETA")) {
        // Copies cached JSON only: no drive calls, no file reads, no enabling.
        const std::string response = g_motor_load ? "OK " +
            (!strcmp(line, "LOADMETA") ? g_motor_load->source() : g_motor_load->cached()) + "\n"
            : "ERR motor-load logging unavailable\n";
        // Never block the control thread on a slow telemetry consumer. A short
        // write disconnects it so it cannot mistake a partial JSON for a reply.
        ssize_t sent = send(client_fd, response.data(), response.size(), MSG_DONTWAIT | MSG_NOSIGNAL);
        return sent == static_cast<ssize_t>(response.size()) ? 1 : 0;
    }
    if (g_motor_load && (strncmp(line, "CMD ", 4) == 0 || strncmp(line, "ENABLE", 6) == 0 ||
        strncmp(line, "DISABLE", 7) == 0 || strncmp(line, "LIMITS", 6) == 0 || strncmp(line, "RAMP", 4) == 0 ||
        strncmp(line, "PRETENSION", 10) == 0 || strncmp(line, "TAKEUP", 6) == 0 ||
        strncmp(line, "TRIM", 4) == 0))
        g_motor_load->command(line, loadMonotonic());
    char resp[1024];
    // speed MUST be initialized: "CMD x y" parses two fields (sscanf >= 2
    // accepts it) and leaves speed untouched -- previously indeterminate
    // stack memory, which "if (speed > 0.0)" then happily forwarded to the
    // Teensy as a SPEED command. Zero means "no speed given", which the
    // check below already treats as "don't send one".
    double x, y, speed = 0.0, accel = 0.0;

    if (!strcmp(line, "WORKSPACE")) {
        std::string reply;
        sendTeensy(teensy_fd, "WORKSPACE\n");
        if (waitTeensyOK(teensy_fd, 2000, &reply) && reply.find("OK WORKSPACE ") == 0)
            snprintf(resp, sizeof(resp), "%s\n", reply.c_str());
        else
            snprintf(resp, sizeof(resp), "ERR firmware WORKSPACE unavailable; flash the current firmware image\n");
    } else if (strncmp(line, "PRETENSION", 10) == 0) {
        // Configure only: never send TENSION or change energized cables here.
        double mm = 0;
        char extra;
        if (sscanf(line, "PRETENSION %lf %c", &mm, &extra) != 1 ||
            !std::isfinite(mm) || mm < 0 || mm > 6) {
            snprintf(resp, sizeof(resp), "ERR PRETENSION requires 0..6 mm\n");
        } else if (g_motors_enabled) {
            snprintf(resp, sizeof(resp), "ERR disable hardware before changing startup pretension\n");
        } else {
            g_tension_mm = mm;
            logf("  startup pretension -> %.2f mm (next ENABLE)\n", mm);
            snprintf(resp, sizeof(resp), "OK PRETENSION %.2f\n", mm);
        }
    } else if (strncmp(line, "TAKEUP", 6) == 0) {
        // "TAKEUP [taut_amps [max_mm]]". Energizes, winds in slack, and
        // de-energizes; see takeUpSlack. Blocks this thread like TENSION does.
        double taut = TAKEUP_TAUT_AMPS, max_mm = TAKEUP_MAX_MM;
        char extra;
        int got = sscanf(line + 6, "%lf %lf %c", &taut, &max_mm, &extra);
        if (got > 2 || !std::isfinite(taut) || taut < 0.15 || taut > 1.0 ||
            !std::isfinite(max_mm) || max_mm < 1 || max_mm > 300) {
            snprintf(resp, sizeof(resp), "ERR TAKEUP takes [taut_amps 0.15..1 [max_mm 1..300]]\n");
        } else if (g_motors_enabled) {
            snprintf(resp, sizeof(resp), "ERR disable hardware before taking up slack\n");
        } else if (![&robot, &resp]() {
                       std::lock_guard<std::mutex> lock(g_robot_mutex);
                       std::string why;
                       if (holdStandardGains(robot, why)) return true;
                       snprintf(resp, sizeof(resp), "ERR drive gains: %.200s\n", why.c_str());
                       return false;
                   }()) {
        } else {
            const TakeupDrives drives = {
                [&robot]() { return robot.enable(); },
                [&robot]() { robot.disable(); },
                [&robot](char *why, size_t n) { return robot.checkDrives(why, n); },
                [&robot](unsigned m) { return robot.readLoad(m, LoadField::TorqueAmps); },
            };
            const std::string result = takeUpSlack(drives, teensy_fd, client_fd, taut, max_mm);
            write(client_fd, result.data(), result.size());
            return 1;
        }

    } else if (strncmp(line, "ENABLE", 6) == 0) {
        logf("  ENABLE\n");
        if (g_fault) {
            logf("  clearing fault on motor %d (%s)\n", g_fault_node.load(),
                 g_fault_why);
            g_fault = false;
            g_fault_node = -1;
        }
        std::lock_guard<std::mutex> lock(g_robot_mutex);

        // 0. The drives must hold the standard gains before they are energized.
        std::string gains_why;
        if (!holdStandardGains(robot, gains_why)) {
            snprintf(resp, sizeof(resp), "ERR drive gains: %.200s\n", gains_why.c_str());
            write(client_fd, resp, strlen(resp));
            return 1;
        }

        // 1. Enable sFoundation motors (torque on, no motion commands)
        if (!robot.enable()) {
            snprintf(resp, sizeof(resp), "ERR motor enable failed\n");
            write(client_fd, resp, strlen(resp));
            return 1;
        }

        // 2. Send CAL, TENSION, START to Teensy (all motion via step/dir)
        //
        // The calibration point may be supplied as "ENABLE x y". Measure it
        // rather than assuming — vision/bin/track_mallet.py reports where the
        // mallet actually is. Falling back to HOME asserts the mallet is at
        // the centre of the robot half, and if it is not, every subsequent
        // command is offset by however far off it was.
        double cx = HOME_X;
        double cy = HOME_Y;
        double cth = MALLET_THETA_RAD * 180.0 / M_PI;
        int ngot = sscanf(line + 6, "%lf %lf %lf", &cx, &cy, &cth);
        if (ngot < 2) {
            cx = HOME_X;
            cy = HOME_Y;
            logf("  WARNING: no calibration point given, assuming the mallet "
                 "is at HOME (%.1f, %.1f)\n", cx, cy);
        } else {
            logf("  calibrating at measured (%.1f, %.1f) theta %.2f deg%s\n",
                 cx, cy, cth, ngot < 3 ? "  (nominal)" : "");
        }
        // A previous session may have left the Teensy's step timer running:
        // the runner brakes and disconnects WITHOUT disabling, by design,
        // so the drives keep holding. CAL refuses while the timer runs
        // ("ERR stop timer before calibrating", 2026-09-06, which made every
        // second ENABLE fail). Stop it first; "ERR not running" is the
        // Teensy's answer when it was already stopped, and is fine.
        sendTeensy(teensy_fd, "STOP\n");
        waitTeensyOK(teensy_fd);
        char cmd[64];
        snprintf(cmd, sizeof(cmd), "CAL %.1f %.1f %.2f\n", cx, cy, cth);
        sendTeensy(teensy_fd, cmd);
        if (!waitTeensyOK(teensy_fd)) {
            snprintf(resp, sizeof(resp), "ERR teensy CAL failed\n");
            write(client_fd, resp, strlen(resp));
            return 1;
        }

        // Pretension: retract every cable by this much to take up slack.
        // ZERO for bring-up — the rig is force-closed, so pretension turns a
        // modelling error into cables fighting each other. Start loose and
        // raise it only once the cable model is trusted.
        const double tension_mm = g_tension_mm.load();
        if (tension_mm > 0.0) {
            // Bracket the retraction with the drives' OWN encoders.
            //
            // Tensioning is the one moment every motor is commanded exactly
            // the same distance, which makes it the cleanest per-motor test
            // the rig ever performs: all four should report the same travel,
            // so any motor that does not stands out without needing to know
            // anything about the kinematics. The Teensy cannot see this --
            // it counts the pulses it emitted, which is its intent, not the
            // outcome. A drive that never got the pulses and a spool
            // slipping on its shaft look identical from there, and opposite
            // from here: the first shows no encoder travel, the second shows
            // full travel with no cable moving.
            double p0[4], p1[4], trq0[4], trq1[4];
            unsigned res0[4], res1[4];
            bool have0 = robot.readEncoders(p0, res0, trq0);

            char tcmd[64];
            snprintf(tcmd, sizeof(tcmd), "TENSION %.2f\n", tension_mm);
            sendTeensy(teensy_fd, tcmd);
            if (!waitTeensyOK(teensy_fd, 10000)) {
                snprintf(resp, sizeof(resp), "ERR teensy TENSION failed\n");
                write(client_fd, resp, strlen(resp));
                return 1;
            }

            if (have0 && robot.readEncoders(p1, res1, trq1)) {
                logf("  pretension %.2f mm — per-motor encoder travel:\n",
                     tension_mm);
                for (int m = 0; m < 4; m++) {
                    if (!res1[m]) {
                        logf("    motor %d: resolution unknown\n", m);
                        continue;
                    }
                    double mm = (p1[m] - p0[m]) / res1[m]
                              * SPOOL_CIRCUMFERENCE_MM;
                    // Sign is raw drive-positive and differs per spool, so
                    // compare MAGNITUDES; the alarming case is a zero next
                    // to three non-zeros.
                    logf("    motor %d: %+7.2f mm  torque %5.1f -> %5.1f %%%s\n",
                         m, mm, trq0[m], trq1[m],
                         fabs(mm) < 0.25 * tension_mm ? "   <-- DID NOT MOVE"
                                                        : "");
                }
            }
        } else {
            logf("  pretension disabled (cables left slack)\n");
        }

        sendTeensy(teensy_fd, "START\n");
        if (!waitTeensyOK(teensy_fd)) {
            snprintf(resp, sizeof(resp), "ERR teensy START failed\n");
            write(client_fd, resp, strlen(resp));
            return 1;
        }

        g_motors_enabled = true;
        snprintf(resp, sizeof(resp), "OK\n");
        logf("  -> enabled\n");
        robot.pollHealth();   // state right after energizing

    } else if (strncmp(line, "DISABLE", 7) == 0) {
        logf("  DISABLE\n");
        std::lock_guard<std::mutex> lock(g_robot_mutex);

        // 1. Stop Teensy motion controller
        sendTeensy(teensy_fd, "STOP\n");
        waitTeensyOK(teensy_fd);

        // 2. Release tension -- unless a drive has faulted, in which case
        // RELEASE would be three motors moving against a dead fourth.
        if (!g_fault) {
            sendTeensy(teensy_fd, "RELEASE\n");
            waitTeensyOK(teensy_fd, 10000);
        }

        // 3. Disable sFoundation motors
        robot.disable();
        g_motors_enabled = false;

        snprintf(resp, sizeof(resp), "OK\n");
        logf("  -> disabled\n");

    } else if (sscanf(line, "CMD %lf %lf %lf %lf", &x, &y, &speed, &accel) >= 2) {
        // "CMD x y speed" or "CMD x y". The speed is NOT ignored: the Teensy
        // owns the trajectory, so we push the cap down to it whenever it
        // changes. Dropping it here silently left the machine running at the
        // firmware's stepper-limited maximum instead of what the caller asked
        // for.
        if (g_fault) {
            snprintf(resp, sizeof(resp),
                     "ERR fault: motor %d %s -- all drives disabled, "
                     "re-ENABLE to clear\n", g_fault_node.load(), g_fault_why);
            write(client_fd, resp, strlen(resp));
            return 1;
        }
        if (!g_motors_enabled) {
            snprintf(resp, sizeof(resp), "ERR motors not enabled\n");
            write(client_fd, resp, strlen(resp));
            return 1;
        }

        // A fourth field is this move's accel cap, forwarded the same way
        // (ACCEL, only on change): a policy that commands its accel per
        // move (action_mode profile_a, 2026-09-06) rides on CMD rather
        // than on LIMITS, which costs two Teensy round trips. The Teensy
        // clamps to its own ceiling.
        static double last_accel = -1.0;
        if (accel > 0.0 && accel != last_accel) {
            char acmd[64];
            snprintf(acmd, sizeof(acmd), "ACCEL %.1f\n", accel);
            sendTeensy(teensy_fd, acmd);
            waitTeensyOK(teensy_fd);
            last_accel = accel;
        }
        static double last_speed = -1.0;
        if (speed > 0.0 && speed != last_speed) {
            char scmd[64];
            snprintf(scmd, sizeof(scmd), "SPEED %.2f\n", speed);
            sendTeensy(teensy_fd, scmd);
            waitTeensyOK(teensy_fd, 1000);
            last_speed = speed;
            logf("  speed limit -> %.1f mm/s\n", speed);
        }

        // Forward to Teensy as "CMD x y\n"
        char cmd[64];
        snprintf(cmd, sizeof(cmd), "CMD %.2f %.2f\n", x, y);
        sendTeensy(teensy_fd, cmd);
        if (!waitTeensyOK(teensy_fd)) {
            snprintf(resp, sizeof(resp), "ERR teensy CMD failed\n");
            write(client_fd, resp, strlen(resp));
            return 1;
        }

        snprintf(resp, sizeof(resp), "OK\n");

    } else if (strncmp(line, "POS", 3) == 0) {
        std::lock_guard<std::mutex> lock(g_status_mutex);
        if (g_status.valid) {
            snprintf(resp, sizeof(resp), "OK %.2f %.2f %.2f %.2f %.9f\n",
                     g_status.x, g_status.y, g_status.vx, g_status.vy,
                     g_status.received_monotonic);
        } else {
            snprintf(resp, sizeof(resp), "ERR no status available\n");
        }

    } else if (strncmp(line, "STATUS", 6) == 0) {
        std::lock_guard<std::mutex> lock(g_status_mutex);
        if (g_status.valid) {
            snprintf(resp, sizeof(resp),
                     "OK %.2f %.2f %.2f %.2f %d %d %d %d %.1f %.1f %d "
                     "%.4f %.4f %.4f %.4f\n",
                     g_status.x, g_status.y, g_status.vx, g_status.vy,
                     g_status.c0, g_status.c1, g_status.c2, g_status.c3,
                     g_status.vlim, g_status.alim, g_status.limit_flags,
                     g_status.sfrac, g_status.afrac,
                     g_status.speak, g_status.apeak);
        } else {
            snprintf(resp, sizeof(resp), "ERR no status available\n");
        }

    } else if (strncmp(line, "LIMITS", 6) == 0) {
        // Set the trajectory speed and acceleration caps at runtime. Both
        // live in the Teensy; this only forwards them.
        double sp, ac;
        if (sscanf(line, "LIMITS %lf %lf", &sp, &ac) != 2) {
            snprintf(resp, sizeof(resp), "ERR LIMITS needs speed accel\n");
        } else {
            char c[64];
            snprintf(c, sizeof(c), "SPEED %.2f\n", sp);
            sendTeensy(teensy_fd, c);
            waitTeensyOK(teensy_fd);
            snprintf(c, sizeof(c), "ACCEL %.2f\n", ac);
            sendTeensy(teensy_fd, c);
            waitTeensyOK(teensy_fd);
            logf("  limits -> %.1f mm/s, %.1f mm/s^2\n", sp, ac);
            snprintf(resp, sizeof(resp), "OK\n");
        }

    } else if (strncmp(line, "RAMP", 4) == 0) {
        // Jerk-limit ramp in ms. Lives in the Teensy; this only forwards it.
        double ms;
        if (sscanf(line, "RAMP %lf", &ms) != 1) {
            snprintf(resp, sizeof(resp), "ERR RAMP needs milliseconds\n");
        } else {
            char c[64];
            snprintf(c, sizeof(c), "RAMP %.3f\n", ms);
            sendTeensy(teensy_fd, c);
            waitTeensyOK(teensy_fd);
            logf("  ramp -> %.2f ms\n", ms);
            snprintf(resp, sizeof(resp), "OK RAMP\n");
        }
    } else if (strncmp(line, "RESETPEAK", 9) == 0) {
        sendTeensy(teensy_fd, "RESETPEAK\n");
        waitTeensyOK(teensy_fd);
        snprintf(resp, sizeof(resp), "OK\n");

    } else if (strncmp(line, "ENC", 3) == 0) {
        // The drives' own encoders — the only measurement of where the
        // motors actually are, as opposed to where the Teensy believes it
        // stepped them. Reported raw (counts, counts/rev, % torque) so the
        // consumer can decide what to do with the sign; the mapping from
        // drive-positive to cable-retract is not yet established, and
        // baking a guess in here would hide exactly the thing this is for.
        double posn[4], trq[4];
        unsigned res[4];
        if (!robot.readEncoders(posn, res, trq)) {
            snprintf(resp, sizeof(resp), "ERR drives unreadable\n");
        } else {
            snprintf(resp, sizeof(resp),
                     "OK %.1f %.1f %.1f %.1f %u %u %u %u "
                     "%.1f %.1f %.1f %.1f\n",
                     posn[0], posn[1], posn[2], posn[3],
                     res[0], res[1], res[2], res[3],
                     trq[0], trq[1], trq[2], trq[3]);
        }

    } else if (strncmp(line, "SAMPLE", 6) == 0) {
        // Starts in the background and answers at once: the client has moves
        // to send while this runs. Reads only.
        // "SAMPLE <seconds> [torque]": the drives' encoders, or with "torque"
        // their measured current instead (one field, so the rate stays ~100 Hz
        // per motor).
        double seconds = 0.0;
        char what[16] = "";
        int got = sscanf(line, "SAMPLE %lf %15s", &seconds, what);
        const bool torque = got == 2 && !strcmp(what, "torque");
        if (got < 1 || (got == 2 && !torque) || !(seconds >= 0.5 && seconds <= 120.0)) {
            snprintf(resp, sizeof(resp), "ERR SAMPLE needs seconds, 0.5 to 120, then optionally torque\n");
        } else if (!g_motors_enabled || g_fault) {
            snprintf(resp, sizeof(resp), "ERR motors not enabled\n");
        } else if (g_sampling.exchange(true)) {
            snprintf(resp, sizeof(resp), "ERR sampling already running\n");
        } else {
            if (g_sampler.joinable()) g_sampler.join();
            mkdir("logs/drive_samples", 0755);
            char path[256];
            snprintf(path, sizeof(path), "logs/drive_samples/%.0f-%d.csv",
                     loadWallTime() * 1000000, getpid());
            g_sampler = std::thread(sampleDrives, &robot, seconds, std::string(path),
                                    torque ? LoadField::TorqueAmps : LoadField::Encoder);
            snprintf(resp, sizeof(resp), "OK SAMPLE %s\n", path);
        }

    } else if (strncmp(line, "TRIM", 4) == 0) {
        // "TRIM" reports and "TRIM c0 c1 c2 c3" sets each cable's length trim
        // in step counts, positive = longer (fw/include/cable_trim.h). The
        // Teensy walks each trim to its target at 4 mm/s while it holds; the
        // reply is "OK TRIM current x4 target x4", so the caller polls until
        // they agree. For the tensioned calibration sweep, which winds in a
        // slack cable and pays out a hard-pulling one at a held point.
        long c[4];
        char extra;
        int got = sscanf(line + 4, "%ld %ld %ld %ld %c", &c[0], &c[1], &c[2], &c[3], &extra);
        bool ok = got == EOF || got == 4;
        for (int m = 0; ok && got == 4 && m < 4; m++)
            ok = c[m] >= -TRIM_LIMIT_COUNTS && c[m] <= TRIM_LIMIT_COUNTS;
        std::string reply;
        if (!ok) {
            snprintf(resp, sizeof(resp), "ERR TRIM takes nothing or four counts within +-%d\n",
                     TRIM_LIMIT_COUNTS);
        } else if (g_fault) {
            snprintf(resp, sizeof(resp), "ERR fault: re-enable first\n");
        } else if (got == 4 && !g_motors_enabled) {
            snprintf(resp, sizeof(resp), "ERR motors not enabled\n");
        } else {
            char cmd[96];
            if (got == 4)
                snprintf(cmd, sizeof(cmd), "TRIM %ld %ld %ld %ld\n", c[0], c[1], c[2], c[3]);
            else
                snprintf(cmd, sizeof(cmd), "TRIM\n");
            sendTeensy(teensy_fd, cmd);
            if (waitTeensyOK(teensy_fd, 1000, &reply) && reply.find("OK TRIM ") == 0) {
                if (got == 4) logf("  trim -> %ld %ld %ld %ld counts\n", c[0], c[1], c[2], c[3]);
                snprintf(resp, sizeof(resp), "%s\n", reply.c_str());
            } else {
                snprintf(resp, sizeof(resp), "ERR firmware TRIM unavailable; flash the current firmware image\n");
            }
        }

    } else if (strncmp(line, "AMPS", 4) == 0) {
        // "AMPS [reads]": every drive's measured current, `reads` reads each
        // (1..60, default 10), one drive after another, as the mean then the
        // standard deviation, signed as the drives report them. Read only,
        // and it gives way to the fault watchdog like SAMPLE. The tensioned
        // sweep reads it between trims; ~10 ms a round on the rig.
        int reads = 10;
        char extra;
        int got = sscanf(line + 4, "%d %c", &reads, &extra);
        if (!(got == EOF || got == 1) || reads < 1 || reads > 60) {
            snprintf(resp, sizeof(resp), "ERR AMPS takes reads 1..60\n");
        } else if (!g_motors_enabled || g_fault) {
            snprintf(resp, sizeof(resp), "ERR motors not enabled\n");
        } else if (g_sampling) {
            snprintf(resp, sizeof(resp), "ERR sampling already running\n");
        } else {
            double sum[4] = {0, 0, 0, 0}, sq[4] = {0, 0, 0, 0};
            int n[4] = {0, 0, 0, 0};
            for (int r = 0; r < reads && !g_stop; r++)
                for (unsigned node = 0; node < 4 && !g_stop; node++) {
                    LoadValue v = readYielding(robot, node, LoadField::TorqueAmps);
                    if (!v.valid || !std::isfinite(v.value)) continue;
                    sum[node] += v.value;
                    sq[node] += v.value * v.value;
                    n[node]++;
                }
            if (!n[0] || !n[1] || !n[2] || !n[3]) {
                snprintf(resp, sizeof(resp), "ERR drives unreadable\n");
            } else {
                double mean[4], sd[4];
                for (int m = 0; m < 4; m++) {
                    mean[m] = sum[m] / n[m];
                    sd[m] = std::sqrt(std::max(0.0, sq[m] / n[m] - mean[m] * mean[m]));
                }
                snprintf(resp, sizeof(resp), "OK AMPS %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
                         mean[0], mean[1], mean[2], mean[3], sd[0], sd[1], sd[2], sd[3]);
            }
        }

    } else if (strncmp(line, "QUIT", 4) == 0) {
        return 0;

    } else {
        snprintf(resp, sizeof(resp), "ERR unknown command\n");
    }

    write(client_fd, resp, strlen(resp));
    return 1;
}

// ── Main ────────────────────────────────────────────────────────────────

int main(int argc, char *argv[]) {
    struct sigaction sa = {};
    sa.sa_handler = sigHandler;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    int port = DEFAULT_PORT;
    const char *teensy_path = nullptr;
    std::string gains_dir = STANDARD_GAINS_DIR;
    double load_hz = 10.0;

    // One parser for everything. Note the bare-argument case: anything not
    // recognised used to become the Teensy path silently, so a flag handled
    // elsewhere (or a typo) turned into a device name and the failure showed
    // up as "Failed to open 1". Unknown flags are now an error.
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--port") && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if (!strcmp(a, "--teensy") && i + 1 < argc) {
            teensy_path = argv[++i];
        } else if (!strcmp(a, "--gains") && i + 1 < argc) {
            gains_dir = argv[++i];
        } else if (!strcmp(a, "--tension") && i + 1 < argc) {
            g_tension_mm = atof(argv[++i]);
        } else if (!strcmp(a, "--load-hz") && i + 1 < argc) {
            char *end = nullptr;
            load_hz = strtod(argv[++i], &end);
            if (!end || end == argv[i] || *end || !std::isfinite(load_hz) || load_hz < 0 || load_hz > 50) {
                fprintf(stderr, "--load-hz must be 0 (off) or between 0 and 50\n"); return 1;
            }
        } else if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            printf("usage: cdpr_master [--teensy /dev/ttyACMx] [--port N]\n"
                   "                   [--tension MM] [--load-hz HZ] [--gains DIR|none]\n\n"
                   "  --gains DIR   the drive gains (a drive_gains backup directory) the\n"
                   "                drives must hold; checked at start and before every\n"
                   "                enable, rewritten when a drive has lost them.\n"
                   "                Default sw/drive_config/ki-x0.35-20261118; none = leave\n"
                   "                the drives as they are.\n"
                   "  --tension MM  retract every cable by MM on ENABLE to\n"
                   "                take up slack (default 0, cables loose)\n"
                   "  --load-hz HZ  background motor logging (default 10, 0 off)\n");
            return 0;
        } else if (a[0] == '-') {
            fprintf(stderr, "unknown option '%s' (try --help)\n", a);
            return 1;
        } else {
            teensy_path = a;   // bare argument: the Teensy device path
        }
    }

    logf("Startup pretension: %.2f mm%s\n", g_tension_mm.load(),
         g_tension_mm > 0.0 ? "" : "  (cables left slack)");

    mkdir("logs", 0755);
    g_log = fopen("logs/cdpr_master.log", "w");
    FILE *errlog = fopen("logs/cdpr_master_debug.log", "w");
    if (errlog) {
        dup2(fileno(errlog), STDERR_FILENO);
        fclose(errlog);
        setvbuf(stderr, NULL, _IOLBF, 0);
    }

    logf("=== CDPR Master ===\n");

    // ── Connect to Teensy ──

    std::string teensy_dev;
    if (teensy_path) {
        teensy_dev = teensy_path;
    } else {
        teensy_dev = findTeensy();
        if (teensy_dev.empty()) {
            logf("ERROR: No Teensy found (no /dev/ttyACM* device)\n");
            return 1;
        }
    }

    logf("Opening Teensy on %s\n", teensy_dev.c_str());
    int teensy_fd = openTeensy(teensy_dev.c_str());
    if (teensy_fd < 0) {
        logf("ERROR: Failed to open %s: %s\n", teensy_dev.c_str(), strerror(errno));
        return 1;
    }
    logf("Teensy connected.\n");

    // ── Connect to sFoundation motors ──

    ClearPath robot;

    if (!robot.connect()) {
        logf("ERROR: Failed to connect to CDPR motors\n");
        close(teensy_fd);
        return 1;
    }
    logf("Motors connected (not yet enabled).\n");

    // Clear latched faults NOW rather than at ENABLE. A shutdown survives
    // the process exiting, so the drives can come up already refusing to
    // energize, and finding that out only when someone presses enable puts
    // the report at the wrong end of the session -- the fault belongs to
    // the PREVIOUS run and reads as evidence about it. Not fatal if some
    // will not clear: they are reported and enable can still be attempted.
    robot.clearFaults();

    robot.reportTorqueLimits();

    if (gains_dir != "none") {
        if (!loadGainSet(gains_dir, g_gains)) {
            logf("ERROR: no complete set of drive gains in %s/gains.json "
                 "(run from the repo root, or pass --gains none)\n", gains_dir.c_str());
            close(teensy_fd);
            return 1;
        }
        g_have_gains = true;
        std::string why;
        std::lock_guard<std::mutex> lock(g_robot_mutex);
        if (!holdStandardGains(robot, why)) {
            close(teensy_fd);
            return 1;
        }
        logf("Standard drive gains (%s): %s.\n", gains_dir.c_str(),
             why.find("already") == 0 || why.find("all four") == 0 ? why.c_str() : "rewritten, see above");
    } else {
        logf("WARNING: --gains none: the drives' own gains are used unchecked.\n");
    }

    // ── TCP server ──

    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        perror("socket");
        close(teensy_fd);
        robot.disconnect();
        return 1;
    }

    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);

    if (bind(server_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("bind");
        close(server_fd);
        close(teensy_fd);
        robot.disconnect();
        return 1;
    }

    listen(server_fd, 1);
    fcntl(server_fd, F_SETFL, O_NONBLOCK);

    logf("Listening on localhost:%d\n", port);
    logf("Ctrl+C to stop.\n\n");

    // ── Main loop ──

    int client_fd = -1;
    char tcp_buf[4096];
    int tcp_len = 0;


    std::unique_ptr<MotorLoadLogger> load_logger;
    std::thread telemetry;
    if (load_hz > 0) {
        mkdir("logs/motor_load", 0755);
        char path[256];
        snprintf(path, sizeof(path), "logs/motor_load/%.0f-%d.jsonl", loadWallTime() * 1000000, getpid());
        load_logger.reset(new MotorLoadLogger(path, load_hz,
            [&robot](unsigned node, LoadField field) {
                // Yield to safety/enable operations between EVERY SDK field.
                // Actual durations and watchdog gaps are recorded.
                return readYielding(robot, node, field);
            }, []() { return loadContext(g_tension_mm.load()); }));
        if (load_logger->open()) {
            g_motor_load = load_logger.get();
            logf("Motor-load log: %s (target %.1f Hz, enabled and disabled)\n", path, load_hz);
            telemetry = std::thread([&load_logger, load_hz]() {
                while (!g_stop) {
                    double next = loadMonotonic() + 1.0 / load_hz;
                    if (!g_sampling) load_logger->sample();
                    // No catch-up bursts after slow I/O. Remain responsive to exit.
                    while (!g_stop && loadMonotonic() < next) usleep(2000);
                }
            });
        } else {
            logf("WARNING: cannot create motor-load log %s: %s\n", path, strerror(errno));
        }
    }
    std::thread watchdog(faultWatchdog, &robot, teensy_fd);
    std::thread health([&robot]() { backgroundHealth([&robot]() { robot.pollHealth(); }); });

    while (!g_stop) {
        if (g_fault_unreported.exchange(false)) {
            logf("\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
                 "!!  DRIVE FAULT: motor %d %s\n"
                 "!!  All four drives disabled and the Teensy stopped, so the\n"
                 "!!  other three could not keep pulling. Resolve the reported\n"
                 "!!  fault before re-enabling.\n"
                 "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n\n",
                 g_fault_node.load(), g_fault_why);
        }
        // ── Accept TCP connections ──
        //
        // One client at a time, deliberately: two things steering the same
        // paddle is not a state worth supporting. But a SECOND caller must be
        // turned away out loud. This used to simply not accept while busy,
        // which left the newcomer's connect() succeeding into the kernel
        // backlog and then hanging forever, so the web UI quietly holding the
        // slot presented downstream as "cdpr_master did not answer" — a
        // timeout that reads like a wedged master and sends you looking at
        // the wrong process entirely.
        if (client_fd < 0) {
            client_fd = accept(server_fd, NULL, NULL);
            if (client_fd >= 0) {
                fcntl(client_fd, F_SETFL, O_NONBLOCK);
                int flag = 1;
                setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
                tcp_len = 0;
                logf("Client connected.\n");
            }
        } else {
            int extra = accept(server_fd, NULL, NULL);
            if (extra >= 0) {
                static const char busy[] =
                    "ERR busy: another client already holds this master "
                    "(the web UI in Hardware mode is the usual one) — "
                    "disconnect it first\n";
                ssize_t ignored = write(extra, busy, sizeof(busy) - 1);
                (void)ignored;
                close(extra);
                logf("Rejected a second client (already have one).\n");
            }
        }

        // ── Read from Teensy ──
        {
            char bytes[4096];
            int n = read(teensy_fd, bytes, sizeof(bytes));
            if (n > 0) g_teensy_lines.feed(bytes, static_cast<std::size_t>(n), receiveTeensyLine);
        }

        // ── Read from TCP client ──
        if (client_fd >= 0) {
            int n = read(client_fd, tcp_buf + tcp_len, sizeof(tcp_buf) - tcp_len - 1);
            if (n > 0) {
                tcp_len += n;
                tcp_buf[tcp_len] = '\0';

                char *start = tcp_buf;
                char *nl;
                while ((nl = strchr(start, '\n')) != NULL) {
                    *nl = '\0';
                    int rc = handleCommand(start, robot, client_fd, teensy_fd);
                    if (rc == 0) {
                        close(client_fd);
                        client_fd = -1;
                        logf("Client disconnected (QUIT).\n");
                        break;
                    } else if (rc < 0) {
                        logf("ERROR: command failed, shutting down.\n");
                        close(client_fd);
                        client_fd = -1;
                        g_stop = 1;
                        break;
                    }
                    start = nl + 1;
                }

                if (client_fd >= 0 && start > tcp_buf) {
                    tcp_len = tcp_buf + tcp_len - start;
                    memmove(tcp_buf, start, tcp_len);
                }
            } else if (n == 0) {
                close(client_fd);
                client_fd = -1;
                tcp_len = 0;
                logf("Client disconnected.\n");
            } else if (errno != EAGAIN && errno != EWOULDBLOCK) {
                close(client_fd);
                client_fd = -1;
                tcp_len = 0;
                logf("Client error: %s\n", strerror(errno));
            }
        }

        usleep(100);
    }

    // ── Shutdown ──
    logf("\nShutting down...\n");
    watchdog.join();
    if (g_sampler.joinable()) g_sampler.join();

    if (g_motors_enabled) {
        std::lock_guard<std::mutex> lock(g_robot_mutex);
        sendTeensy(teensy_fd, "STOP\n");
        usleep(50000);
        sendTeensy(teensy_fd, "RELEASE\n");
        usleep(500000);
        robot.disable();
    }

    // Slow/full disks must not make telemetry joining precede de-energizing.
    if (telemetry.joinable()) telemetry.join();
    health.join();

    if (client_fd >= 0) close(client_fd);
    close(server_fd);
    close(teensy_fd);
    robot.disconnect();
    if (load_logger) load_logger->close();
    g_motor_load = nullptr;
    logf("Done.\n");
    if (g_log) fclose(g_log);
    return 0;
}
