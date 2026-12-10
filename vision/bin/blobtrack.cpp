// Free-running blob tracker: streams BLOB COORDINATES, not frames.
//
// `snap --stream` hands over whole frames one request at a time, which is
// right for calibration and hopeless for tracking a puck. At 200 Hz a
// 1440x1080 Mono8 frame is 311 MB/s down a pipe, and the request/response
// round trip puts Python in the hot loop. Here the thresholding and
// centroiding happen in C++ on the frame the SDK already handed us, and what
// crosses the pipe is a few dozen bytes per frame.
//
// Deliberately dumb about WHAT it found. It reports every bright blob; which
// one is the puck, which is the paddle and which are the bolted-down markers
// is a question about calibration, and calibration lives in Python. That also
// means this binary does not go stale when the marker layout changes.
//
// Output on stdout, one line per frame, ASCII (a few dozen bytes at 200 Hz is
// nothing, and being able to `head` the stream while debugging is worth more
// than the bytes):
//
//     F <seq> <t_us> <n>  <x> <y> <area>  <x> <y> <area> ...
//
// t_us is the camera's own timestamp where available, so latency in this
// process cannot corrupt a velocity estimate. Blobs are brightest-first.
//
// Usage:
//   vision/build/blobtrack --fps 200 --exposure 300 --threshold 90
//   vision/build/blobtrack --probe        # report achievable rate and exit
//
// Recording while tracking (off unless asked for): with BLOBTRACK_RECORD=<path
// without extension> in the environment, every BLOBTRACK_RECORD_EVERY-th frame
// (default 2, so 100 fps) is also handed to an ffmpeg child that writes
// <path>.mov (<path>_2.mov, ... when that exists), tagged with the real rate. <path>.times has one "<seq> <t_us>"
// line per recorded frame and <path>.blobs every F line, so the picture can be
// matched to what the tracker saw. The camera serves one program at a time,
// so this is the only way to film a game from above. The frame is copied into
// a ring and written by a second thread at normal priority; when that thread
// falls behind the frame is dropped (counted at the end of .times), never
// waited for.

#include "Spinnaker.h"
#include "SpinGenApi/SpinnakerGenApi.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace Spinnaker;
using namespace Spinnaker::GenApi;

static volatile sig_atomic_t g_stop = 0;
static void onStop(int) { g_stop = 1; }

// Frames for the recording go through a single-producer single-consumer ring:
// the acquisition loop only copies a frame and moves an index.
struct Recorder {
    static const unsigned SLOTS = 64;
    int W = 0, H = 0;
    std::vector<std::vector<unsigned char> > slot;
    std::vector<unsigned long> seqs;
    std::vector<unsigned long long> tus;
    std::atomic<unsigned> head{0}, tail{0};
    std::atomic<bool> done{false};
    unsigned long dropped = 0, written = 0;
    bool broken = false;
    int fd = -1;
    pid_t pid = -1;
    FILE *times = NULL, *blobs = NULL;
    std::thread th;
    bool on = false;

    bool start(const std::string &asked, int w, int h, double rate) {
        // The tracker can be started more than once in a session; never
        // overwrite, take <path>_2, _3, ... instead.
        std::string base = asked;
        struct stat st;
        for (int k = 2; stat((base + ".mov").c_str(), &st) == 0; k++) {
            if (k > 99) return false;
            base = asked + "_" + std::to_string(k);
        }
        const std::string mov = base + ".mov";
        times = fopen((base + ".times").c_str(), "w");
        blobs = fopen((base + ".blobs").c_str(), "w");
        int p[2];
        if (!times || !blobs || pipe(p) != 0) {
            fprintf(stderr, "record: cannot write %s.*, not recording\n", base.c_str());
            return false;
        }
        char size[32], fr[32];
        snprintf(size, sizeof size, "%dx%d", w, h);
        snprintf(fr, sizeof fr, "%.4f", rate);
        pid = fork();
        if (pid == 0) {
            setsid();                      // Ctrl-C in the terminal must not reach ffmpeg
            struct sched_param sp = {};
            sched_setscheduler(0, SCHED_OTHER, &sp);
            dup2(p[0], 0);
            close(p[0]);
            close(p[1]);
            int lg = open((base + ".ffmpeg.log").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (lg >= 0) { dup2(lg, 2); dup2(lg, 1); }
            execlp("ffmpeg", "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "gray",
                   "-s", size, "-framerate", fr, "-i", "-", "-pix_fmt", "yuv420p",
                   "-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", "14",
                   "-tag:v", "hvc1", mov.c_str(), (char *)NULL);
            _exit(127);
        }
        close(p[0]);
        if (pid < 0) { close(p[1]); return false; }
        fd = p[1];
        fcntl(fd, F_SETPIPE_SZ, 1 << 20);
        W = w; H = h;
        slot.assign(SLOTS, std::vector<unsigned char>((size_t)w * h));
        seqs.assign(SLOTS, 0);
        tus.assign(SLOTS, 0);
        th = std::thread(&Recorder::run, this);
        on = true;
        fprintf(stderr, "record: %s at %s fps\n", mov.c_str(), fr);
        return true;
    }

    void push(const unsigned char *img, unsigned long seq, unsigned long long t) {
        const unsigned h = head.load(std::memory_order_relaxed);
        const unsigned n = (h + 1) % SLOTS;
        if (n == tail.load(std::memory_order_acquire)) { dropped++; return; }
        memcpy(slot[h].data(), img, (size_t)W * H);
        seqs[h] = seq;
        tus[h] = t;
        head.store(n, std::memory_order_release);
    }

    void run() {
        sigset_t ss;
        sigemptyset(&ss);
        sigaddset(&ss, SIGPIPE);           // a dead ffmpeg is a failed write, not our death
        sigaddset(&ss, SIGINT);
        sigaddset(&ss, SIGTERM);
        pthread_sigmask(SIG_BLOCK, &ss, NULL);
        struct sched_param sp = {};
        pthread_setschedparam(pthread_self(), SCHED_OTHER, &sp);
        for (;;) {
            const unsigned t = tail.load(std::memory_order_relaxed);
            if (t == head.load(std::memory_order_acquire)) {
                if (done.load()) break;
                usleep(500);
                continue;
            }
            const unsigned char *d = slot[t].data();
            size_t left = (size_t)W * H;
            while (left && !broken) {
                const ssize_t k = write(fd, d, left);
                if (k < 0) { if (errno == EINTR) continue; broken = true; break; }
                d += k;
                left -= (size_t)k;
            }
            if (!broken) { fprintf(times, "%lu %llu\n", seqs[t], tus[t]); written++; }
            tail.store((t + 1) % SLOTS, std::memory_order_release);
        }
    }

    void stop() {
        if (!on) return;
        done.store(true);
        th.join();
        close(fd);
        int status = 0;
        waitpid(pid, &status, 0);
        fprintf(times, "# written %lu dropped %lu%s\n", written, dropped,
                broken ? " ffmpeg-died" : "");
        fclose(times);
        fclose(blobs);
        fprintf(stderr, "record: %lu frames written, %lu dropped%s\n", written, dropped,
                broken ? ", ffmpeg died (see .ffmpeg.log)" : "");
        on = false;
    }
};

struct Blob {
    double x, y;      // intensity-weighted centre, pixels
    int area;         // pixels above threshold
    long sum;         // total (I - threshold), used only to rank
};

// One pass of 8-connected labelling over the thresholded image, accumulating
// the intensity-weighted centroid of each region as we go.
//
// Flood fill with an explicit stack rather than recursion: a saturated blob
// on a bright frame can be thousands of pixels and blowing the stack inside
// the acquisition loop would be a very confusing failure.
static void findBlobs(const unsigned char *img, int W, int H, int thr,
                      int minArea, int maxArea, size_t maxBlobs,
                      std::vector<Blob> &out, std::vector<int> &label,
                      std::vector<int> &stack) {
    out.clear();
    std::fill(label.begin(), label.end(), 0);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            const int i0 = y * W + x;
            if (label[i0] || img[i0] <= thr) continue;
            // new region
            stack.clear();
            stack.push_back(i0);
            label[i0] = 1;
            double sx = 0, sy = 0;
            long sw = 0;
            int area = 0;
            while (!stack.empty()) {
                const int i = stack.back();
                stack.pop_back();
                const int px = i % W, py = i / W;
                const long w = (long)img[i] - thr;
                sx += (double)px * (double)w;
                sy += (double)py * (double)w;
                sw += w;
                area++;
                for (int dy = -1; dy <= 1; dy++) {
                    const int ny = py + dy;
                    if (ny < 0 || ny >= H) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        const int nx = px + dx;
                        if (nx < 0 || nx >= W) continue;
                        const int j = ny * W + nx;
                        if (label[j] || img[j] <= thr) continue;
                        label[j] = 1;
                        stack.push_back(j);
                    }
                }
            }
            if (area < minArea || area > maxArea || sw <= 0) continue;
            Blob b;
            b.x = sx / (double)sw;
            b.y = sy / (double)sw;
            b.area = area;
            b.sum = sw;
            out.push_back(b);
        }
    }
    std::sort(out.begin(), out.end(),
              [](const Blob &a, const Blob &b) { return a.sum > b.sum; });
    if (out.size() > maxBlobs) out.resize(maxBlobs);
}

int main(int argc, char **argv) {
    double fps = 200.0, exposure = 300.0, gain = 0.0;
    int thr = 90, minArea = 4, maxArea = 4000;
    size_t maxBlobs = 24;
    bool probe = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](double d) { return (i + 1 < argc) ? atof(argv[++i]) : d; };
        if (a == "--fps") fps = next(fps);
        else if (a == "--exposure") exposure = next(exposure);
        else if (a == "--gain") gain = next(gain);
        else if (a == "--threshold") thr = (int)next(thr);
        else if (a == "--min-area") minArea = (int)next(minArea);
        else if (a == "--max-area") maxArea = (int)next(maxArea);
        else if (a == "--max-blobs") maxBlobs = (size_t)next((double)maxBlobs);
        else if (a == "--probe") probe = true;
        else {
            fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    SystemPtr system = System::GetInstance();
    CameraList cams = system->GetCameras();
    if (cams.GetSize() == 0) {
        fprintf(stderr, "ERROR: no Spinnaker cameras found\n");
        cams.Clear();
        system->ReleaseInstance();
        return 1;
    }
    CameraPtr cam = cams.GetByIndex(0);
    int ret = 0;
    try {
        cam->Init();
        fprintf(stderr, "camera: %s\n",
                cam->TLDevice.DeviceModelName.ToString().c_str());

        // Drop frames rather than queue them. A tracker wants the newest
        // frame; a stale one is worse than none, because it produces a
        // confident velocity estimate for where the puck used to be.
        INodeMap &sMap = cam->GetTLStreamNodeMap();
        CEnumerationPtr handling = sMap.GetNode("StreamBufferHandlingMode");
        if (IsWritable(handling)) handling->FromString("NewestOnly");

        cam->ExposureAuto.SetValue(ExposureAuto_Off);
        double elo = cam->ExposureTime.GetMin(), ehi = cam->ExposureTime.GetMax();
        double us = exposure < elo ? elo : (exposure > ehi ? ehi : exposure);
        cam->ExposureTime.SetValue(us);
        cam->GainAuto.SetValue(GainAuto_Off);
        cam->Gain.SetValue(gain);

        // Exposure caps the frame rate: you cannot run 200 Hz on a 6 ms
        // exposure. Set exposure FIRST, then ask for the rate, then report
        // what the camera actually accepted rather than what we asked for.
        CBooleanPtr en = cam->GetNodeMap().GetNode("AcquisitionFrameRateEnable");
        if (IsWritable(en)) en->SetValue(true);
        CFloatPtr rate = cam->GetNodeMap().GetNode("AcquisitionFrameRate");
        double rlo = 0, rhi = 0, rset = 0;
        if (IsWritable(rate)) {
            rlo = rate->GetMin();
            rhi = rate->GetMax();
            rset = fps < rlo ? rlo : (fps > rhi ? rhi : fps);
            rate->SetValue(rset);
        }
        fprintf(stderr, "exposure %.0f us, gain %.1f dB, rate %.1f Hz "
                        "(camera allows %.1f-%.1f)\n",
                us, gain, rset, rlo, rhi);

        cam->AcquisitionMode.SetValue(AcquisitionMode_Continuous);
        cam->BeginAcquisition();

        struct sigaction sa = {};
        sa.sa_handler = onStop;
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGTERM, &sa, NULL);

        std::vector<unsigned char> buf;
        std::vector<Blob> blobs;
        std::vector<int> label, stack;
        int W = 0, H = 0;
        unsigned long seq = 0, incomplete = 0;
        uint64_t t0 = 0, tlast = 0;
        double worstMs = 0;

        const char *recBase = getenv("BLOBTRACK_RECORD");
        const char *recEveryS = getenv("BLOBTRACK_RECORD_EVERY");
        const int recEvery = recEveryS && atoi(recEveryS) > 0 ? atoi(recEveryS) : 2;
        Recorder rec;

        const unsigned long probeFrames = 400;
        while (!g_stop) {
            ImagePtr img;
            try {
                img = cam->GetNextImage(1000);
            } catch (Spinnaker::Exception &) {
                continue;
            }
            if (img->IsIncomplete()) { incomplete++; img->Release(); continue; }

            if (W == 0) {
                W = (int)img->GetWidth();
                H = (int)img->GetHeight();
                buf.resize((size_t)W * H);
                label.resize((size_t)W * H);
                stack.reserve(8192);
                fprintf(stderr, "frame %dx%d\n", W, H);
                if (!probe) { printf("# %d %d\n", W, H); fflush(stdout); }
                if (recBase && *recBase)
                    rec.start(recBase, W, H, (rset > 0 ? rset : fps) / recEvery);
            }
            const unsigned char *src = (const unsigned char *)img->GetData();
            const size_t stride = img->GetStride();
            for (int y = 0; y < H; y++)
                memcpy(&buf[(size_t)y * W], src + (size_t)y * stride, W);
            const uint64_t ts = img->GetTimeStamp();
            img->Release();

            const uint64_t tick0 = ts;
            findBlobs(buf.data(), W, H, thr, minArea, maxArea, maxBlobs,
                      blobs, label, stack);

            if (t0 == 0) t0 = ts;
            if (tlast) {
                const double dtms = (double)(ts - tlast) / 1e6;
                if (dtms > worstMs) worstMs = dtms;
            }
            tlast = ts;
            (void)tick0;

            if (rec.on) {
                const unsigned long long tu = (unsigned long long)((ts - t0) / 1000);
                if (seq % (unsigned long)recEvery == 0) rec.push(buf.data(), seq, tu);
                fprintf(rec.blobs, "F %lu %llu %zu", seq, tu, blobs.size());
                for (size_t i = 0; i < blobs.size(); i++)
                    fprintf(rec.blobs, " %.2f %.2f %d", blobs[i].x, blobs[i].y, blobs[i].area);
                fputc('\n', rec.blobs);
            }

            if (!probe) {
                printf("F %lu %llu %zu", seq,
                       (unsigned long long)((ts - t0) / 1000), blobs.size());
                for (size_t i = 0; i < blobs.size(); i++)
                    printf(" %.2f %.2f %d", blobs[i].x, blobs[i].y, blobs[i].area);
                printf("\n");
                fflush(stdout);
            }
            seq++;
            if (probe && seq >= probeFrames) break;
        }

        if (probe) {
            const double secs = (double)(tlast - t0) / 1e9;
            fprintf(stderr,
                    "\nPROBE: %lu frames in %.3f s = %.1f Hz "
                    "(worst gap %.2f ms, %lu incomplete)\n",
                    seq, secs, secs > 0 ? (seq - 1) / secs : 0.0,
                    worstMs, incomplete);
            fprintf(stderr, "last frame: %zu blobs\n", blobs.size());
            for (size_t i = 0; i < blobs.size() && i < 20; i++)
                fprintf(stderr, "   (%7.2f, %7.2f) area %d\n",
                        blobs[i].x, blobs[i].y, blobs[i].area);
        }

        rec.stop();
        cam->EndAcquisition();
        cam->DeInit();
    } catch (Spinnaker::Exception &e) {
        fprintf(stderr, "Spinnaker error: %s\n", e.what());
        ret = 1;
    }
    cam = nullptr;
    cams.Clear();
    system->ReleaseInstance();
    return ret;
}
