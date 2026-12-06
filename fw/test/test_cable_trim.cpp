// Host test for the per-cable length trim (fw/include/cable_trim.h).
//
// Build/run:  make -C fw/test
//
// Drives the trim through the same per-tick sequence as CDPR::tick() -- IK of
// the cart plus the trim, minus the counts, then the trim's advance, then at
// most one step -- with the real motion profile moving the cart, and checks:
// the trim gets where it was sent at its stated speed, it never moves more
// than one count per interval, and no motor is ever owed more than the one
// step a tick can emit, even with a trim slewing during a full-speed move.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "cable_trim.h"
#include "cdpr_geometry.h"
#include "motion_profile.h"
#include "motor_hardware.h"

static const int COUNTS_PER_REV = MotorHardware::STEP_INPUT_COUNTS_PER_REV;
static const float COUNTS_PER_MM = (float)COUNTS_PER_REV / SPOOL_CIRCUMFERENCE_MM;
static const uint32_t TICK_RATE_HZ = 50000;
static const float DT = 1.0f / TICK_RATE_HZ;

static int g_failures = 0;

static void check(bool ok, const char *what) {
  if (!ok) {
    printf("  FAIL: %s\n", what);
    g_failures++;
  }
}

struct Rig {
  float x, y, vx, vy, ax, ay;
  float ref[NUM_MOTORS];
  int32_t counts[NUM_MOTORS];
  CableTrim trim;
  uint32_t interval;
  int maxOwed;

  void begin(float x0, float y0) {
    x = x0; y = y0; vx = vy = ax = ay = 0.0f;
    for (int i = 0; i < NUM_MOTORS; i++) {
      ref[i] = cableLength(i, x0, y0, MALLET_THETA_RAD);
      counts[i] = 0;
    }
    trim.reset();
    interval = trimIntervalTicks(TICK_RATE_HZ, COUNTS_PER_MM);
    maxOwed = 0;
  }

  int32_t ik(int i) const {
    return (int32_t)lroundf((cableLength(i, x, y, MALLET_THETA_RAD) - ref[i]) * COUNTS_PER_MM);
  }

  // CDPR::tick(), less the pins.
  void tick(float tx, float ty, float vMax, float aMax) {
    motionProfileAdvanceBounded(x, y, vx, vy, ax, ay, tx, ty, vMax, aMax,
                                MOTION_ACCEL_RAMP_S, DT, WS_MIN_X, WS_MAX_X,
                                WS_MIN_Y, WS_MAX_Y);
    int32_t err[NUM_MOTORS], before[NUM_MOTORS];
    for (int i = 0; i < NUM_MOTORS; i++) {
      err[i] = ik(i) + trim.current[i] - counts[i];
      before[i] = trim.current[i];
    }
    trim.advance(interval, err);
    for (int i = 0; i < NUM_MOTORS; i++) {
      err[i] += trim.current[i] - before[i];
      const int a = abs((int)err[i]);
      if (a > maxOwed) maxOwed = a;
      if (err[i] != 0) counts[i] += err[i] > 0 ? 1 : -1;
    }
  }
};

int main() {
  const float cx = 0.5f * (WS_MIN_X + WS_MAX_X), cy = 0.5f * (WS_MIN_Y + WS_MAX_Y);
  static Rig rig;

  // ── 1. At rest: reaches the target at the stated speed, a count at a time ──
  {
    rig.begin(cx, cy);
    const int32_t want[NUM_MOTORS] = {-12, 7, 0, 25};
    rig.trim.setTarget(want);
    long ticks = 0, settledAt = -1;
    int32_t last[NUM_MOTORS] = {0, 0, 0, 0};
    long lastChange[NUM_MOTORS] = {0, 0, 0, 0};
    bool tooFast = false;
    for (; ticks < 2 * TICK_RATE_HZ * 4; ticks++) {
      rig.tick(cx, cy, 500.0f, 4000.0f);
      for (int i = 0; i < NUM_MOTORS; i++) {
        if (rig.trim.current[i] != last[i]) {
          if (abs(rig.trim.current[i] - last[i]) != 1) tooFast = true;
          if (lastChange[i] && ticks - lastChange[i] < (long)rig.interval) tooFast = true;
          lastChange[i] = ticks;
          last[i] = rig.trim.current[i];
        }
      }
      if (settledAt < 0 && rig.trim.settled()) settledAt = ticks;
    }
    check(rig.trim.settled(), "trim did not reach its target at rest");
    check(!tooFast, "trim moved more than one count per interval");
    const float expectS = 25.0f / (TRIM_SPEED_MM_S * COUNTS_PER_MM);
    const float tookS = settledAt * DT;
    printf("  at rest: 25 counts in %.2f s (expected %.2f s at %.1f mm/s)\n",
           tookS, expectS, TRIM_SPEED_MM_S);
    check(fabsf(tookS - expectS) < 0.05f * expectS + 0.01f, "trim speed is not TRIM_SPEED_MM_S");
    bool countsMatch = true;
    for (int i = 0; i < NUM_MOTORS; i++)
      if (rig.counts[i] != rig.ik(i) + want[i]) countsMatch = false;
    check(countsMatch, "motor counts are not IK + trim once settled");
    check(rig.maxOwed <= 1, "a motor was owed more than one step at rest");
  }

  // ── 2. Clamped to +-TRIM_MAX_COUNTS ──
  {
    rig.begin(cx, cy);
    const int32_t wild[NUM_MOTORS] = {1000, -1000, 41, -41};
    rig.trim.setTarget(wild);
    check(rig.trim.target[0] == TRIM_MAX_COUNTS && rig.trim.target[1] == -TRIM_MAX_COUNTS &&
          rig.trim.target[2] == TRIM_MAX_COUNTS && rig.trim.target[3] == -TRIM_MAX_COUNTS,
          "trim target not clamped");
  }

  // ── 3. Slewing during full-speed moves: never owed more than one step ──
  {
    rig.begin(cx, cy);
    const int32_t a[NUM_MOTORS] = {20, -20, 20, -20};
    const int32_t b[NUM_MOTORS] = {-15, 15, -15, 15};
    rig.trim.setTarget(a);
    const float targets[][2] = {{WS_MAX_X - 30, WS_MAX_Y - 30}, {WS_MIN_X + 30, WS_MIN_Y + 30},
                                {WS_MAX_X - 30, WS_MIN_Y + 30}, {cx, cy}};
    long tick = 0;
    for (int k = 0; k < 4; k++) {
      if (k == 2) rig.trim.setTarget(b);            // reverse mid-run
      for (long t = 0; t < TICK_RATE_HZ / 2; t++, tick++)
        rig.tick(targets[k][0], targets[k][1], 12000.0f, 120000.0f);
    }
    for (long t = 0; t < 4 * TICK_RATE_HZ; t++) rig.tick(cx, cy, 12000.0f, 120000.0f);
    printf("  full-speed moves with trims slewing: worst owed %d step(s)\n", rig.maxOwed);
    check(rig.maxOwed <= 1, "MOTORS WOULD DESYNC: owed more than one step with a trim slewing");
    check(rig.trim.settled(), "trim did not settle after the moves");
    bool countsMatch = true;
    for (int i = 0; i < NUM_MOTORS; i++)
      if (rig.counts[i] != rig.ik(i) + b[i]) countsMatch = false;
    check(countsMatch, "motor counts are not IK + trim after the moves");
  }

  // ── 4. Back to zero leaves the motors on the plain IK ──
  {
    const int32_t zero[NUM_MOTORS] = {0, 0, 0, 0};
    rig.trim.setTarget(zero);
    for (long t = 0; t < 4 * TICK_RATE_HZ; t++) rig.tick(cx, cy, 500.0f, 4000.0f);
    bool onIk = true;
    for (int i = 0; i < NUM_MOTORS; i++)
      if (rig.counts[i] != rig.ik(i)) onIk = false;
    check(onIk && rig.trim.settled(), "clearing the trim did not return to the IK");
  }

  if (g_failures) {
    printf("%d CHECK(S) FAILED\n", g_failures);
    return 1;
  }
  printf("Cable trim: all checks passed.\n");
  return 0;
}
