#pragma once

#include <stdint.h>

// ============================================================================
// Per-cable length TRIM (2026-12-06)
//
// A signed offset, in step counts, added to one motor's IK target on top of
// the shared cart position. It changes one cable's length while the others
// hold, which the cart position alone can never do: four lengths, three
// degrees of freedom, so one direction of cable-length change (the one that
// only changes tension) is out of reach of CMD.
//
// What it is for: the TENSIONED calibration sweep (ai/airhockey/
// tension_sweep.py) holds the mallet at a grid point, winds in whichever
// cable is slack and pays out whichever pulls too hard, reading the drives'
// current in between, and records how far each cable had to move. Later, a
// controller that keeps the lightly loaded cable taut everywhere would use
// the same mechanism.
//
// Counts follow the step-count convention of the status line: POSITIVE =
// cable LONGER. The trim is part of motorCounts_, so the counts the status
// line reports are what each motor actually did, trims included.
//
// Arduino-free so fw/test can exercise it on the host.
// ============================================================================

constexpr int NUM_TRIM_MOTORS = 4;

// Largest trim either way: 40 counts = 15 mm of cable. Far beyond any
// geometry error worth correcting; small enough that a bad host cannot wind
// a cable off its spool.
constexpr int32_t TRIM_MAX_COUNTS = 40;

// How fast a trim is applied. A trim is a step change in ONE cable's length,
// so applying it at the step rate (one count per 20 us tick) would yank the
// mallet; 4 mm/s is slower than the take-up's 10 mm/s.
constexpr float TRIM_SPEED_MM_S = 4.0f;

struct CableTrim {
  int32_t target[NUM_TRIM_MOTORS];
  int32_t current[NUM_TRIM_MOTORS];
  bool pending[NUM_TRIM_MOTORS];   // owes one count, waiting for its motor
  uint32_t phase;

  void reset() {
    for (int m = 0; m < NUM_TRIM_MOTORS; m++) {
      target[m] = 0;
      current[m] = 0;
      pending[m] = false;
    }
    phase = 0;
  }

  static int32_t clampCounts(int32_t c) {
    if (c > TRIM_MAX_COUNTS) return TRIM_MAX_COUNTS;
    if (c < -TRIM_MAX_COUNTS) return -TRIM_MAX_COUNTS;
    return c;
  }

  void setTarget(const int32_t counts[NUM_TRIM_MOTORS]) {
    for (int m = 0; m < NUM_TRIM_MOTORS; m++) target[m] = clampCounts(counts[m]);
  }

  bool settled() const {
    for (int m = 0; m < NUM_TRIM_MOTORS; m++)
      if (current[m] != target[m]) return false;
    return true;
  }

  // Once per tick, before the step pass. `interval` is ticks per count (the
  // trim speed). `owed[m]` is what motor m is owed THIS tick with today's
  // trim: IK + current - counts.
  //
  // A due count is taken only while its motor is caught up (owed == 0), so
  // the motor is never owed more than the one step a tick can emit -- the
  // property the whole step generator rests on (fw/test checks it). A motor
  // that is moving defers its count to the first tick it is caught up; at
  // the speeds the cart can reach that is within a couple of ticks.
  void advance(uint32_t interval, const int32_t owed[NUM_TRIM_MOTORS]) {
    if (++phase >= interval) {
      phase = 0;
      for (int m = 0; m < NUM_TRIM_MOTORS; m++)
        if (current[m] != target[m]) pending[m] = true;
    }
    for (int m = 0; m < NUM_TRIM_MOTORS; m++) {
      if (!pending[m] || owed[m] != 0) continue;
      if (current[m] < target[m]) current[m]++;
      else if (current[m] > target[m]) current[m]--;
      pending[m] = false;
    }
  }
};

// Ticks per count at TRIM_SPEED_MM_S.
inline uint32_t trimIntervalTicks(uint32_t tickRateHz, float countsPerMm) {
  const float perS = TRIM_SPEED_MM_S * countsPerMm;
  const uint32_t ticks = (uint32_t)((float)tickRateHz / perS);
  return ticks < 1 ? 1 : ticks;
}
