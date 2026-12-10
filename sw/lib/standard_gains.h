#pragma once

#include <functional>
#include <string>

// The STANDARD DRIVE GAINS: the tuning every drive must hold before it is
// energized.
//
// WHY: twice (found 2026-12-06 and 2026-12-09) the drives were back at their
// original auto-tune days after `drive_gains` had written and read back a
// reduced integral gain. The original tune rings at 18-21 Hz near the goal,
// so the table played whole sessions shaking with nobody having changed
// anything. What resets them is not established (the SDK calls these
// parameters non-volatile). So the motor controller no longer trusts the
// drives to remember: it compares them with a saved set when it starts and
// before every enable, and rewrites what differs.
//
// The set is the gains.json of a `drive_gains` backup directory. Only KV, KP,
// KI and KFA are compared or written, as in that tool.

const int STANDARD_GAIN_COUNT = 4;
extern const char *const STANDARD_GAIN_NAMES[STANDARD_GAIN_COUNT];
extern const int STANDARD_GAIN_PARAMS[STANDARD_GAIN_COUNT];

struct GainSet {
  double serial[4];
  double value[4][STANDARD_GAIN_COUNT];
};

// Reads <dir>/gains.json. False unless all four nodes and all gains are there.
bool loadGainSet(const std::string &dir, GainSet &set);

// The drive, as far as this needs it (so the logic runs without hardware).
struct GainDrives {
  std::function<bool(unsigned node, double &serial)> serial;
  std::function<bool(unsigned node, int param, double &value)> read;
  std::function<bool(unsigned node, int param, double value)> write;
};

// Make the drives hold `set`. Returns the number of values rewritten (0 when
// they already matched), or -1 with nothing further written when a drive is
// not the one the set was saved from, cannot be read, or does not hold a
// value after it was written. `report` says what happened in one or more
// lines. Call only with the drives de-energized.
int applyGainSet(const GainDrives &drives, const GainSet &set, std::string &report);
