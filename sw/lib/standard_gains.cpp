#include "standard_gains.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

#include "pubSysCls.h"

const char *const STANDARD_GAIN_NAMES[STANDARD_GAIN_COUNT] = {"KV", "KP", "KI", "KFA"};
const int STANDARD_GAIN_PARAMS[STANDARD_GAIN_COUNT] = {
    CPM_P_DRV_KV, CPM_P_DRV_KP, CPM_P_DRV_KI, CPM_P_DRV_KFA};

static bool numberAfter(const std::string &line, const std::string &key, double &out) {
  const std::size_t at = line.find("\"" + key + "\": ");
  if (at == std::string::npos) return false;
  out = strtod(line.c_str() + at + key.size() + 4, nullptr);
  return true;
}

bool loadGainSet(const std::string &dir, GainSet &set) {
  std::ifstream in(dir + "/gains.json");
  std::string line;
  bool seen[4] = {false, false, false, false};
  while (std::getline(in, line)) {
    double node_d, serial;
    if (!numberAfter(line, "node", node_d) || !numberAfter(line, "serial", serial)) continue;
    const int node = static_cast<int>(node_d);
    if (node < 0 || node > 3) return false;
    set.serial[node] = serial;
    for (int g = 0; g < STANDARD_GAIN_COUNT; g++)
      if (!numberAfter(line, STANDARD_GAIN_NAMES[g], set.value[node][g])) return false;
    seen[node] = true;
  }
  return seen[0] && seen[1] && seen[2] && seen[3];
}

int applyGainSet(const GainDrives &drives, const GainSet &set, std::string &report) {
  char text[200];
  report.clear();
  double now[4][STANDARD_GAIN_COUNT];
  // Look at everything before changing anything.
  for (unsigned node = 0; node < 4; node++) {
    double serial = 0;
    if (!drives.serial(node, serial) || serial != set.serial[node]) {
      snprintf(text, sizeof(text), "motor %u has serial %.0f, the standard gains were saved from %.0f",
               node, serial, set.serial[node]);
      report = text;
      return -1;
    }
    for (int g = 0; g < STANDARD_GAIN_COUNT; g++)
      if (!drives.read(node, STANDARD_GAIN_PARAMS[g], now[node][g])) {
        snprintf(text, sizeof(text), "motor %u %s could not be read", node, STANDARD_GAIN_NAMES[g]);
        report = text;
        return -1;
      }
  }
  int written = 0;
  for (unsigned node = 0; node < 4; node++)
    for (int g = 0; g < STANDARD_GAIN_COUNT; g++) {
      const double want = set.value[node][g];
      if (std::fabs(now[node][g] - want) <= 0.5) continue;
      double back = 0;
      const bool ok = drives.write(node, STANDARD_GAIN_PARAMS[g], want) &&
                      drives.read(node, STANDARD_GAIN_PARAMS[g], back) &&
                      std::fabs(back - want) <= 0.5;
      snprintf(text, sizeof(text), "%smotor %u %s was %.0f, %s %.0f", report.empty() ? "" : "\n",
               node, STANDARD_GAIN_NAMES[g], now[node][g], ok ? "set to" : "could NOT be set to", want);
      report += text;
      if (!ok) return -1;
      written++;
    }
  if (!written) report = "all four drives already hold them";
  return written;
}
