#!/bin/bash
# Turn it on and it plays: the master, the camera and the policy, in one
# command, from the REPO ROOT.
#
#   bash ai/bin/play.sh --tension 1.5                      # the latest neural model, full strength
#   bash ai/bin/play.sh --difficulty easy --tension 1.5    # max | hard | medium | easy | beginner
#   bash ai/bin/play.sh --policy neural:v4.0.0 --tension 1.5
#   bash ai/bin/play.sh --policy tdmpc2:latest --gentle    # FIRST RUN OF ANY NEW CHECKPOINT
#   bash ai/bin/play.sh --dry                              # camera + policy, commands nothing
#
# Neural models are named v<major>.<study>.<model>; `python3 -m airhockey.models`
# (PYTHONPATH=ai) lists them, which one is `latest` and what each difficulty
# mode runs (ai/models.json, ai/MODELS.md). A difficulty mode is a model plus
# an acceleration limit.
#
# This script's own flags: --policy <spec> (default neural:latest),
# --difficulty <mode>, --dry, --use-running-master (do not start or stop
# cdpr_master; use the one already listening),
# --tension <mm> (cdpr_master's startup pretension; default 0 = slack, which
# is what the tracking test validated), --film (also save what the overhead
# camera sees while it tracks: 100 fps video plus the blobs of every frame, as
# play_<stamp>.mov/.times/.blobs in $FILM_DIR, default
# /mnt/x/videos/airhockey/camera-feed; see vision/bin/blobtrack.cpp).
# Everything else goes to
# ai/bin/run_policy.py, whose defaults reproduce training (6 planner
# iterations, the run's horizon, shot requests drawn per possession, the sim
# body's caps, 50 Hz); it prints a sim/real alignment block and marks every
# DEVIATION before the first live command.
#
# What happens, in order: build anything missing; start sw/build/cdpr_master
# (which must run ALONE -- it opens the SC-Hub USB port; stop `activate` and
# the web UI's hardware mode first); wait for its TCP port; run the policy
# with --live, which takes up cable slack (cdpr_master's TAKEUP; --no-takeup
# skips it), measures the paddle with the camera, ENABLEs the drives and
# starts the loop. The web UI's Start AI button runs this same script. Ctrl-C brakes the paddle in place, then the
# master is stopped, which de-energizes the drives.
#
# Logs: logs/run_policy/<stamp>.log (everything printed) and
# <stamp>.ticks.csv (what the policy saw and did, per tick); the master's
# own logs/cdpr_master.log is copied to a stamped name on exit.
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=ai PYTHONUNBUFFERED=1

POLICY=neural:latest
DIFFICULTY=""
MASTER_ARGS=()
LIVE=1
ARGS=()
CPUS=""
RT=1
OWN_MASTER=1
FILM=0
while [ $# -gt 0 ]; do
    case "$1" in
        --dry) LIVE=0; shift ;;
        --policy) POLICY=$2; shift 2 ;;
        --policy=*) POLICY=${1#--policy=}; shift ;;
        --difficulty) DIFFICULTY=$2; shift 2 ;;
        --difficulty=*) DIFFICULTY=${1#--difficulty=}; shift ;;
        --tension) MASTER_ARGS+=(--tension "$2"); shift 2 ;;
        --tension=*) MASTER_ARGS+=(--tension "${1#--tension=}"); shift ;;
        --load-hz) MASTER_ARGS+=(--load-hz "$2"); shift 2 ;;
        --load-hz=*) MASTER_ARGS+=(--load-hz "${1#--load-hz=}"); shift ;;
        --cpus) CPUS=$2; shift 2 ;;
        --cpus=*) CPUS=${1#--cpus=}; shift ;;
        --no-realtime) RT=0; shift ;;
        --use-running-master) OWN_MASTER=0; shift ;;
        --film) FILM=1; shift ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
if [ "$FILM" = 1 ]; then
    FILM_DIR=${FILM_DIR:-/mnt/x/videos/airhockey/camera-feed}
    mkdir -p "$FILM_DIR" || exit 1
    export BLOBTRACK_RECORD="$FILM_DIR/play_$(date +%Y%m%d_%H%M%S)"
    echo "filming the overhead camera to $BLOBTRACK_RECORD.mov"
fi
# A difficulty mode names its model and accel limit in ai/models.json; the
# limit goes to run_policy as --accel (mm/s^2), ahead of anything typed.
if [ -n "$DIFFICULTY" ]; then
    MODE=$(python3 -m airhockey.models difficulty "$DIFFICULTY") || exit 1
    POLICY=neural:${MODE% *}
    ARGS=(--accel "$(python3 -c "print(round(${MODE#* } * 1000))")" "${ARGS[@]}")
    echo "difficulty $DIFFICULTY: $POLICY at ${MODE#* } m/s^2"
fi
# Scheduling: the master, the runner and the camera tracker it spawns run at
# realtime priority (SCHED_FIFO 40) when the account is allowed to ask for it,
# so other jobs on this machine cannot make a policy tick wait in line. No
# core is reserved: everything else keeps all cores and is only preempted
# while the table has work. --cpus <list> also pins them (e.g. 14,15,30,31);
# --no-realtime turns the priority off. Needs a one-time, root-owned
#   /etc/security/limits.d/99-airhockey.conf:  <user>  -  rtprio  50
# and a fresh login; without it this prints a warning and runs as before.
SCHED=()
if [ "$RT" = 1 ]; then
    if chrt -f 40 true 2>/dev/null; then
        SCHED+=(chrt -f 40)
    else
        echo "WARNING: realtime priority not permitted (ulimit -r is $(ulimit -r)); other jobs on"
        echo "         this machine can delay the policy loop. See the note in ai/bin/play.sh."
    fi
fi
if [ -n "$CPUS" ]; then
    taskset -c "$CPUS" true || { echo "bad --cpus list: $CPUS"; exit 1; }
    SCHED+=(taskset -c "$CPUS")
fi
[ ${#SCHED[@]} -gt 0 ] && echo "scheduling: ${SCHED[*]}"

# Caps: run_policy reads the selected checkpoint's training limits from run.json
# (12000 mm/s, 60000 mm/s^2 for 3.12; legacy runs fall back to 40000 mm/s^2)
# so the table runs what the policy trained on; --gentle or --speed/--accel
# override (and are reported as deviations), --governor trims when the
# paddle falls behind.

# Fail incompatible neural checkpoints/options before starting the hardware master.
# --check-policy is entirely offline, including when used through this launcher.
for arg in "${ARGS[@]}"; do
    if [ "$arg" = --check-policy ]; then
        exec python3 ai/bin/run_policy.py --policy "$POLICY" "${ARGS[@]}"
    fi
done
if [[ "$POLICY" == neural:* ]]; then
    python3 ai/bin/run_policy.py --check-policy --policy "$POLICY" "${ARGS[@]}" || exit 1
fi

[ -x vision/build/blobtrack ] || make -C vision
if [ "$LIVE" = 1 ]; then
    # Rebuild when sources change, even if an older binary already exists.
    make -C sw build/cdpr_master || exit 1
fi

MASTER_PID=""
cleanup() {
    if [ -n "$MASTER_PID" ] && kill -0 "$MASTER_PID" 2>/dev/null; then
        echo "stopping cdpr_master (drives de-energize)..."
        kill -INT "$MASTER_PID" 2>/dev/null
        for _ in $(seq 1 50); do kill -0 "$MASTER_PID" 2>/dev/null || break; sleep 0.1; done
        kill -0 "$MASTER_PID" 2>/dev/null && kill -INT "$MASTER_PID" 2>/dev/null
        wait "$MASTER_PID" 2>/dev/null
    fi
    if [ -f logs/cdpr_master.log ]; then
        cp logs/cdpr_master.log "logs/cdpr_master-$(date +%Y%m%d-%H%M%S).log"
    fi
}
trap cleanup EXIT

if [ "$LIVE" = 1 ] && [ "$OWN_MASTER" = 0 ]; then
    # --use-running-master: a cdpr_master someone already started (the web
    # UI's Start AI passes this when one is listening). It keeps its own
    # --tension unless told otherwise (PRETENSION), and is left running.
    echo "using the cdpr_master already running on 8421"
    "${SCHED[@]}" python3 ai/bin/run_policy.py --live --opponent --policy "$POLICY" "${ARGS[@]}"
elif [ "$LIVE" = 1 ]; then
    if python3 - <<'PY' 2>/dev/null
import socket, sys
s = socket.socket(); s.settimeout(0.3)
sys.exit(0 if s.connect_ex(("127.0.0.1", 8421)) == 0 else 1)
PY
    then
        echo "something already listens on 8421 -- a cdpr_master (or the web UI's"
        echo "hardware mode) is running. Stop it, or pass --use-running-master."
        exit 1
    fi
    echo "starting cdpr_master ${MASTER_ARGS[*]:-}..."
    # The master writes logs/cdpr_master.log itself (overwritten per run);
    # cleanup() keeps a stamped copy next to the runner's session log.
    mkdir -p logs
    # Keep terminal Ctrl-C with the runner. It must brake and close first;
    # cleanup then sends the master's FIRST signal to de-energize normally.
    # Previously both received Ctrl-C, and cleanup's second SIGINT could force
    # the master out halfway through disabling the drives.
    setsid "${SCHED[@]}" sw/build/cdpr_master "${MASTER_ARGS[@]}" > /dev/null &
    MASTER_PID=$!
    for _ in $(seq 1 100); do
        python3 - <<'PY' 2>/dev/null && break
import socket, sys
s = socket.socket(); s.settimeout(0.3)
sys.exit(0 if s.connect_ex(("127.0.0.1", 8421)) == 0 else 1)
PY
        kill -0 "$MASTER_PID" 2>/dev/null || { echo "cdpr_master exited"; exit 1; }
        sleep 0.2
    done
    # The runner takes over the port and Ctrl-C from here.
    "${SCHED[@]}" python3 ai/bin/run_policy.py --live --opponent --policy "$POLICY" "${ARGS[@]}"
else
    "${SCHED[@]}" python3 ai/bin/run_policy.py --opponent --policy "$POLICY" "${ARGS[@]}"
fi
