// The Robot tab's two actions on the real table: "Start AI" and "Take up
// cable slack". Both are done by the server (airhockey/robot_session.py);
// this file asks and shows what the server reports. No confirmation dialogs
// (removed at the user's request, 2026-11-18): a press is the decision.
//
// Loaded after app.js and shares its globals: ws, mode, hardwareOn,
// hardwareModeListeners, startupTension.
(() => {
    const $ = (id) => document.getElementById(id);
    const aiButton = $("btn-ai");
    const takeupButton = $("btn-takeup");
    const level = $("ai-difficulty");
    const shotMode = $("ai-shot-mode");
    const film = $("ai-film");
    let status = null;
    let busy = false;           // a request of ours is in flight
    let levelsKey = "";
    let lastPhase = "idle";

    try {
        const savedShot = localStorage.getItem("airhockey.shotMode");
        if (savedShot && [...shotMode.options].some((o) => o.value === savedShot)) {
            shotMode.value = savedShot;
        }
    } catch (_) { /* private mode */ }

    const LEVEL_NOTES = {
        max: "Full strength.",
        hard: "The full-strength model with its acceleration clipped.",
        medium: "A model trained to play at this acceleration.",
        easy: "A model trained to play at this acceleration.",
        beginner: "A model trained to play at this acceleration.",
    };

    function elapsed(since) {
        const s = Math.max(0, Math.round(Date.now() / 1000 - since));
        return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    }

    function fillLevels(modes) {
        const key = JSON.stringify(modes);
        if (key === levelsKey) return;
        levelsKey = key;
        let saved = null;
        try { saved = localStorage.getItem("airhockey.aiLevel"); } catch (_) { /* private mode */ }
        const current = level.value || saved || "max";
        level.innerHTML = "";
        const levels = modes.filter((m) => m.kind !== "version");
        const versions = modes.filter((m) => m.kind === "version");
        const addGroup = (label, items, format) => {
            if (!items.length) return;
            const group = document.createElement("optgroup");
            group.label = label;
            for (const m of items) {
                const o = document.createElement("option");
                o.value = m.mode;
                o.textContent = format(m);
                group.appendChild(o);
            }
            level.appendChild(group);
        };
        addGroup("Difficulty levels", levels, (m) => `${m.mode} — ${m.model}, up to ${m.accel} m/s²`);
        addGroup("By version (recent)", versions,
            (m) => `${m.model}${m.date ? ` (${m.date})` : ""} — up to ${m.accel} m/s²`);
        level.value = current;
        if (level.value !== current && modes.length) level.value = modes[0].mode;
        showLevelNote();
    }

    function showLevelNote() {
        const m = (status?.modes || []).find((x) => x.mode === level.value);
        if (!m) { $("ai-mode-note").textContent = ""; return; }
        const best = m.default_shot_mode || (m.free_request_share > 0 ? "auto" : "mix");
        const bestOpt = shotMode.querySelector('option[value="best"]');
        if (bestOpt) bestOpt.textContent = `best (${best})`;
        const clipped = m.accel < m.trained_accel
            ? ` Model ${m.model} trained at ${m.trained_accel} m/s² and is limited to ${m.accel} here.` : "";
        const chosen = shotMode.value === "best" ? best : shotMode.value;
        const shotWarn = (chosen === "auto" || chosen === "free") && !(m.free_request_share > 0)
            ? ` Note: ${m.model} was not trained with free requests, so '${chosen}' is out of distribution (prefer 'best' / 'mix').` : "";
        const suffix = m.kind === "version"
            ? " Registered in ai/models.json."
            : " Levels are defined in ai/models.json.";
        // A level may carry its own description in ai/models.json ("note").
        $("ai-mode-note").textContent =
            `${m.note || LEVEL_NOTES[m.mode] || ""}${clipped}${shotWarn}${suffix}`.trim();
    }
    level.addEventListener("change", () => {
        try { localStorage.setItem("airhockey.aiLevel", level.value); } catch (_) { /* private mode */ }
        showLevelNote();
    });
    shotMode.addEventListener("change", () => {
        try { localStorage.setItem("airhockey.shotMode", shotMode.value); } catch (_) { /* private mode */ }
        showLevelNote();
    });

    function render() {
        if (!status) return;
        fillLevels(status.modes || []);
        const ai = status.ai || { state: "idle" };
        const takeup = status.takeup || { state: "idle" };
        const aiLive = ai.state === "running" || ai.state === "stopping";

        aiButton.textContent = ai.state === "running" ? "Stop AI"
            : ai.state === "stopping" ? "Stopping… (press again to insist)" : "Start AI";
        aiButton.classList.toggle("active", aiLive);
        aiButton.disabled = busy || takeup.state === "running";
        level.disabled = aiLive;
        shotMode.disabled = aiLive;
        film.disabled = aiLive;
        if (aiLive) film.checked = !!ai.film;

        const aiLabel = ai.difficulty === ai.model ? ai.model : `${ai.difficulty} (${ai.model})`;
        const shotText = ai.shot_mode ? `, shots: ${ai.shot_mode}` : "";
        let text;
        if (ai.state === "running") {
            text = `Running ${aiLabel}, up to ${ai.accel} m/s²${shotText} for ${elapsed(ai.started)}. ` +
                (ai.film ? "Filming the overhead camera. " : "") +
                "Stop brakes the mallet, returns it to the centre and switches the drives off.";
        } else if (ai.state === "stopping") {
            text = "Stopping: braking, returning to the centre, then switching the drives off…";
        } else if (ai.state === "exited") {
            const how = ai.exit_code === 0 ? "ended normally"
                : ai.exit_code === null || ai.exit_code === undefined ? "ended" : `ended with an error (exit code ${ai.exit_code})`;
            text = `Last session (${aiLabel}${shotText}) ${how}. The drives are off.` +
                (ai.film ? " The overhead film is in /mnt/x/videos/airhockey/camera-feed." : "");
        } else {
            text = "Not running.";
        }
        $("ai-status").textContent = text;
        $("ai-status").classList.toggle("bad", ai.state === "exited" && !!ai.exit_code);

        const log = $("ai-log");
        const lines = (status.log || []).join("\n");
        if (log.textContent !== lines) {
            const pinned = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
            log.textContent = lines;
            if (pinned) log.scrollTop = log.scrollHeight;
        }
        $("ai-log-wrap").classList.toggle("hidden", !lines);
        // Unfold the output when a session starts (the start-up steps are
        // worth watching) and when one fails (it is the only account of why);
        // after that it stays however you left it.
        const phase = ai.state === "exited" && ai.exit_code ? "failed" : aiLive ? "live" : "idle";
        if (phase !== lastPhase && phase !== "idle") $("ai-log-wrap").open = true;
        lastPhase = phase;

        renderMaster(aiLive, takeup.state === "running");
        takeupButton.textContent = takeup.state === "running" ? "Stop taking up slack" : "Take up cable slack";
        takeupButton.classList.toggle("active", takeup.state === "running");
        takeupButton.disabled = busy || aiLive;
        const t = $("takeup-status");
        t.classList.toggle("bad", takeup.state === "error");
        if (takeup.state === "running" && takeup.phase === "starting cdpr_master") {
            t.textContent = "Starting the motor controller…";
        } else if (takeup.state === "running") {
            t.textContent = `Winding in slack for ${elapsed(takeup.started)}… The spools turn slowly; each stops when its cable is taut.`;
        } else if (takeup.state === "done") {
            const mm = takeup.result.wound_mm.map((v) => v.toFixed(1)).join(" / ");
            t.textContent = `Cables taut. Wound in ${mm} mm (motors 0–3). The drives are off again; enable Hardware or start the AI.`;
        } else if (takeup.state === "error" || takeup.state === "stopped") {
            t.textContent = takeup.message;
        } else {
            t.textContent = "";
        }
        applySticky();
    }

    // The background program that talks to the motors. Nobody has to start it:
    // every button that needs it does. This line only says where things stand.
    function renderMaster(aiLive, takeupLive) {
        const line = $("master-status");
        const stop = $("btn-master-stop");
        line.classList.remove("bad");
        line.textContent = !status.master
            ? "Motor controller: off. It starts by itself when you press a button above."
            : aiLive ? "Motor controller: running the AI session."
            : hardwareOn ? "Motor controller: on, drives energized for manual control."
            : "Motor controller: on and idle, drives off." +
                (status.master_idle_off_s != null
                    ? ` It shuts down by itself if unused for ${Math.ceil(status.master_idle_off_s / 60)} more min.`
                    : "");
        stop.classList.toggle("hidden", !(status.master && status.master_owned));
        stop.disabled = busy || aiLive || takeupLive || hardwareOn;

        // Realtime priority is what keeps other programs on this PC from
        // delaying the robot. It is lost silently when the web server is
        // started the wrong way, so say so here. A server that predates the
        // check reports nothing and shows nothing.
        const warn = $("timing-warning");
        let timing = "";
        const lost = status.master_usb_lost || [];
        if (status.master && lost.length) {
            timing = "The motor controller has lost its USB connection to " +
                lost.map(d => d.includes("ACM") ? "the Teensy" : d.includes("XRUSB") ? "the motor hub" : d)
                    .join(" and ") +
                " (unplugged, or the USB hub reset). Check that they are plugged in; the next button you press " +
                "replaces the motor controller with a fresh one by itself. " +
                "If the motors are still holding, switch off motor power first.";
        } else if (status.realtime === false) {
            timing = "Timing warning: the robot's control loop cannot get priority over other programs on " +
                "this PC, so it reacts late whenever they are busy. To fix it, run " +
                "\"bash ai/bin/restart_server.sh\" in a terminal with the table idle, then reload this page.";
        } else if (status.master && status.master_realtime === false) {
            timing = "Timing warning: the motor controller is still running at normal priority. " +
                "Press \"Shut down motor controller\" once; it starts again by itself, at realtime priority.";
        }
        warn.textContent = timing;
        warn.classList.toggle("hidden", !timing);
    }

    // A refusal stays on screen until the next button press; the status poll
    // would otherwise paint over it within a second.
    const sticky = {};
    function showError(where, message) {
        sticky[where] = message;
        applySticky();
    }
    function applySticky() {
        for (const [where, message] of Object.entries(sticky)) {
            const el = $(where);
            el.textContent = message;
            el.classList.add("bad");
        }
    }
    function clearErrors() {
        for (const where of Object.keys(sticky)) delete sticky[where];
    }

    async function refresh() {
        try {
            const r = await fetch("/api/robot");
            if (!r.ok) throw new Error(`status ${r.status}`);
            status = await r.json();
            if (!busy) render();
        } catch (e) {
            if (!busy) $("ai-status").textContent = "Robot status unavailable (is the web server current? restart it).";
        }
    }

    async function post(path, body, where) {
        busy = true;
        aiButton.disabled = takeupButton.disabled = true;
        try {
            const r = await fetch(path, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body || {}),
            });
            const reply = await r.json();
            if (reply.ai) status = { ...status, ...reply };
            busy = false;
            render();
            if (!reply.ok) showError(where, reply.error || "The server refused the request.");
        } catch (e) {
            busy = false;
            render();
            showError(where, `Request failed: ${e.message}`);
        }
    }

    // The master serves one client. If this tab holds it for manual control,
    // hand it back first and wait for the server to say the drives are off.
    function releaseManualControl() {
        if (!hardwareOn) return Promise.resolve();
        return new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(new Error("Hardware did not turn off within 30 s")), 30000);
            hardwareModeListeners.push((msg) => {
                clearTimeout(timer);
                if (msg.enabled) reject(new Error("Hardware is still on")); else resolve();
            });
            $("btn-hardware").click();
        });
    }

    function tension() {
        const value = Number(startupTension.value);
        return Number.isFinite(value) && value >= 0 && value <= 6 ? value : null;
    }

    aiButton.addEventListener("click", async () => {
        clearErrors();
        const state = status?.ai?.state;
        if (state === "running" || state === "stopping") {
            await post("/api/robot/ai/stop", {}, "ai-status");
            return;
        }
        const m = (status?.modes || []).find((x) => x.mode === level.value);
        const mm = tension();
        if (!m) return showError("ai-status", "No level selected.");
        if (mm === null) return showError("ai-status", "Startup pretension must be between 0 and 6 mm.");
        try {
            await releaseManualControl();
        } catch (e) {
            return showError("ai-status", `Not started: ${e.message}.`);
        }
        await post("/api/robot/ai/start", {
            confirm: true, difficulty: m.mode, tension_mm: mm, film: film.checked, shot_mode: shotMode.value,
        }, "ai-status");
    });

    takeupButton.addEventListener("click", async () => {
        clearErrors();
        if (status?.takeup?.state === "running") {
            await post("/api/robot/takeup/stop", {}, "takeup-status");
            return;
        }
        if (hardwareOn) return showError("takeup-status", "Turn Hardware off first: slack is taken up with the drives' own motion, before they are enabled for control.");
        await post("/api/robot/takeup", { confirm: true }, "takeup-status");
    });

    $("btn-master-stop").addEventListener("click", () => {
        clearErrors();
        post("/api/robot/master/stop", {}, "master-status");
    });

    // Once a second while the Robot tab is showing and something is live;
    // slower otherwise. The status call reads files and a process table only.
    async function loop() {
        await refresh();
        const live = status && (status.ai?.state === "running" || status.ai?.state === "stopping"
                                || status.takeup?.state === "running");
        setTimeout(loop, mode === "control" && !document.hidden ? (live ? 1000 : 2000) : 5000);
    }
    loop();
})();
