"""Tell the SO-101 what to move, out loud: "put the gloves on the right side".

    your voice -> Whisper (local) -> text
    text + webcam + wrist camera -> Qwen2.5-VL (local, Ollama) -> a list of steps:
        joint poses (gestures like "wave"), gripper open/close, pick, place, home
    pick/place pixel -> table (x, y) with a homography -> top-down IK on your fk() -> servos

Once:  ollama pull qwen2.5vl:7b
       python voice_arm.py calibrate     (again whenever the laptop or the robot moves)
Then:  python voice_arm.py               Enter, speak, Enter. Or type the command instead.
   or: python voice_arm.py serve         control it from your phone: open the link it prints
Run it from macOS Terminal (it needs camera and microphone permission).
Ctrl-C folds the arm up and lets it go limp.
"""
import base64, json, secrets, subprocess, sys, threading, time
from pathlib import Path

import cv2
import mlx_whisper
import numpy as np
import requests
import sounddevice as sd
from scipy.optimize import least_squares

from armlab import hardware as hw
from armlab.fk import fk, LINKS
from armlab.ik import LOWER, UPPER

WEBCAM, WRIST = 1, 0                   # OpenCV camera numbers (laptop, gripper)
VLM = "qwen2.5vl:7b"                   # answers in pixels of a 1024x768 image, whatever size it gets
WHISPER = "mlx-community/whisper-small-mlx"
HERE = Path(__file__).parent
CALIB = HERE / "camera_calib.json"     # homography: webcam pixel -> table (x, y) in metres

HOVER, GRASP = 0.08, 0.005             # fingertip height above the table: carrying, grabbing (low, for flat things)
PLACES = {"left": (0.20, 0.15), "right": (0.20, -0.15), "front": (0.27, 0.0), "middle": (0.20, 0.0)}
REST = np.radians([0, -97, 97, 61, 0])  # folded, fingertips resting on the table
JOINTS = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll"]
OPEN, CLOSED = 2700, int(hw.MIN[5])    # gripper ticks
MID = (hw.MIN + hw.MAX) / 2            # LeRobot's calibration puts MuJoCo's q = 0 at mid-range
TICKS_PER_STEP = 8                     # speed: 8 ticks every 20 ms, about 35 deg/s
STOP = threading.Event()               # set it and the arm freezes where it is


# ---------- arm ----------

def to_q(ticks):
    return (np.asarray(ticks[:5]) - MID[:5]) * 2 * np.pi / 4096


def ik_down(xyz, near=None):
    """Joint angles that put the tool exactly at xyz (metres), fingers as close to straight down as
    they can get (far away they tilt outwards). Tries `near` first, so up/down moves stay on one branch."""
    xyz = np.asarray(xyz, float)

    def error(q4):
        T = fk(np.r_[q4, 0])
        return np.r_[T[:3, 3] - xyz, 0.003 * (T[:3, 0] - [0, 0, -1])]  # tool x axis runs along the fingers

    pan = -np.arctan2(xyz[1], xyz[0] - LINKS[0][0][0])                 # the pan joint turns about -z
    seeds = [[pan, 0, 0.8, 1.2], [pan, 1.3, -1.3, 1.0]]                 # elbow up; reaching far out
    for seed in ([near[:4]] if near is not None else []) + seeds:
        q = np.r_[least_squares(error, seed, bounds=(LOWER[:4], UPPER[:4])).x, 0]
        if np.linalg.norm(fk(q)[:3, 3] - xyz) < 0.005:
            return q
    raise ValueError(f"can't reach {np.round(xyz, 3)}")


class Arm:
    def __init__(self):
        hw.configure_follower(hw.FOLLOWER_PORT)       # LeRobot's servo settings, incl. a gentle gripper
        self.bus = hw.Bus(hw.FOLLOWER_PORT)
        self.grip = hw.check_start(self.bus.read())[5]
        self.holding = False

    def go(self, q=None, grip=None):
        """Glide the joints to q (radians) and/or the gripper to grip (ticks)."""
        start = hw.check_start(self.bus.read())
        start[5] = self.grip                          # what we asked for, not where a held object stopped it
        goal = start.copy()
        if q is not None:
            goal[:5] = np.clip(np.round(np.asarray(q) * 4096 / (2 * np.pi) + MID[:5]), hw.MIN[:5], hw.MAX[:5])
        if grip is not None:
            goal[5] = grip
        steps = max(10, int(np.abs(goal - start).max() / TICKS_PER_STEP))
        path = [np.round(start + s * (goal - start)).astype(int)
                for s in (1 - np.cos(np.linspace(0, np.pi, steps))) / 2]   # smooth start and stop
        heights = [fk(to_q(t))[2, 3] for t in path[::3] + [goal]]
        if min(heights) < min(heights[0], 0) - 0.01:
            raise ValueError("that move would drag the gripper through the table")
        for t in path:
            if STOP.is_set():
                raise ValueError("stopped")
            self.bus.write(t)
            time.sleep(0.02)
        self.grip = goal[5]
        time.sleep(0.2)

    def now(self):
        return to_q(self.bus.read())

    def up(self):
        """Straight up from wherever the fingertips are."""
        x, y, z = fk(self.now())[:3, 3]
        if z < HOVER - 0.01:
            self.go(ik_down((x, y, HOVER), near=self.now()))

    def pick(self, x, y):
        grab = ik_down((x, y, GRASP))
        self.go(ik_down((x, y, HOVER), near=grab), OPEN)
        self.go(grab)
        self.go(grip=CLOSED)
        self.up()

    def place(self, x, y):
        drop = ik_down((x, y, GRASP + 0.01))
        self.go(ik_down((x, y, HOVER), near=drop))
        self.go(drop)
        self.go(grip=OPEN)
        self.up()

    def home(self):
        if np.abs(self.now() - REST).max() > 0.1:
            self.up()
            self.go(REST)

    def park(self):
        self.home()
        self.bus.close()
        hw.set_torque(hw.FOLLOWER_PORT, False)


# ---------- eyes, ears, mouth ----------

FRAMES = {}


def snap(cam):
    """Latest frame from a camera. Each camera stays open in a background thread, so this is instant."""
    if cam not in FRAMES:
        FRAMES[cam] = None
        threading.Thread(target=keep_reading, args=(cam,), daemon=True).start()
    for _ in range(100):
        if FRAMES[cam] is not None:
            return FRAMES[cam]
        time.sleep(0.05)
    raise RuntimeError(f"no image from camera {cam}: run this from Terminal and allow camera access")


def keep_reading(cam):
    cap, n = cv2.VideoCapture(cam), 0
    while True:
        ok, img = cap.read()
        n += 1
        if ok and n > 15:                             # the first frames are dark while exposure settles
            FRAMES[cam] = img
        elif not ok:
            time.sleep(0.1)


def look():
    """Webcam on top (1024x576), wrist camera small underneath: one image, so one slow model pass."""
    view = np.zeros((768, 1024, 3), np.uint8)
    view[:576] = cv2.resize(snap(WEBCAM), (1024, 576))
    view[576:, :341] = cv2.resize(snap(WRIST), (341, 192))
    return view


def listen():
    typed = input("\n[Enter] and speak, [Enter] when done (or type a command): ").strip()
    if typed:
        return typed
    chunks = []
    with sd.InputStream(samplerate=16000, channels=1, callback=lambda data, *_: chunks.append(data.copy())):
        input("  listening... ")
    if not chunks:
        return ""
    text = mlx_whisper.transcribe(np.concatenate(chunks).ravel(), path_or_hf_repo=WHISPER, language="en")["text"].strip()
    print("  heard:", text)
    return text


LOG = []                                              # what it said, for the phone page


def say(text):
    print(" ", text)
    LOG.append(text)
    subprocess.Popen(["say", text])


# ---------- brain ----------

PROMPT = """You control a robot arm on a table. The image is 1024x768: the top part is a fixed camera
looking at the robot and the table, the small picture at the bottom left is the camera on the gripper.
{holding}
Instruction: "{text}"

Reply with JSON: {{"say": "a few words on what you will do", "steps": [...]}}. Each step is one of:
  {{"joints": [pan, lift, elbow, wrist_flex, wrist_roll]}}   move to these joint angles, in degrees
  {{"gripper": "open"}} or {{"gripper": "close"}}
  {{"pick": [x, y]}}     grab the object at this pixel of the top camera (it moves there by itself)
  {{"place": "left"}}    put down what it holds: "left", "right", "front", "middle" (the robot's own
                       sides) or an [x, y] pixel of a table spot in the top camera
  {{"home": true}}       fold up into the resting pose
Joint angles: all 0 = arm reaching forward, gripper pointing straight ahead.
  pan -110..110: turns the whole arm, + to the robot's right, - to its left
  lift -100..100: + leans the arm forward and down, - back
  elbow -97..97: + folds the forearm down, - raises it (-90 points it straight up)
  wrist_flex -95..95: + tips the gripper down, - up
  wrist_roll -150..150: twists the gripper
Poses: resting [0, -97, 97, 61, 0]. Arm raised, gripper up [0, -10, -80, 0, 0].
End with {{"home": true}} unless it should keep holding something or stay in a pose.

A step can also move single joints and keep the rest, e.g. {{"pan": -45}} or {{"elbow": -30, "wrist_flex": 20}}.

Example, "wave": {{"say": "Hello!", "steps": [{{"joints": [0, -10, -80, 0, 0]}}, {{"wrist_flex": 40}},
  {{"wrist_flex": -40}}, {{"wrist_flex": 40}}, {{"wrist_flex": -40}}, {{"home": true}}]}}
Example, "nod": {{"say": "Yes!", "steps": [{{"joints": [0, 0, -30, 0, 0]}}, {{"wrist_flex": 40}}, {{"wrist_flex": -10}},
  {{"wrist_flex": 40}}, {{"wrist_flex": -10}}, {{"home": true}}]}}
Example, "shake your head": {{"say": "No!", "steps": [{{"joints": [0, 0, -30, 0, 0]}}, {{"pan": -30}}, {{"pan": 30}},
  {{"pan": -30}}, {{"pan": 30}}, {{"home": true}}]}}
Example, "put the cup on the left": {{"say": "Moving the cup to the left.", "steps": [{{"pick": [the cup's
  x, y pixel in the top camera]}}, {{"place": "left"}}, {{"home": true}}]}}"""
SCHEMA = {"type": "object", "required": ["say", "steps"], "properties": {
    "say": {"type": "string"}, "steps": {"type": "array", "minItems": 1, "maxItems": 20, "items": {"type": "object"}}}}


def centre(px):
    px = np.asarray(px, float).ravel()
    return (px[:2] + px[2:4]) / 2 if len(px) == 4 else px[:2]     # a box instead of a point: its centre


def to_table(H, px):
    x, y, w = H @ [*centre(px), 1]
    return x / w, y / w


def plan(text, holding):
    """Ask the vision model what to do. Returns its list of steps, after saying its reply."""
    view = look()
    prompt = PROMPT.format(text=text, holding="The gripper is holding something." if holding
                           else "The gripper is empty.")
    reply = requests.post("http://localhost:11434/api/chat", json={
        "model": VLM, "stream": False, "format": SCHEMA, "options": {"num_predict": 500}, "messages": [
            {"role": "user", "content": prompt, "images": [base64.b64encode(cv2.imencode(".jpg", view)[1]).decode()]}]})
    answer = json.loads(reply.json()["message"]["content"])
    say(answer.get("say") or "okay")
    steps = [s for s in answer.get("steps") or [] if isinstance(s, dict)]
    for step in steps:                                # what it chose, for you to check
        for key, colour in [("pick", (0, 255, 0)), ("place", (255, 0, 0))]:
            if step.get(key) and not isinstance(step[key], str):
                cv2.circle(view, tuple(int(c) for c in centre(step[key])), 12, colour, 3)
    cv2.imwrite(str(HERE / "last_view.jpg"), view)
    print("  steps", steps)
    return steps


# ---------- setup and main loop ----------

def calibrate(arm):
    """Touch table spots with the closed gripper; click the fingertip in the webcam image each time.
    Keep the table clear while it runs."""
    spots = [(0.17, 0.0), (0.22, 0.0), (0.32, 0.0), (0.15, -0.10), (0.28, -0.10), (0.15, 0.12),
             (0.28, 0.12), (0.36, 0.12), (0.12, 0.25), (0.22, 0.28), (0.32, 0.25)]
    pixels = []
    for x, y in spots:
        touch = ik_down((x, y, 0.01))
        arm.go(ik_down((x, y, HOVER), near=touch), CLOSED)
        arm.go(touch)
        clicks = []
        cv2.imshow("click the gripper tip", look())
        cv2.setMouseCallback("click the gripper tip",
                             lambda event, u, v, *_: event == cv2.EVENT_LBUTTONDOWN and clicks.append((u, v)))
        while not clicks:
            cv2.waitKey(50)
        pixels.append(clicks[0])
        arm.up()
    cv2.destroyAllWindows()
    H = cv2.findHomography(np.float32(pixels), np.float32(spots))[0]
    CALIB.write_text(json.dumps(H.tolist()))
    print("saved", CALIB)


def do(arm, H, text):
    """Carry out one instruction, start to finish."""
    LOG.append(f"> {text}")
    try:
        for step in plan(text, arm.holding):
            named = [i for i, name in enumerate(JOINTS) if name in step]
            if "joints" in step or named:
                q = arm.now()
                angles = np.radians(np.asarray(step.get("joints", []), float).ravel()[:5])
                q[:len(angles)] = angles
                for i in named:                       # single joints: {"pan": -45}
                    q[i] = np.radians(float(step[JOINTS[i]]))
                arm.go(q)
            elif "gripper" in step:
                arm.go(grip=CLOSED if step["gripper"] == "close" else OPEN)
            elif "pick" in step:
                arm.pick(*to_table(H, step["pick"]))
                arm.holding = True
            elif "place" in step:
                spot = step["place"]
                arm.place(*(PLACES[spot] if isinstance(spot, str) else to_table(H, spot)))
                arm.holding = False
            elif "home" in step:
                arm.home()
    except (ValueError, KeyError, TypeError) as e:
        say(f"I can't do that, {e}")


# ---------- phone remote ----------

PAGE = """<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark"><title>Robot arm</title>
<style>body{font:17px -apple-system,sans-serif;margin:12px;max-width:700px} img{width:100%;border-radius:8px}
input{width:100%;box-sizing:border-box;font-size:20px;padding:10px} button{font-size:20px;padding:10px 18px;margin:8px 8px 0 0}
#stop{background:#c00;color:#fff;border:0} pre{white-space:pre-wrap}</style>
<img id="live">
<form id="f"><input id="t" autocomplete="off" placeholder="put the gloves on the right (tap the keyboard mic to talk)">
<button>Go</button><button type="button" id="stop">STOP</button><button type="button" id="home">Home</button></form>
<pre id="log"></pre>
<p>Its last choice (green = pick up, blue = put down):</p><img id="last">
<script>
const q = location.search, $ = id => document.getElementById(id);
const post = (path, body) => fetch(path + q, {method: "POST", body});
$("f").onsubmit = e => { e.preventDefault(); post("do", $("t").value); $("t").value = ""; };
$("stop").onclick = () => post("stop");
$("home").onclick = () => post("home");
setInterval(async () => {
  $("live").src = "live.jpg" + q + "&" + Date.now();
  $("last").src = "last.jpg" + q + "&" + Date.now();
  $("log").textContent = await (await fetch("log" + q)).text();
}, 1000);
</script>"""


def serve(arm, H):
    """A web page for your phone: live cameras, a box for instructions, STOP and Home buttons."""
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, PlainTextResponse, Response

    key_file = HERE / ".remote_key"                   # the link's password, so nobody else can drive it
    if not key_file.exists():
        key_file.write_text(secrets.token_urlsafe(8))
    key = key_file.read_text().strip()
    app, busy = FastAPI(), threading.Lock()

    def run(job):                                     # one arm job at a time, off the web thread
        if not busy.acquire(blocking=False):
            return say("busy: press STOP first")

        def work():
            try:
                STOP.clear()
                job()
            except Exception as e:
                say(f"error: {e}")
            finally:
                busy.release()
        threading.Thread(target=work, daemon=True).start()

    def jpeg(img):
        return Response(cv2.imencode(".jpg", img)[1].tobytes(), media_type="image/jpeg")

    @app.middleware("http")
    async def need_key(request, call_next):
        if request.query_params.get("key") != key:
            return PlainTextResponse("wrong key", status_code=403)
        return await call_next(request)

    @app.get("/")
    def page():
        return HTMLResponse(PAGE)

    @app.get("/live.jpg")
    def live():
        return jpeg(look())

    @app.get("/last.jpg")
    def last():
        img = cv2.imread(str(HERE / "last_view.jpg"))
        return jpeg(look() if img is None else img)

    @app.get("/log")
    def log():
        return PlainTextResponse("\n".join(LOG[-12:]))

    @app.post("/do")
    async def do_it(request: Request):
        text = (await request.body()).decode().strip()
        if text:
            run(lambda: do(arm, H, text))

    @app.post("/stop")
    def stop():
        STOP.set()
        say("stopped")

    @app.post("/home")
    def home():
        run(arm.home)

    look()                                            # open the cameras now, not on the first request
    tailscale = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True).stdout.split()
    for host in ["localhost", subprocess.run(["ipconfig", "getifaddr", "en0"], capture_output=True,
                                             text=True).stdout.strip()] + tailscale[:1]:
        print(f"  open  http://{host}:8000/?key={key}")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
    STOP.set()                                        # Ctrl-C: let a running job stop before parking
    busy.acquire(timeout=60)
    STOP.clear()


def main():
    arm = Arm()
    try:
        mode = sys.argv[1:2]
        if mode == ["calibrate"]:
            return calibrate(arm)
        H = np.array(json.loads(CALIB.read_text()))
        if mode == ["serve"]:
            return serve(arm, H)
        say("ready")
        while True:
            text = listen()
            if text:
                do(arm, H, text)
    except (KeyboardInterrupt, EOFError):             # Ctrl-C, or the input ran out
        pass
    finally:
        arm.park()


if __name__ == "__main__":
    main()
