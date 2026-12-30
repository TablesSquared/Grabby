# Grabby

Say or type "pick up the can". Grabby finds the item with a camera above the table, plans the way, shows you the plan, and picks the item up after you say yes.

| Part | Used here |
|---|---|
| Arm | Dobot MG400, network cable, `192.168.1.6` |
| Hand | BrainCo Revo 2, right hand, mounted sideways, USB (`COM5`) |
| Camera | Microsoft LifeCam Cinema HD, fixed, looking at the table from above |
| Computer | Windows 11, Python 3.12, NVIDIA GPU (tested: RTX 4070 Laptop, 8 GB) |

![Operate tab with a plan waiting for a yes, simulated arm](docs/operate.png)

## Safety

- The arm and hand move with force. Stay beside the emergency stop and keep everyone out of reach.
- Stop, or the Esc key, stops the arm from the page. It does not replace the emergency stop button.
- Every pick waits for your yes. Learning the camera position, Home and the Debug controls move the arm as soon as you press them.
- The item drops when the hand opens. Hold it yourself first.

## Install

1. Install [Python 3.12](https://www.python.org/downloads/).
2. Run `setup.bat`. It makes `.venv` in this folder and installs everything, several GB.
3. Optional, for free speech in the chat: install [Ollama](https://ollama.com) and run `ollama pull qwen2.5:3b`. Plain commands work without it.

The item finder and the speech model download at first use.

## Start

| Command | What it uses |
|---|---|
| `Grabby.bat` | Real arm, hand and camera |
| `Grabby.bat sim` | Everything simulated, no hardware needed |
| `Grabby.bat camera` | Real camera, simulated arm and hand. Calibrates with printed markers |
| `Grabby.bat fix` | Repairs an arm that answers with code -1. Never moves it |

The page opens by itself at http://127.0.0.1:8420. `Ctrl+C` in the window quits.
Without the `.bat`: `.venv\Scripts\grabby --config real.yaml experimental`.

## First use

1. Switch the arm on and wait until its light is solid blue. Close DobotStudio.
2. Press **Enable**.
3. Open **Debug** and press **Learn camera position**. The arm visits 12 spots while the camera watches it. No markers are needed, but the arm must be in the picture. Do it again when the camera or the robot was moved.
4. In **Debug**, under Table barrier, press **Find lowest point**, step down until the hand is just above the table, then press **Set barrier here**. The arm never goes lower than that.

## Pick something up

1. In **Operate**, type or say `pick up the can`.
2. Look at the picture: green is the item, yellow are obstacles, red is in the way. **Debug** plays the planned moves on the 3D arm.
3. Press **Pick it up**, or say `yes`.
4. The hand keeps holding. Hold the item yourself, then press **Open hand** or say `open hand`.

Other commands: `stop`, `cancel`, `home`, `up 20`, `down 20`, `move x 10`, `open hand`, `close hand`, `ignore`.

| Setting under the picture | Effect |
|---|---|
| Grab / Pinch | Items 48 mm and wider: held against the palm, or with the fingertips |
| Hold check | On: opens and tries again if the hand seems empty. Off: stays closed |
| Low grip | Picks at the bottom of the item, below the usual height limit |

### An egg

1. Stand the egg on a steady holder no wider than the egg. The sideways hand cannot reach an egg that lies on the table.
2. Measure from the table to the middle of the egg. Set it in **Debug**, **Egg height** (standard 160 mm).
3. Ask for `egg`. The hand feels it lightly with the thumb, index and middle finger, then tightens to about 1 N. It needs all three touch sensors.
4. The hand keeps holding after the lift, also when the bin is switched on. Hold the egg yourself before you open the hand.

Not tried on the real hand yet: start with a plastic or boiled egg.

## Debug controls

![Debug tab with the planned moves, simulated arm](docs/debug.png)

- **Arm:** drag the 3D arm and press **Move arm here**, type a position, or use the small steps.
- **Hand:** **Open**, **Grab** (index, middle, then thumb close until the item stops them), **Pinch** (fingertips), **Egg** (gentle fingertips). While the hand holds something, Grab becomes **Tighten**. The sliders move single joints.
- **Grip presets:** pose the fingers around an item, then record the pose for a range of widths.
- **Detection sliders:** confidence, smallest item, palm gap, table gap and more. **Look now** shows the effect without moving.
- **Output** tab: progress and the full log. Each run also writes a text file in `logs/`.

## Limits

- Cans 48 to 80 mm wide are the only items picked reliably on the real arm so far.
- The hand cannot turn by itself, it points the way the arm points. Items must stand about 550 mm or nearer, and not right against the base.
- One camera from above cannot see the back of an item. Its height is an estimate.
- The app does not check the forearm, elbow and cable against obstacles.

## Problems

| Message | Do this |
|---|---|
| `failed with code -1` | The arm lost TCP/IP mode, for example after a power cycle. Close the app and run `Grabby.bat fix` |
| `collision, robot error ids [-2]` | Check what the arm touches, press **Reset arm**, then **Enable** |
| `connection closed` | Close DobotStudio and any second Grabby, then press **Reset arm** |
| `too close to the robot` | Move the item further from the base |
| `The arm is not where the picture should show it` | Camera or robot was moved: learn the camera position again |
| No camera image | Press **Refresh** under the picture and choose the camera |

## How it works

1. **Find:** OWLv2 finds the named item in the picture.
2. **Map:** two pictures with the arm in two places show the table without the arm. Everything that is not table counts as an obstacle.
3. **Shape:** the outline is fitted with a cylinder or a box shape at each height that would explain it.
4. **Plan:** many ways for the hand to reach the item are played through. Ways that touch something first are rejected.
5. **Pick:** the arm looks again beside the item and corrects its aim, closes the fingers until the motors feel the item, squeezes, lifts a little to test, then lifts.

| File | Job |
|---|---|
| `config.yaml` | All settings. `real.yaml` and `camera.yaml` override it |
| `grabby/experimental.py` | The whole pick: learn, look, plan, move |
| `grabby/markerless.py` | Camera position from pictures of the arm |
| `grabby/visual.py`, `shape.py`, `rimfit.py` | Table map and item shape |
| `grabby/side_grasp.py`, `handsim.py` | Grasp planning and hand check |
| `grabby/grip.py`, `hand.py` | Finger control |
| `grabby/arm.py`, `arm_tcp.py` | Arm limits and the MG400 connection |
| `grabby/server.py`, `static/` | The page |

## Tests

`.venv\Scripts\python -m pytest -q`. No hardware needed.

Third-party 3D models and libraries: [NOTICE.md](grabby/static/NOTICE.md).
