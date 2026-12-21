# UMI gripper on the LEGO desk

Record sort-lego demonstrations with a
[UMI gripper](https://github.com/real-stanford/universal_manipulation_interface)
driven by a SpaceMouse in a browser tab, no Quest needed. Then turn the
episodes into the same state layers `sim-state` writes, with frames seen from
the GoPro on the gripper.

Everything lives in `umi_sim/` and uses the `specialist_sim` package without
changing it. Run the commands below from the repository root.

| File | What it is |
| --- | --- |
| `c.py` | The recorder: sort-lego room, two UMI grippers, SpaceMouse, browser page |
| `c_page.html` | The page `c.py` serves: 3D view, recording card, draggable camera block |
| `c_rec.py` | The converter: episode `.npz` to a `state_s{scale}_r100/<name>.rrd` layer |
| `b.py` | An earlier recorder: the same room with UMI grippers on the Quest page |
| `umi_gripper/umi_gripper.xml` | The MuJoCo Menagerie UMI model and its meshes |
| `umi_gripper/umi_gripper.urdf` | The same gripper as a URDF, used by `c_rec.py` |

## Setup

```bash
uv sync --all-extras
```

`c.py` needs the `handheld` extra and `c_rec.py` needs the `dataset` extra.
`c_rec.py` also needs a CUDA GPU.

The SpaceMouse is read through spacenavd's socket at `/run/spnav.sock`, so
spacenavd must be running (`systemctl status spacenavd`). You don't need
access to the raw HID device. If no SpaceMouse is found, the page shows it as
disconnected and the gripper stays still.

## Recording

```bash
uv run --extra handheld python umi_sim/c.py --out ~/recordings/umi
```

Open <http://localhost:8012>.

| Input | Does |
| --- | --- |
| SpaceMouse push / twist | Moves / turns the right gripper; the left gripper waits aside |
| SpaceMouse left button | Closes the right gripper |
| SpaceMouse right button | Opens the right gripper |
| <kbd>Space</kbd> | Starts recording; press again to stop. This does not save |
| <kbd>D</kbd> | Saves the take, whether or not a brick was sorted |
| <kbd>Escape</kbd> or <kbd>Backspace</kbd> | Scraps the take |
| <kbd>H</kbd> | Returns the right gripper to its start pose (only while paused) |
| <kbd>N</kbd> | Lays a new layout (only while paused) |
| <kbd>W</kbd> / <kbd>E</kbd> | Switches the camera block between moving and rotating |
| Mouse | Orbits the view; drags the camera block |

The camera block is the scene camera (`pov` in the model). The inset at the
corner of the page shows what it sees. Its pose, `fovy` and resolution are
saved in each episode's `meta["camera"]`. The block is locked, and turns red,
while a take records.

A take also stops by itself:

- On success, once every brick has stayed sorted for the task's dwell time.
- On failure, when a brick lands somewhere it shouldn't. The last `--cut`
  seconds before the failure are trimmed off.
- After `--longest` seconds (60 by default). The page's clock counts up to it.

<kbd>Space</kbd> only starts and stops. The take is written when you press <kbd>D</kbd>, and thrown away when you press <kbd>Escape</kbd>. A take that stops itself waits the same way. After a saved or scrapped take, a new layout is laid.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--out` | `recordings/umi` | Where episodes are written |
| `--port` | `8012` | Port for the page and its websocket |
| `--mode` | `drop` | sort-lego mode, `drop` or `pile` |
| `--bricks` | task default | How many bricks to lay |
| `--seed` | `0` | First layout seed |
| `--cut` | `1.0` | Seconds trimmed from the end of a failed take |
| `--keep-empty` | off | Keep takes that sorted nothing |
| `--longest` | `60` | Seconds a take may run before it stops and is kept |

### Driving with the SpaceMouse

The puck works like the gripper's handle. Imagine holding the gripper from
behind, looking along its fingers:

| Puck | Gripper |
| --- | --- |
| Push forward / pull back | Moves along the fingers / backs off |
| Push left / right | Slides to its left / right |
| Lift / press down | Moves toward its camera side / away from it |
| Twist like a knob | Turns left / right (yaw) |
| Tilt forward / back | Points the fingers down / up (pitch) |
| Tilt left / right | Rolls about the fingers |

Every turn pivots about the base of the gripper, where your hand would hold
it, so the fingers swing as they would on a real handheld UMI.

### Tuning the SpaceMouse

These constants are near the top of `c.py`:

- `SPEED` (m/s) and `TURN` (rad/s) are the speeds at full deflection.
- `DEADZONE` is the fraction of travel ignored around rest. Past it, speed
  starts from zero and rises with the push to the power `CURVE`, so small pushes
  give fine moves.
- `DOMINANT`: when the push is this many times stronger than the twist, only
  the push counts, and the other way round. This stops a push from tilting the
  gripper by accident. Set it to 0 to allow combined moves.
- `FRAME` is `"gripper"` for the handle mapping above, or `"room"` to move
  along the room's axes and turn about the base.
- `GRASP` is the pivot in the hand frame, metres along the fingers, left and
  up. It is 0, the base; 0.18 along the fingers puts it between the jaws.
- `AXES` maps spacenavd's axes onto the gripper's (or the room's), and `TURNS`
  flips the rotation axes. Flip a sign if an axis runs backwards.
- `REACH` is the box the right gripper's base may move in.

### How the gripper behaves

- **Pose:** each UMI base is a free body with gravity compensation. A soft weld
  (`WELD_SOLREF`) pulls it toward a mocap target that the SpaceMouse moves.
  The weld is softer than any contact, so the desk, tray, bins and bricks stop
  the gripper instead of it passing through them. In testing, driving the
  fingers 10 cm into the desk left them 0.65 mm in.
- **Leash:** if something holds the gripper back, the command is pulled back
  to within `LEASH` (2 cm, 0.2 rad) of where the gripper actually is. Letting
  go of the SpaceMouse therefore never leaves a large stored-up push.
- **Jaws:** the jaws are a position servo on the Menagerie model's tendon.
  Each jaw slides from 0 (83 mm apart, wide open) to `JAW_SHUT` = 0.0417 m
  (closed). The return spring from the Menagerie model is removed so the servo
  reaches its target.
- **Finger pads:** the finger collision meshes grip like the specialist's pads:
  `condim` 4 (torsional friction, so a held brick doesn't spin), friction
  `PAD_FRICTION` = (1.0, 0.005, 0.0001), and contact priority, so the pad's
  friction wins over the brick's.

## What an episode holds

An episode is the same file `sim-record` writes: `<out>/<time>.npz` with these
arrays.

| Array | Shape | Holds |
| --- | --- | --- |
| `timestamp` | `(n,)` | Seconds, at 100 Hz |
| `state` | `(n, 2, 8)` | Each hand as it actually stands: position, quaternion `wxyz`, opening |
| `setpoint` | `(n, 2, 8)` | Each hand's command, after the leash |
| `qpos` | `(n, nq)` | The whole room: bricks, both grippers' free joints, every jaw |

Hands are ordered `("left", "right")`. Poses are in the task's hand frame
(x along the fingers, z up), the same frame the specialist gripper uses. The
opening uses the specialist's scale, from `SHUT` = -0.1518 to `OPEN` = 0.6981,
so a policy reads it unchanged.

`meta` holds:

- `task` and `fields`, from which `c_rec.py` rebuilds the room.
- `gripper: "umi"`, `hands`, `driven`, `input`, `opening`, `jaw_shut`.
- `camera`, the scene camera's pose, field of view and resolution.
- `seed` and `score`.

Unlike `sim-record`, `meta` has no `cfg`, so `sim-state`, `sim-replay` and
`sim-render` can't open these episodes. Use `c_rec.py`.

There is no video in an episode. The frames are rendered afterwards from
`qpos`.

## Converting to state layers

```bash
uv run --all-extras python umi_sim/c_rec.py ~/recordings/umi/*.npz --output-dir ~/dataset_umi
```

This writes `~/dataset_umi/state_s8_r100/<name>.rrd`, the same layer
`sim-state` writes, read by `specialist_dataset`. It rebuilds the room for
each row of `qpos` and ray-traces the frames a lens on the gripper would have
caught, at the camera's 30 Hz with the same exposure timing as `sim-state`.
Three things differ from `sim-state`:

- **Camera position:** the lens sits at the `gopro` site, where the Menagerie
  model's GoPro camera is: on top of the UMI base, looking down the jaws. Each
  gripper's own GoPro housing is hidden from its view.
- **Finger joints:** `state/<hand>/left_finger` and `right_finger` are each
  jaw's slide in metres, posed through `umi_gripper.urdf`.
- **Layer properties:** these also carry `gripper: "umi"` and `lens`, and the
  `revision` hash covers `c.py`, `c_rec.py`, the URDF and the lens choice.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--hands` | `right` | `left`, `right` or `both` |
| `--image-size` | `360` | Frame width in pixels; the layer's scale is 2880 / this |
| `--supersample` | `8` | Rays per pixel side |
| `--lens` | `x3` | `x3` or `gopro` (see below) |

The two lens options:

- **`x3`:** the specialist's rear lens, with its fisheye intrinsics and disc,
  placed at the GoPro. Use this to run a policy trained on the specialist rig.
  Only the camera position and the gripper in view change.
- **`gopro`:** UMI's published calibration for its GoPro 9 with the Max Lens
  Mod (Kannala-Brandt fisheye at 2.7K), using the centre square of the frame
  and masked to the same disc.

About 3 seconds of episode converts in roughly 15 seconds on an RTX 3070
Laptop GPU.

### Reading a layer back

```python
from pathlib import Path
from specialist_dataset import schema
from specialist_dataset.read import Recording

with Recording(Path("~/dataset_umi/state_s8_r100/NAME.rrd").expanduser()) as rec:
    print(rec.property(schema.STATE))                      # f_row, scale, lens, revision, ...
    t, opening = rec.scalars(schema.state_opening("right"))
    frames = rec.series(f"/{schema.state_image('right')}")  # JPEG blobs
```

`Recording` serves the file on 127.0.0.1, so in a sandbox it needs permission
to open a local port.

## Caveats

- **Policy fit:** a policy trained on the specialist rig sees a different
  gripper, and its camera sits elsewhere relative to the fingers, so expect it
  to be out of distribution even with `--lens x3`.
- **Mirrors:** the UMI's side mirrors are drawn as black boxes. The tracer
  doesn't do reflections.
- **Old episodes:** episodes recorded before the jaw fix have inverted
  openings. Episodes recorded before the gripper became a free body have a
  smaller `qpos`, and `c_rec.py` refuses them. Record again.
- **SpaceMouse signs:** the axis signs are a best guess. Check them with the
  first take.
- **`b.py`:** the Quest recorder has the jaw fix but still uses mocap
  grippers, so its grippers pass through the table and its pads have no extra
  grip.
