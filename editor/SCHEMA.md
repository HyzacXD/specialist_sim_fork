# Task spec (JSON): the contract between the browser editor and the code generator

One JSON file describes one task. `editor/codegen.py` turns it into a Python
module in the style of `src/specialist_sim/tasks/pick_place.py`: named constants
at the top, then a frozen `Task` dataclass with `spec()`, `draw()` and `judge()`.

Frame: as in `tasks/desk.py`. The origin is on the floor under the desk's
middle, +z up, the operator at -x facing +x, left hand at +y. The desk top is
`desk.SIZE = (0.60, 1.20)` and sits at `desk.TOP = 0.70`. All lengths are
metres. **Every `pos` z in this file is height above the desk top**, and the
generator adds `desk.TOP`. Colors are `rgba` in [0, 1].

```jsonc
{
  "version": 1,
  "module": "stack_demo",          // python module name: [a-z][a-z0-9_]*
  "class_name": "StackDemo",       // python class name: [A-Z][A-Za-z0-9]*
  "doc": "Carry the cube onto the pad.",   // class docstring
  "dwell": 0.5,                    // seconds the goal must hold
  "focus": [0.0, 0.0, 0.0],        // overview point, z above desk top
  "lighting": null,                // null = Task default, or every Lighting field:
                                   // {"key":[x,y,z],"key_diffuse":f,"fill":[x,y,z],"fill_diffuse":f,"ambient":f}
  "hands": {
    "home_across": 0.16,           // |y| of each hand's home (left +y, right -y)
    "home_over_desk": 0.18,        // home height above the desk top
    "jitter": 0.02,                // uniform +- jitter on each home axis
    "tilt": 0.1745                 // max random tilt (rad) off aiming at focus
  },
  "embodiment": "floating",        // "floating" (both grippers fly) or "ur5"
                                   // (the right gripper rides the UR5, the left waits aside).
                                   // The env chooses it: Cfg(embodiment=UR5). The task does not.
  "fixtures": [                    // static geoms on the "room" body
    {
      "name": "pad",               // geom name, [a-z][a-z0-9_]*, unique across fixtures+objects
      "shape": "box",              // "box" | "cylinder" | "sphere"
      "part": null,                // null, or "tray" | "bin" (fixtures) | "brick" (objects)
      "pos": [0.0, 0.0, 0.0002],   // centre; z above desk top
      "yaw": 0.0,                  // rotation about z, radians
      "size": [0.013, 0.013, 0.0002], // MuJoCo half-sizes: box [hx,hy,hz], cylinder [r, half_len, 0], sphere [r,0,0]
      "rgba": [0.15, 0.32, 0.70, 1.0],
      "collide": false             // false => contype=conaffinity=0 (a marking like tape)
    }
  ],
  "objects": [                     // free bodies the hands move; body order = this order
    {
      "name": "cube",
      "shape": "box",
      "size": [0.015, 0.015, 0.015],
      "rgba": [0.75, 0.12, 0.10, 1.0],
      "mass": 0.012,
      "friction": null,            // null = desk.FRICTION, else [slide, torsion, roll]
      "spawn": {
        "center": [0.0, 0.0],      // xy centre of the region the object starts in
        "extent": [0.32, 0.24],    // full width along x and y of that region
        "yaw": true,               // random yaw about z on each draw
        "clear": 0.01              // extra gap kept from other objects and from its goal target
      }
    }
  ],
  "goals": [                       // progress = fraction of goals that hold right now
    {
      "object": "cube",            // an object name
      "target": "pad",             // a fixture name: object xy inside target footprint (+margin)
      "margin": 0.010,             // extra slack around the target's xy footprint
      "released": true             // the goal also needs the object not held
    }
  ],
  "fail": {
    "fallen": true,                // lose once any object falls below desk.TOP - desk.FALLEN
    "touch": {}                    // Task.fails: {object_name: [geom name prefixes]}
  }
}
```

Semantics the generator implements:

* Rest height of an object on the desk: `desk.TOP + half_height`, where
  half_height is `size[2]` for a box, `size[1]` for a cylinder (upright),
  `size[0]` for a sphere. It is laid `desk.GAP` higher.
* A goal holds when the object's xy is inside the target's footprint grown
  by `margin` (box: the rotated rectangle; cylinder/sphere: the circle of
  radius `size[0]`), the object rests (angular speed < 0.02, linear < 0.5,
  and its z is within 0.01 of max(target top + its half height, desk rest
  height)), and, if `released`, it is not held.
* `draw` puts every hand at its home like pick_place does, and draws each
  object uniformly in its spawn region by rejection sampling so it is clear of
  the objects drawn before it (bounding circles + `clear`) and not already
  inside its own goal's target. It gives up after 1000 tries with a clear
  `RuntimeError`.
* Labels: for every object, `picked_<name>` = held and lifted 1 cm over its
  rest. All of them are `latched`.
* `part` uses the sim's own geometry instead of the shape. A `brick` is a 2×4
  (`scene.brick`, color `red` or `blue`, `scale` grows every length and the
  mass with its cube). A `tray` is the sorting tray (`scene.place_tray`); its
  `size` x and y are half the outer size and it sits on the desk. A `bin` is an
  AkroBin (`scene.place_bin`, same colors, `scale`, yaw about z, origin on the
  desk). A `crate` is a free open box, green unless `rgba` says otherwise, with
  a handle on each side along y. `size` is the outer half-size. A goal on a bin
  holds when the object is inside the bin, not on its rim.
  A goal on a tray holds on the tray floor.
* `embodiment` is `floating` or `ur5`. It does not change the task module's
  physics. Check, and a UR5 docstring, are what follow it. The viewport draws
  the grippers, and the UR5 when that arm is selected.
