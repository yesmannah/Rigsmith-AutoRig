<div align="center">

# Rigsmith AutoRig

**Drop in a character. Get a game-ready rig.**

Automatic humanoid rigging and skinning for 3D characters: bones, weights and test animations in seconds,
exported as FBX / GLB for Unity and Unreal.

[![Download](https://img.shields.io/github/v/release/yesmannah/Rigsmith-AutoRig?label=download&style=for-the-badge)](https://github.com/yesmannah/Rigsmith-AutoRig/releases/latest)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D6?style=for-the-badge)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue?style=for-the-badge)](LICENSE)

![Rigsmith AutoRig](docs/screenshot.jpg)

</div>

## Why Rigsmith AutoRig

- **One click from mesh to rig.** Joints are found from the shape of the body itself (no markers to place), then the
  mesh is skinned with voxel-based weights that keep arms from sticking to the torso and legs from sticking together.
- **Tuned for each character.** Elbow, shoulder, hip and spine blending and the shoulder joint are chosen per model by
  bending arms, legs and torso in a test before the result is shown to you. Fingers modelled as one piece (gloves,
  fists) are blended where they join, if a curling test shows that it helps.
- **You stay in control.** Every joint can be dragged, mirrored, box-selected or rotated as a chain in the 3D
  viewport; weights can be painted by hand; joint layouts can be saved and reused on similar characters.
- **Check it before you export.** 11 built-in test animations (walk, run, jump, sit, squat, dance, punch, kick, ...)
  and a quality score for every rig. Mixamo, BVH and Unreal-mannequin animations can be retargeted onto the result.
- **Ready for the engine.** Mixamo / Unity Humanoid bone names, optional twist, face and hair / cape / tail chain
  bones, an Unreal preset with a root bone for root motion, batch rigging for whole folders.
- **Works offline, on your PC.** Nothing is uploaded anywhere.

### How it compares

On a benchmark of 23 characters (game, scanned and MakeHuman bodies), each rig was posed in 6 poses (arms down,
arms up, elbow curl, sit, squat, torso twist) and the mesh damage was measured the same way for every tool:

| | Average deformation error (lower is better) | Better / same / worse per model |
|---|---|---|
| **Rigsmith AutoRig** | **3.15** | 10 / 7 / 6 |
| AccuRIG | 4.48 | |

The benchmark tools are in [`test/bench/tools`](test/bench/tools).

## Download and run (Windows)

1. Download **`Rigsmith-AutoRig-<version>-windows.zip`** from the
   [latest release](https://github.com/yesmannah/Rigsmith-AutoRig/releases/latest) and unzip it anywhere.
2. Run **`Rigsmith AutoRig.exe`**.

That's all: Blender 3.6, which does the heavy computing in the background, is included in the zip. If you already have
Blender 3.6 installed, the smaller `...-no-blender.zip` uses yours instead.

## Run from source

- Windows / macOS / Linux
- **Blender 3.3 or newer** (3.6 LTS recommended; it runs in the background with no window)
- Python 3.8 or newer for the GUI
- For the 3D viewport and drag and drop: `numpy`, `PyOpenGL`, `pyopengltk`, `tkinterdnd2` (see below)

To build the Windows exe (with Blender inside) yourself:
```powershell
powershell -ExecutionPolicy Bypass -File build_exe.ps1 -Zip -Version v1.0.0
```

## How to use

### GUI
Double-click the **`Rigsmith AutoRig` shortcut** (Rigsmith AutoRig.lnk): only the program window opens, with no command prompt.
You can also open `Rigsmith AutoRig.pyw` directly (it runs with pythonw; give it a model file to open that model), or build a stand-alone **Rigsmith AutoRig.exe** with `build_exe.ps1` (needs no Python on the target PC; Blender 3.6 is copied in). If you move the folder, the shortcut's path breaks: use `Rigsmith AutoRig.pyw` or create the shortcut again.
To see the log while developing, run:
```powershell
python autorig.py
```
1. Choose a **Character Model**, or **drop** a model file on the window (FBX, OBJ, GLB, GLTF, STL, PLY, DAE, BLEND). The model, without bones, appears in the 3D viewport right away.
2. If the character is upside down, lying, or facing the wrong way, fix it with the **Orientation** buttons above the viewport: ↺ 90° / ↻ 90°, ⇄ Front / Back, ⇅ Upside Down, Tip Forward / Back 90°, Reset. The character should face the blue arrow on the floor. Once you turn it by hand, automatic orientation is off for that model.
3. Check the options (each one has a short explanation under it in the panel on the left).
4. Press **◎ Detect Joints** (F4). The joints are found and shown in the viewport in edit mode (nothing is rigged yet). Hover a dot to see which joint it is (for example "Left Knee · LeftLeg"); fix any joint that is off (see Edit Joints below).
5. Press **▶ Auto Rig** (F5). The bones are built at the joints shown and the character is skinned. Auto Rig is available once the joints are detected. The result is not saved yet: it is shown in the viewport first.
6. Check the result in the viewport.
   - Views: click the view's name at the bottom left (Perspective · Top · Bottom · Front · Back · Side). The list in the viewport header shows 1 to 4 views at once; double click a view to show it big, and again to go back. Joints are edited and weights painted in the main view; the others follow. Left drag orbits, right (or middle) drag pans, the wheel zooms, F frames the whole model, **Reset View** puts the camera back.
   - Display: **Mesh**, **Bones** (orange lines = bones, blue dots = joints, shown through the mesh), **Weights** (each vertex in the colour of the bone that moves it most), **Grid**, **Wire**.
   - **▧ Preview Image**: shows the rendered rest pose and test pose in a new window.
   - **▶ Test Animation**: opens a 3D player window with 11 test animations: Bend Test, Idle, Walk, Run, Jump, Sit Down, Squat, Wave, Dance, Punch, Kick. Pick one in the list on the left (↑ / ↓ switch, Space = play/pause, ← / → one frame, Home / End = first / last frame; the bar at the bottom also plays backwards, sets the speed and turns **Loop** on or off). Walk, Run and Jump have root motion: the character really travels forward (the Hips bone moves), and the view zooms out to show the whole path. **Follow** keeps the camera on the character instead.
   - **✥ Edit Joints**: if a joint is in the wrong place, turn this on and click a blue dot: its name stays next to it, and clicking an empty spot deselects it. Hovering any dot shows its name. Drag the dot to move it in the plane facing the camera, or drag one of its arrows (X red, Y green, Z blue) to move it along that axis only. Pink arcs at the elbows and knees show which way they bend: the see-through pink line is the forearm / shin when bent (forearms swing to the front, shins to the back). **🔒 Lock** (view toolbar) keeps the Front / Back / Side / Top / Bottom views fixed while you edit: left drag pans instead of turning the camera (Perspective still orbits). Pressing **Detect Joints** on a rig result goes back to joint editing with the joints exactly as you last placed them; for a fresh detection press Back to Unrigged first. **W** shows the move arrows, **E** shows rotation rings: drag a ring to turn every joint below the selected one around X / Y / Z, pivoting on the selected joint (for example select the shoulder and turn the whole arm). **Double-click** a dot to select it together with all joints below it (orange); moving it then moves the whole chain. **Shift + drag** on the view draws a box that adds every joint inside it to the selection (orange), **Ctrl + drag** removes them, **Shift + click** a dot adds or removes that one joint; the arrows then move all selected joints together. Plain left drag still turns the camera. **Mirror L/R** moves the matching joint on the other side, and **Reset** puts them all back. **Save… / Load…** store the joint positions in a file and load them onto another model (fitted to its height and position), handy for a series of similar characters. **Size** sets how big the move arrows and rotation rings are: they keep that size on screen whatever the zoom. While editing, **Ctrl+Z** undoes a joint move and **Ctrl+Shift+Z** (or Ctrl+Y) redoes it; outside Edit Joints and Paint Weights these keys do nothing. **▶ Auto Rig** in the edit bar (or in the toolbar) builds the bones at your joints and computes the skinning; automatic detection is skipped. This also works on a rig result, to fix it and rig again.
7. If it looks right, press **⭳ Save Result** (Ctrl+S). A window asks for the folder and the file formats (FBX, GLB, BLEND, any combination), shows the files that will be written, and saves them when you press Save. The last folder is remembered.
   If not, **↶ Back to Unrigged** discards the result and shows the model as before rigging, so you can change the orientation or settings and rig again.

**↺ Reset** starts again: *Options Only* puts every option back to its default, *Model and Result Only* (Ctrl+N) clears the model, output folder, viewport and result, *Everything* does both. It asks first; no file is deleted. The program also starts empty every time.

**Export Animations** under Validation adds the test animations chosen with **Choose…** to the exported file, one take (FBX) or animation (GLB) per clip. The choice applies when you rig.

**Extra Bones** (Rigging) adds optional bones when you rig. All are off by default, which gives a plain Mixamo / Humanoid skeleton.
- **Twist Bones**: `LeftArmTwist` / `LeftForeArmTwist` (and Right). The forearm keeps its shape when the hand turns instead of collapsing like a candy wrapper. They follow the arm and hand through constraints, so animations need no keys for them.
- **Face Bones**: `Jaw`, `LeftEye`, `RightEye` under Head. Eyeballs modelled as separate pieces get the eye bones' weight; the jaw takes the lower face.
- **Hair / Cape Chains**: long hair, ponytails, capes and tails hanging behind the body get a chain of 2–6 bones each (`HairA1…`, `Cape1…`, `Tail1…`), ready for jiggle / physics in the engine.

**🖌 Paint Weights** (viewport toolbar, on a rig result): pick a bone in the list (or Ctrl+click the mesh for the bone that moves that spot most) and drag on the mesh. **Add / Subtract / Smooth**, **Radius** and **Strength** set the brush; only the front surface is painted. The selected bone's weight is shown as a heat map. Alt+drag orbits, ↶ or Ctrl+Z undoes a stroke, ↷ or Ctrl+Shift+Z (or Ctrl+Y) redoes it; the last 15 are kept until Apply. **✔ Apply** writes the painted weights into the rig result (4 bones per vertex, normalized); then Save Result saves them. The quality score is not recomputed after painting.

**Test Animation window**
- The speed list (0.1x to 2x) plays the clip slower or faster. **Trail** draws the way of the hips on the ground.
- **[ In** / **Out ]** set a loop range at the current frame (keys `[` and `]`); **⟲ All** loops the whole clip again.
- **＋ Load Animation…** retargets an animation file onto the rig: Mixamo FBX (with or without skin), other FBX / GLB rigs with Mixamo, Unreal-mannequin or common bone names, or BVH motion capture. It appears in the list as a new clip and is saved into the rig result (exported with the other clips).

**Save Result** also has:
- **Target engine**: *Unity / Generic* (as before) or *Unreal Engine* (adds a `root` bone at the origin above Hips and moves the forward travel of Walk / Run / Jump onto it, as Unreal's root motion expects).
- **Animations in place**: removes the forward travel from Hips, so the character walks / runs on the spot (sway and bounce are kept).

**☰ Batch** rigs many models one after another with the current settings (no joint editing): add files or a folder (or drop them on the window), choose an output folder (empty: a `rigged` folder next to each model), press Start. Each row shows the stage, quality score and time; Stop cancels after the current step.

The **▾** next to Character Model lists recently opened models. While Detect Joints or Auto Rig runs, the Progress panel above the log shows the percentage and the elapsed time; **Esc** (or ■ Stop) cancels it.

The 3D viewport and drag and drop need extra libraries. Without them the viewport shows install instructions.
```powershell
python -m pip install numpy PyOpenGL pyopengltk tkinterdnd2
```

If you have no model to test with, **Sample Character** creates a realistic or chibi character in a T-pose or A-pose.
`python autorig.py --autorun` starts rigging with the last settings as soon as the window opens.

### Command line (batch)
```powershell
python autorig.py C:\models\hero.fbx -o C:\models\rigged --formats fbx,glb
```
```powershell
python autorig.py C:\models\ --skin auto --res 160 --test-anim
```
Given a folder, it processes every model in it.

| Option | Description |
|---|---|
| `--formats fbx,glb,blend` | Output formats |
| `--skin voxel / heat / auto` | Skinning method (see below) |
| `--res 64~256` | Voxel resolution. Raise it if fingers or legs are detected as joined |
| `--test-anim` | Adds the Bend Test animation for checking |
| `--anims walk,run,...` | Adds these test animations (test, idle, walk, run, jump, sit, squat, wave, dance, punch, kick); one take / glTF animation each |
| `--no-orient` | Turns off automatic orientation |
| `--no-symmetry` | Turns off forced left/right symmetry (for asymmetric characters) |
| `--detect-only` | Only detects the joints and writes `<name>_joints.json` (edit it, then rig with `--joints`) |
| `--fingers 5\|3\|0` | Finger bones per hand: 5 (default), 3 (thumb, index, middle) or none |
| `--no-fingers` | Creates no finger bones (the hand moves with the Hand bone only) |
| `--twist` / `--face` / `--chains` | Extra bones: forearm and upper-arm twist, jaw + eyes, hair / cape / tail chains |
| `--preset unity\|unreal` | Unreal adds a `root` bone that carries the root motion |
| `--in-place` | Removes the forward travel from the exported Walk / Run / Jump |
| `--blender path` | Sets the Blender path explicitly |

The engine can also work on a rig result (`.blend` written by Rigsmith AutoRig) directly. This is what Load Animation, Paint Weights and the Unreal / in-place save use:
```powershell
blender -b --factory-startup -P autorig_core.py -- --rigged hero_rigged.blend --retarget "Samba Dancing.fbx" --formats fbx,glb --outdir out
```
`--set-weights weights.npz` writes painted weights, `--preset unreal` / `--in-place` re-export, `--dest-only` leaves the .blend unchanged.

## Output
- `name_rigged.fbx / .glb / .blend`: the rigged model
- `name_preview.png`: preview image
- `name_report.json`: joint positions, vertices influenced per bone, quality score, time taken

## Generated skeleton (22 body bones + up to 30 finger bones, Mixamo / Unity Humanoid compatible names)
```
Hips ─ Spine ─ Spine1 ─ Spine2 ─ Neck ─ Head
                          ├─ LeftShoulder ─ LeftArm ─ LeftForeArm ─ LeftHand
                          │                     LeftHand ├─ LeftHandThumb1 ─ 2 ─ 3
                          │                              ├─ LeftHandIndex1 ─ 2 ─ 3
                          │                              ├─ LeftHandMiddle1 ─ 2 ─ 3
                          │                              ├─ LeftHandRing1 ─ 2 ─ 3
                          │                              └─ LeftHandPinky1 ─ 2 ─ 3
                          └─ RightShoulder ─ RightArm ─ RightForeArm ─ RightHand (same structure for the right hand)
     ├─ LeftUpLeg ─ LeftLeg ─ LeftFoot ─ LeftToeBase
     └─ RightUpLeg ─ RightLeg ─ RightFoot ─ RightToeBase
```
In Unity, set the Rig to **Humanoid**: the bones, fingers included, are mapped automatically and Mixamo animations can be retargeted.
Optional extra bones (Extra Bones): `LeftArmTwist` / `LeftForeArmTwist` (and Right) under the arm bones, `Jaw` / `LeftEye` / `RightEye` under Head, hair / cape / tail chains under the spine or head, and with the Unreal preset a `root` bone above Hips. Humanoid ignores the extra bones (they keep working as Generic transforms).

**Finger Bones** chooses 5 Fingers, 3 Fingers or None (press Detect Joints again after changing it). With 3 fingers a hand gets thumb, index and middle; on a hand modelled with 4 fingers, index takes over index + middle and middle takes over ring + pinky, so the whole hand still deforms. With 5, every hand gets all 5 fingers. Finger bones are fitted to hands whose fingers are modelled apart. When the surface analysis misses fingers (low-poly fingers, or fingers built from loose segments as on robots and armour), the hand is looked at through the palm: past the webs each finger is its own silhouette, and its joints are placed on a straight line through it. The thumb is told apart because it leaves the palm plane. Fingers that are joined in the mesh get 5 fingers laid out over the hand; hands with too little mesh to measure (blob or box hands) get 5 fingers laid out from the hand bone. When fingers are found on one hand only and symmetry is on, they are mirrored to the other hand. Four-fingered characters (thumb + 3) get thumb, index, middle and ring.

## How it works
1. **Preparation**: object transforms are applied to the meshes. An existing rig is first put back in its rest pose, then removed (so parts attached to bones, such as robot pieces, do not stay at an animation frame's position). A model facing sideways or backwards is turned to face the front (-Y). Front and back are told apart by the feet: the sole reaches much further ahead of the shin (toes) than behind it (heel). A lying model is stood up in all four ways and the one with the most natural skeleton is kept.
   - If a glTF has a required extension that Blender 3.6 does not know (e.g. WebP textures) or broken skin data, the geometry is read again without those parts.
2. **Voxelization**: the surface is sampled into voxels, small holes are closed and the inside is filled, so meshes with holes or made of many pieces work too.
3. **Joint estimation**
   - The points farthest from the pelvis, measured along the inside of the body (geodesic distance), become the tips of the head, hands and feet.
   - The path from each tip to the torso is moved to the centre of the cross-sections to get a centre line.
   - The body centre is the middle of the two ankles, not the bounding box (a big weapon on one side or toes pointing outwards do not shift it).
   - The crotch is the height where the legs separate, going down from the torso. Knees or ankles that touch are not taken for the crotch; for thighs that touch, a "seam" between the two legs is found in the cross-section thickness.
   - The armpit is where rays cast below the arm hit the torso; the neck is the thinnest point on the head path. Elbows, wrists, knees and ankles follow human proportion rules.
   - **Wrist**: the mesh thickness is measured from the elbow to the fingertips; the wrist is where the thickness grows by 20% from the thinnest point of the forearm towards the palm.
   - **Fingers**: voxels fill the gaps between fingers, so the mesh surface is analysed directly.
     1. Points locally farthest from the wrist along the surface become fingertip candidates.
     2. Only candidates where the distance drops sharply at the fork between fingers, when walking along the surface to the next longer fingertip, count as real fingers (knuckle bumps are excluded).
     3. Fingertips are ordered across the hand; the tip farthest from its neighbour is the thumb.
     4. Joints are placed by human proportions along the surface path from the wrist to the fingertip, then moved to the centre of the finger's cross-section.
4. **Bone creation**: bone rolls are set so knees and elbows bend around consistent axes. Finger bones have their local Z axis towards the palm, so one local X rotation makes a fist.
5. **Skinning**
   - `voxel` (default): weights from distances measured along the inside of the body (the same idea as Maya's Geodesic Voxel Binding). Weights do not bleed between the legs or between the arm and the torso, and it works on messy meshes.
   - `heat`: Blender's Bone Heat. Smoother on clean meshes.
   - `auto`: Bone Heat first; vertices that get no weight are filled in with the voxel method.
   - Distances are measured from the surface of the body part (the bone axis minus 0.7 × the thickness at the bone's middle), not from the bone axis. So vertices of thick parts such as a big head or torso are not taken by a thin arm bone next to them. The factor can be changed with the `AUTORIG_THICK_K` environment variable.
   - Hands are handled separately: each hand vertex is assigned to the nearest finger along the surface from the finger centre lines, and its weight is split only between that finger's bones and the Hand bone. So fingers that touch do not share weights.
   - **Knees and ankles**: the weight moves from thigh to shin (and shin to foot) across an even band centred on the joint, and leg pieces (armour plates, boots, trouser legs) lose small stray weights from the spine, hips or the other leg. Uneven blends there made the mesh crumple when sitting or squatting. Each change is checked on simulated sitting / squatting legs and kept only if fewer edges stretch (the mild bend used by validation must not get worse).
   - In all methods the weights are smoothed along the mesh surface, limited to 4 bones per vertex and normalized (game engine compatible).
6. **Validation**: a test pose (bent limbs, curled fingers) is applied, and the share of edges that stretch or shrink abnormally gives a deformation score. The skeleton's proportions are then compared to a human (hip height, torso length, arm and leg length, arms hanging down). If they are off, a warning is added and the quality score is capped at 60. The deformation score alone cannot catch "bones in the wrong place that still move cleanly".

For files that already had a rig, its animations are removed together with it. They do not fit the new skeleton, and if kept, GLB export becomes very slow because it bakes all of them again.

## Test results
| Model | Quality score | Fingers | Notes |
|---|---|---|---|
| Realistic T-pose (sample) | 99.4 | none | mitten hands, skipped automatically |
| Realistic A-pose (sample) | 99.2 | none | |
| Chibi (2 heads tall) T-pose (sample) | 93.2 | none | ball hands. The back of the head stretches a little in the pose test |
| Model facing backwards / sideways (sample) | 99.2 / 99.2 | none | turned automatically |
| Real model: SMPL-X body scan (10k vertices, T-pose) | 99.5 | 5 on both hands | old 56-bone rig removed, rigged again with 52 bones |
| Real model: ball-jointed doll style character (39k vertices, A-pose) | 96.0 | 5 on both hands | palms facing back, bent fingers. 97.3 without fingers |

### 24 free public characters (`test/free/`)
Models downloaded from the three.js examples, Khronos glTF samples, Babylon.js assets and the official VRM sample repositories (sources in `test/free/sources.json`). They belong to their authors and are not stored in this repository: download them with `python test/free/fetch_models.py`, then run them again with `python test/free/run_all.py`, and combine the results into one image (`validation_sheet.png`) with `test/free/make_sheet.ps1`.

| Group | Models | Result |
|---|---|---|
| Full-body T/A-pose characters (16) | archer 100.0, brainstem 85.1, cesiumman 97.5, hvgirl 83.1*, michelle 97.9, mixamo 97.4, readyplayerme 97.8, riggedfigure 77.2, robot_expressive 96.8, samba 97.5, seed_san 96.7, soldier 98.2*, stormtrooper 92.8, vrm_twist 92.5, warrior 100.0, xbot 97.4 | all 16 fine |
| Arms down / pedestal (3) | elf_dae 84.6, female02 83.8 (hand on hip), male02 90.5 | fine: arms found by surface tracing, pedestal split off |
| Special models (5) | alien 100.0 (bust), kira 88.1 (seated character in a room scene), nemetona 93.8 (wolf and rock base), yeti 87.4 (monster), elf_babylon 79.8 (running chibi) | all rigged since round 3 (`warned5_fixed.png`) |

Scores as of the knee / ankle weight clean-up (`python test/run_regression.py`, 31 / 33 within 1 point of the previous baseline; female02 −1.9 and nemetona −1.1, in exchange for much less crumpling when sitting: soldier 4.3% → 2.8% stretched edges at the deepest Sit Down frame, michelle 6.2% → 3.2%).

\* Round 4 (facing check by the feet): soldier and hvgirl had been rigged facing backwards (bones mirrored, animations moving backwards). Both now face the front. hvgirl's skeleton is weaker this way round (its feet put the body centre 8% of the height off-centre); fix it with Edit Joints.

All 24 rig with no warnings. Most score differences come from low-poly meshes: with few edges, a handful of stretched edges is a large share (riggedfigure).

Fixed in the first validation round:
- Hips dropping to knee height when the knees touch (Xbot, Mixamo, Samba, Archer)
- Animation pose of the old rig left in the mesh (Robot)
- Models saved lying down (BrainStem)
- glTF import failures: WebP textures, broken skins (kira, nemetona, yeti)
- A 7 mm FBX vanishing from the preview (warrior)
- Feet not found because of equipment on one side (seed_san)
- The deformation score passing skeletons in the wrong place

Limitations fixed in round 2:
- **Trousers joined all the way down**: if the skeleton looks wrong, it is analysed again at twice the voxel resolution (michelle).
- **Arms down or hands on the hips**: in voxels the arms merge with the torso. The shortest path on the mesh surface from the fingertips to the chest has its highest point at the shoulder; the arm is found along this path, and the arm vertices are kept off the hip bones.
  - Low-poly models with separately modelled arms and head are bridged into one surface.
  - Asymmetric poses (one hand on the hip) are not averaged left/right.
- **Pedestals**: a separate flat, wide piece on the floor is split off and kept as a static object (elf_dae).
- **Large equipment**: if one arm is more than 1.3× longer than the other and a real arm sits at the mirror image of the other arm, that arm is used. The equipment is attached to the back (Spine2) (seed_san).
- **Input that is not a character**: a warning is given when more than 25% of the volume below the neck is far from every bone. The distance limit grows with the thickness of the body part, so fat monsters are not flagged.
- **Fingers**
  - Hands with joined fingers get 5 fingers laid out to the hand size (xbot, mixamo, archer and others).
  - Hands with only some fingers found get the rest from the spacing of the found ones (readyplayerme 3 → 5).
  - If the palms of the two hands come out facing different ways, they are made to agree.

Special models made riggable in round 3:
- **Bust (alien)**: if the bottom cross-section is one piece wider than 40% of the height, the model is treated as a bust. Only hips, spine, neck, head and clavicles are created; no arms or legs.
  - A shoulder piece that wraps around the neck is not split off as a base or an animal.
- **Character in a scene (kira)**: if the file also contains a room and furniture, only the meshes bound to the original rig are kept as the character and the rest is removed (6 of 32 kept). The seated pose is found with the pose-independent skeleton below.
- **Animal + base (nemetona)**
  - A big, low, long piece is split off as a companion animal. It gets its own four-legged skeleton (hips, spine, chest, neck, head, 3 tail bones, 4 legs × 3 bones: 20 bones), weights from its own voxels, and is merged into the character's armature. Its bone names start with `Animal_`.
  - Legs are found as "branches hanging down from the body": an animal standing on a sloped rock has its paws at different heights, so a fixed height cannot find them.
  - A wide piece that touches the floor and is lower than 40% of the height (a rock) is also split off as a base.
  - Pieces are found with vertices at the same position counted as one, because glTF splits vertices at UV seams.
- **Non-humanoid monsters and poses (yeti, kira, elf_babylon)**: if the standard analysis, which assumes a T/A-pose, fails or looks implausible, the model is analysed again with a pose-independent skeleton extraction.
  - Branches grow one by one to the parts farthest from the body (curve skeleton). The top branch is the head, the two lowest are the feet, the two remaining long ones are the arms.
  - Of the two results, the one with fewer warnings and less volume far from bones is used. Arm warnings are left out of the comparison because surface tracing fixes the arms later.
  - Monsters skip the hip-height proportion check.
  - In a big-headed chibi the thickest point is the middle of the head, so the skeleton grows from the torso below the head (elf_babylon 60 → 81).
- **Orientation**: the model is analysed both as modelled and turned 90°, and the two are compared: number of warnings, whether the two hip joints sit side by side, then volume far from bones. If the difference is small, the original orientation is kept. This fixes a swept-back hat making a model look sideways (elf_babylon).
- **Same weights at the same position**: vertices split at UV seams or hard edges tear the mesh open if they follow different bones. Within one object, vertices at the same position get their weights averaged.
  - The validation score now also includes the share of seams that crack open.
- **Crotch height**: on meshes with an open waist the crotch was found at waist height (0.61 H). Above 58% of the height, the proportion rule is used instead (hvgirl 78.7 → 92.0).

An armpit only counts when rays hit the torso at several consecutive points of the arm path, so a single hit on a bent finger or a wrist ball joint is not taken for the armpit.

## Current limitations and next steps
- **Target**: built for humanoid characters standing on two feet in a T-pose or A-pose.
- **Finger joint positions follow proportion rules.** Fingertips and paths come from the mesh, but the knuckles (MCP, PIP, DIP) are placed by human proportions along the wrist-to-fingertip path. Characters with exaggerated finger proportions can have slightly offset knuckles.
- **Meshes with joined fingers** (no gaps between them) are not recognised finger by finger; the finger bones are laid out from the hand's shape instead.
- The thumb is "the finger at the end of the row farthest from its neighbour". In a hand with the thumb pressed against the other fingers, thumb and pinky can be swapped.
- Rigs made for a bust, an animal or with the pose-independent skeleton may not fit a Unity Humanoid avatar: a bust has no arms or legs, animal bones do not exist in Humanoid, and the pose-independent skeleton's rest pose is not a T/A-pose. Use those as Generic rigs.
- The four-legged skeleton is only for animals with 4 legs, a head and a tail. Wings, 6 or more legs, and a person riding an animal (meshes joined) are not supported.
- Picking the character out of a scene needs the original rig information. A scene file without a rig is treated as one model.
- Finger bones for joined fingers are an estimate from the hand's shape. The thumb is assumed to be at the front, as in a T/A-pose.
- Equipment coming out of the back identically on both sides (symmetric wings) may not be recognised as equipment.
- When the legs are hidden by a long skirt or robe, a proportion rule is used, which is less accurate.
- Hair, capes and tails get bone chains only with **Hair / Cape Chains** on; the chains are found by shape (connected parts hanging far from the body, behind it). Short or tight hair gets none. Physics (jiggle) has to be set up in the engine.
- Face bones are jaw and eyes only, placed by proportion when the eyes are not separate pieces. No blend shapes or facial expression rig.
- Retargeting maps bones by name (Mixamo, Unreal mannequin, common names). Rigs with unusual names or a very different rest pose (not T/A) may retarget poorly. Finger motion is copied only when both rigs have finger bones.
- The Unreal preset was checked for bone structure and root motion in Blender; it has not been imported into Unreal itself here.
- A very low-poly or armoured character can still crease at the back of the hip when sitting deeply: linear skinning cannot keep volume at a 90° hip bend. Paint Weights can soften it.
- Joint estimation uses geometry and proportion rules. A learned model (RigNet, UniRig, 2D pose estimation on renders) would need trained weights and a GPU runtime that this offline tool does not ship; it is not included.

## Files
- `autorig.py`: GUI and command-line program
- `autorig_engine.py`: finds Blender, builds engine commands, runs jobs, command-line mode (shared by the GUI and batch)
- `autorig_batch.py`: the Batch window
- `autorig_core.py`: rigging engine that runs inside Blender
- `autorig_extras.py`: engine add-ons: twist / face / chain bones, Unreal root bone, in-place, animation retargeting, painted-weight import
- `autorig_anim.py`: the test animation library (pure numpy). Every frame is solved for the whole body: hips with root motion, two-bone IK legs onto feet that stay planted and roll heel → toe (no foot sliding; the hips drop smoothly when a leg would over-stretch), arms aimed with a proper elbow plane, FK spine / head / fingers. Clips: walk and run cycles with counter-rotating chest and arm swing, a forward jump (crouch, arm swing, take-off, tuck, landing absorb), sit on a chair, squat, wave, a boxing jab-jab-cross, a front kick, and a 16-beat dance (step-touch with claps, disco points, an arm wave with a body roll, a jump-turn and a finishing pose). Works on any rig Rigsmith AutoRig builds (A or T pose, 0/3/5 fingers). The Bend Test (used by validation) is unchanged.
- `autorig_view.py`: the GUI's 3D viewport (OpenGL; shows the mesh, bones, weights and test animation)
- `Rigsmith AutoRig.lnk`: Windows shortcut (runs without a console, with an icon)
- `Rigsmith AutoRig.pyw`: launcher script without a console
- `autorig.ico`, `autorig_logo.png`: program icon and the logo in the window
- `build_exe.ps1`: builds `dist\Rigsmith AutoRig\Rigsmith AutoRig.exe` with PyInstaller and copies Blender 3.6 into it (a folder you can copy anywhere); `-NoBlender` leaves Blender out, `-Zip` also writes the release zips
- `THIRD_PARTY.md`: licenses of Blender and the libraries bundled in the release
- `test/`: sample models and test results
- `test/run_regression.py`: rigs every test model and compares the quality score, orientation and warnings with `test/regression_baseline.json` (`--quick` for a few models, `--update` to accept new results as the baseline)
- `test/free/`: validation on 24 free characters (models, results, `validation_sheet.png`, the 5 special models in `warned5_fixed.png`, the wolf pose in `nemetona_wolf_pose.png`)

## License

Rigsmith AutoRig is free software under the [GNU General Public License v3.0](LICENSE): you may use it (also
commercially, and for the characters you rig, which stay yours), study it, change it and share it, as long as shared
copies and changed versions stay under the same license with their source code.

The release zip includes Blender 3.6 (GNU GPL) and a few libraries; see [THIRD_PARTY.md](THIRD_PARTY.md).
