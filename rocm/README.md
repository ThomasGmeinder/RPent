# RPent on an AMD Ryzen™ AI APU

This folder prepares the bring-up of a real dual Franka arm rig with RPent on
an AMD Ryzen™ AI APU, with AMD ROCm™ as the GPU software. It holds two things:

- RPent's dual-Franka stack installed for ROCm: Pi0.5 and SAM 3 run on the
  Radeon™ graphics of the APU.
- A simulated rig that the drivers of the real rig operate, with the commands
  that go to the real robot. What runs against it runs against the real rig
  after the robot configuration gets the real addresses, serial ports and
  cameras (see "From the simulated rig to the real rig").

Nothing here changes a file of RPent outside `rocm/`; RPent's and RLinf's own
code runs as it is.

All figures below were measured on 20 December 2026 on an HP Z2 Mini G1a with
an AMD Ryzen™ AI Max+ PRO 395 (Radeon 8060S Graphics, `gfx1151`), 31 GiB of
memory for the CPU, kernel 7.0.0-44 and torch `2.14.0+rocm10.2.0`.

## Content

| Part | What it is | Files |
|---|---|---|
| ROCm environment | The packages of RPent's `dual_franka` robot resolved for ROCm 10.2.0 (`.venv-dual-franka`), and a check that a package list or an environment holds only the ROCm builds | [`overrides.txt`](overrides.txt), [`excludes.txt`](excludes.txt), [`resolved.txt`](resolved.txt), [`expected_pip_check.txt`](expected_pip_check.txt), [`check_no_nvidia.sh`](check_no_nvidia.sh) |
| SAM 3 server | RPent's `sam3.segment` RPC, answered by the SAM 3 of the workshop SO-101_SmolVLA_SAM3 (compiled with MIGraphX). RPent attaches with its option `--sam3-endpoint` | [`sam3_reference_server.py`](sam3_reference_server.py), [`smoke_sam3.py`](smoke_sam3.py) |
| Pi0.5 checkpoint layout | Stores a Pi0.5 checkpoint in the layout RLinf loads without converting it in memory. On this host the published dual-Franka checkpoint does not load without it (see "Tested") | [`pi05_checkpoint_layout.py`](pi05_checkpoint_layout.py) |
| Simulated dual-Franka rig | A MuJoCo world of RPent's dual-Franka rig. RLinf's and RPent's drivers operate it with the commands that go to the real robot | [`dual_franka_sim/`](dual_franka_sim/) |
| DuoBench `transfer_gate` | Two Franka Research 3 arms hand a box through a hoop in MuJoCo, with the Pi0.5 weights of DuoBench's authors. Independent of RPent's stack | [`duobench/README.md`](duobench/README.md), [`duobench/run.sh`](duobench/run.sh) |

### The simulated dual-Franka rig

The rig of RPent's demo
["Sorting dishes after a goal change"](https://rpent.readthedocs.io/en/stable/rst_source/real_world_demos/franka.html#sorting-dishes-after-a-goal-change):
two FR3 arms with Robotiq 2F-85 grippers, four cameras, a table with dishes,
a wire basket and a cardboard box.

| Hardware of the real rig | Driver, unchanged | What answers it here |
|---|---|---|
| Arms | RLinf's `FrankyArm` (franky, libfranka's network protocol) | [`franky-sim`](https://pypi.org/project/franky-sim/) servers on `127.0.10.2` (left) and `127.0.10.1` (right), in [`world.py`](dual_franka_sim/world.py) |
| Grippers | RLinf's `RobotiqGripper` (Modbus RTU on a serial line) | A Modbus slave on a pseudo-terminal, [`robotiq_modbus.py`](dual_franka_sim/robotiq_modbus.py), that moves the fingers in MuJoCo |
| Cameras | The interface of RPent's `RPentRealSenseCamera` | One process per camera, [`renderer.py`](dual_franka_sim/renderer.py), read through the camera type `sim` of [`sim_drivers.py`](dual_franka_sim/sim_drivers.py) |
| Operator at the table | RPent's scene-reset request on a terminal | [`sim_operator.py`](dual_franka_sim/sim_operator.py): the world puts the objects back, then the reply `done` is sent |

- [`robot.yaml`](dual_franka_sim/robot.yaml) is RPent's
  [`robots/dual_franka/config/example.yaml`](../robots/dual_franka/config/example.yaml)
  with other values only for the arm addresses, the gripper serial ports, the
  cameras and the calibration files, and with `robot.compliance`, which the
  example does not set: the block of RLinf's dual-Franka rig configurations.
- [`world.toml`](dual_franka_sim/world.toml) holds the scene: the positions of
  the arms, the table, the objects, the cameras and the light. Values that
  RPent does not document for the authors' rig are marked there as estimates.
- The wrist cameras deliver the picture of the rig's Lumos cameras as RLinf's
  `LumosCamera` hands it on: a fisheye picture with a field of 172.52 degrees
  in width and in height, resized from 1280 x 1280 to 640 x 480 pixels.
  MuJoCo's OpenGL renderer draws no fisheye, so `renderer.py` renders five
  pinhole pictures of 90 degrees (ahead, right, left, up and down) and warps
  them into one; the picture reaches 100 degrees from the camera's axis, the
  half of the lens's diagonal field of 200 degrees, and is black only in the
  corners beyond it. The lens is assumed to be equidistant, and the place of
  the camera on the gripper is read off the demo videos.
- [`cluster.sh`](dual_franka_sim/cluster.sh) starts the two Ray nodes of
  RPent's [dual-Franka guide](../docs/source-en/rst_source/real_world_robots/dual_franka.rst)
  on this host.
- The world runs in its own environment, `.venv-dual-franka-sim`, with the
  packages of [`world.txt`](dual_franka_sim/world.txt).

A skill is run through RPent's own
[`dual_franka_manual_call.py`](../robots/dual_franka/dual_franka_manual_call.py),
from RPent's directory:

```bash
# once: the checkpoint in RLinf's layout
.venv-dual-franka/bin/python rocm/pi05_checkpoint_layout.py \
  --checkpoint <published checkpoint> --repo-id id_0 --output <converted checkpoint>

# RPent's Pi0.5 server alone, under a memory limit
systemd-run --user --scope -p MemoryMax=25G -p MemorySwapMax=0 \
  .venv-dual-franka/bin/python -m components.models.openpi.server --embodiment dual_franka \
  --transport http --host 127.0.0.1 --port 18765 --repo-id id_0 --model-path <converted checkpoint>

# after the server's log line "model ready": Ray, the world, the skill
rocm/dual_franka_sim/cluster.sh start
.venv-dual-franka-sim/bin/python rocm/dual_franka_sim/world.py --egl-device gpu
.venv-dual-franka/bin/python rocm/dual_franka_sim/sim_operator.py -- \
  .venv-dual-franka/bin/python robots/dual_franka/dual_franka_manual_call.py \
  --primitive vla_right_grasp --params '{"prompt":"grasp the blue plate with the right arm"}' \
  --am-endpoint http://127.0.0.1:18765 --robot-config rocm/dual_franka_sim/robot.yaml
rocm/dual_franka_sim/cluster.sh stop
```

Without `--egl-device gpu` the cameras are rendered on the CPU.

### The simulated rig against the real rig

The table lists where the simulated rig was compared with the real one, what
the source says, and what the simulated rig does. "Manual" is Robotiq's
[2F-85 & 2F-140 Instruction Manual](https://blog.robotiq.com/hubfs/support-files/2F-85_2F-140_UR_PDF_2026-03-17.pdf)
of 17 March 2026. "Removed" means that the simulated rig now does what the
source says and a test fails when it does not. "Estimate" means that no
source that was read gives the value. "Open" means that a source gives the
value and the simulated rig differs.

| What | Real rig, and the source | Simulated rig, measured | State |
|---|---|---|---|
| Force of the grip | Set by the speed and force bytes. RLinf's driver closes with speed byte 76 and force byte 130: 79 N (manual, Fig. 4-4, read off the chart to 2 N) | The gripper model's actuator is a spring on the finger position with a force limit. With the model's values: 19 N on a bar of 2.5 mm. Now the limit is set for 79 N: 78.4 to 78.9 N on bars of 1 to 20 mm, 81.4 N at 40 mm, 87.6 N at 60 mm. The speed and force bytes do not change the force: RLinf's `open` (force byte 0) would press with 68 N on the rig | Removed for RLinf's `close` up to 20 mm; open above, and for other bytes |
| Fingers under load | "The Gripper is self-locking" (manual, 5.2.1) | The fingers hold up to the force limit: on a bar of 10 mm they stay closed with 60 N pulling each pad outwards and open with 100 N. Friction in the drive joint does not lock them in MuJoCo: its force is 0 when the fingers stand, so the pads then press with the whole force of the actuator (309 N measured with a friction of 27.5) | Open |
| Object gives way | With a force byte above 0 the fingers close on to the requested position; with force byte 0 they stay (manual, 4.5.1 and 4.5.2) | The fingers close on for every force byte | Removed for RLinf's `close`; open for force byte 0 |
| Reported position | 3 when open and 229 when the fingertips lie on each other, 85 mm apart (Robotiq's support pages named in `robotiq_modbus.py`; the opening RLinf computes from 3 is 84.0 mm, the 99 % quantile of the gripper openings Pi0.5 was trained on) | Before: 1 and 255, 86.7 mm apart, so a closed gripper told Pi0.5 an opening of 0 mm where the rig's tells 8.7 mm. Now 3 and 229, 85.0 mm apart; 223 on a bar of 2.5 mm, which RLinf reads as 10.7 mm (the 1 % quantile of the training states is 10.6 mm) | Removed |
| Position between the ends | "Quasi-linear" in the opening (manual, 4.3.4); no curve is given | Linear in the angle of the finger's driving link: 8.5 positions (3.2 mm of opening) from linear in the opening at openings of 40 and 60 mm, 0.6 at 2.5 mm | Estimate |
| Status the gripper reports | `gSTA` 1 during the activation routine and 3 after it; `gOBJ` 0 in motion, 1 or 2 stopped by an object, 3 at the requested position; `rGTO` 0 stops the fingers (manual, 4.3 and 4.4) | `gSTA` 3 at once; `rGTO` 0 does not stop the fingers; a gripper closed on nothing reports an object (`gOBJ` 2), because position 255 is requested and 229 reached. RLinf's driver reads `gSTA` and the position only | Open |
| Activation routine | The fingers go to both ends once (Robotiq's support page); the speed is not given | The fingers do not move | Open |
| Finger speed | 20 to 150 mm/s by the speed byte: 1.45 s for the stroke at RLinf's speed byte 76 (manual, specifications) | 1.46 s to close. 1.61 s to open: the requested position runs back from 255 and passes the closed fingers at 229 after 0.17 s | Removed for closing; open for opening (0.17 s) |
| Motor current `gCU` | Reported in units of 10 mA (manual, 4.4.6); no relation to the force is given. RLinf's driver does not read it | Always 0 | Estimate |
| Mass of the gripper | 921 g, centre of mass 60 mm from the mounting face, moments of inertia 4180, 5080 and 1250 kg mm2 (manual, 5.2.3) | Before: 893 g at 39 mm. Now the manual's values; the manual does not say about which point the moments are taken, here about the mounting face | Removed |
| Finger pads | NBR fingertip of 22 mm by 38 mm (manual, Fig. 5-7) | 22 mm by 37.5 mm, of the gripper model | Same |
| Friction and softness of the pads | The manual gives 0.3 for the NBR fingertip on steel with cutting oil and recommends to test the coefficient; it gives neither a dry value nor the fingertip's hardness, and RPent's documents do not name the material of the plates. Published for dry NBR: 0.67 clamped on a steel pole with 50 N, and 0.75 on stainless steel cited from Shen et al., 2015 ([Determination of static friction coefficient of a material using clamp method](https://tost.unise.org/pdfs/vol11/no2-2/ToST-11x2-2x90-96xOA.pdf), Table 1); 1.10 and 2.10 for two standard compounds of 70 Shore A, the other surface not named ([Minnesota Rubber](https://www.mnrubber.com/tools-resources/design-guide/elastomers-materials/wear-resistant-lubricated-compounds/)) | 0.7 and 0.6, of the gripper model, read back from the contacts of the pads with the blue plate; the finger links touch the plate with 1.0. The pads are rigid boxes: a contact gives 0.1 to 0.4 mm, and the touched area does not grow with the force (in the eleventh sample the two fingers touch the plate at 18 points at 70.5 s). Measured through RLinf's drivers on a copy of the tree, closing on the blue plate's rim and lifting it 0.10 m, as the plate's tilt with the tool 5 and 15 degrees from straight down: 34.2 and 25.4 degrees as it is; 34.9 and 26.1 with a friction of 1.2 on the pads; 34.1 and 25.4 with 0.3 on the finger links; 34.7 and 25.5 with torsional friction (`condim` 4, 0.02 m); 34.7 and 25.5, and 33.6 and 25.3, with rolling friction (`condim` 6, 0.002 m and 0.01 m); 38.7 and 29.6 with pads that give 2.6 mm; 41.2 and 31.6 with pads that give 3.5 mm and rolling friction 0.002 m | Estimate, inside the published range for dry NBR. The plate's tilt in the closed gripper does not depend on the pads' friction or softness |
| Tool point of the arm | The rig's `F_T_EE` is not published: RLinf does not call libfranka's `setEE`, so the rig's arms report the tool frame set in Franka's Desk. RPent's code calls the reported pose "Franka O_T_EE, not an assumed Robotiq fingertip TCP" (`robots/dual_franka/calibration/base_handeye_collect.py`) and says "Pose refers to the configured robot TCP, which may differ from the fingertip grasp centre" (`robots/dual_franka/prompts/code_policy.py`) | At the flange (`tcp_offset_m = 0.0`), turned 90 degrees ([`world.toml`](dual_franka_sim/world.toml), `[gripper]`). Until the thirteenth `vla_right_grasp` sample it lay 0.155 m from the flange, between the finger pads | Estimate: no source gives the distance. It is fitted to the states Pi0.5 was trained on, with the measured table top (see "Height of the right arm's tool point at a dish on the table"). The turn of 90 degrees stands (at `joint_reset_qpos` it is the only one of eight tried turns with all 12 orientation values inside the training states' 1 % to 99 % range) |
| Wrist camera on the gripper | A Lumos camera; its mass and its place on the gripper are not published | No mass; the place is read off the demo video | Estimate |
| Commands to the arms | RLinf's `FrankyArm` over libfranka's network protocol | The same driver and protocol, answered by franky-sim | Same |
| Speed at which the arms follow their targets | RLinf's `FrankyArm` pulls the tool point to its target with a stiffness on an error that is clipped, against a damping of 2 sqrt(stiffness) (franky 1.1.3 of the installed wheel, branch `wheel-builds-enhance-impedance-control` of [Brunch-Life/franky](https://github.com/Brunch-Life/franky), `cartesian_impedance_base.cpp`, lines 47, 87 and 103). The tool point therefore moves at most at sqrt(stiffness) x clip / 2 per axis. RPent's example sets no `robot.compliance`; RLinf's defaults then apply (1000 N/m on 8 mm, 50 N m/rad on 0.04 rad): 0.126 m/s and 8 degrees/s. Three of RLinf's dual-Franka rig configurations, among them `evaluations/realworld/realworld_dual_franka_pi05_RTC.yaml` and the one for collecting data by teleoperation, set 1000 N/m on 20 mm, 40 N m/rad on 0.3 rad and targets of at most 20 mm each: 0.316 m/s and 54 degrees/s, and 0.20 m/s for targets sent every 0.1 s. The compliance of the demo rig is not published. In the demo video, labelled 6.4 times the rig's speed, the lifted plate's free end rises 193 px in 6 frames (frames 47 to 53): 0.26 m in 1.28 s, 0.20 m/s, read by eye to 5 px per frame at the 1.35 mm per pixel of the plate at rest | Before: RLinf's defaults. A rise of 270 mm sent at 0.20 m/s was followed at 0.125 m/s at most, 112 mm behind, and a turn of 45 degrees sent in 1.0 s took 5.1 s. Now [`robot.yaml`](dual_franka_sim/robot.yaml) sets the block of RLinf's rig configurations: 0.241 m/s, 15 mm behind, and 2.3 s for the turn. With the right gripper closed on the blue plate's rim and the arm sent 0.27 m up at 0.20 m/s, the plate's free end is 169 mm up after 1.3 s (89 mm before; 261 mm in the video's 1.28 s) | Estimate: RLinf's block is the published one that follows the video's 0.20 m/s; the plate still rises slower than in the video |
| Rate of RPent's skill loop | RLinf's environment paces one action per 0.1 s (`step_frequency: 10`, `rlinf/envs/real/franka/dual_base.py`). RPent's loop sends one action per call of `env.chunk_step`, which adds the camera pictures of `_observation_payload`, and then calls `env.get_robot_state` (`robots/dual_franka/tools.py`, `robots/dual_franka/env_server.py`). The rate on the rig is not published | 0.187 s per action without Pi0.5 (median of 55 actions on the CPU: 0.171 s for `env.chunk_step`, 0.016 s for `env.get_robot_state`); 0.200 to 0.215 s per action in the five recorded Pi0.5 samples (`elapsed_s` over `steps_executed`). With `max_step: 0.02` the arms therefore move at most 0.10 m/s under Pi0.5 | Estimate: the same code runs on the rig; its rate there is not published |
| How the arms move under Pi0.5 | The demo video's own Pi0.5 segment ("FROZEN VLA", frames 0 to 150, labelled 6.4 times the rig's speed; the right gripper is at the plate in the first frame, so the approach is not shown): the plate leaves the table 1.6 s into the clip (10 s on the rig), hangs in the left gripper above the basket at 3.1 s (20 s) and lies in the basket at 4.0 s (26 s). In RPent's run `vla_right_grasp` returned `ok: true` after 12.64 s (dashboard panel at 20 s of the video) | Thirteenth sample (`~/rpent-sim-runs/pi05-14/`, `vla_right_grasp`, 79.1 s, `ok: False`): the right tool point travelled 1.43 m to the first closing on the plate, 0.57 m away in a straight line, and took 35.9 s for it; its height went from 190 mm above the table up to 273 mm, down to 111 mm, up to 194 mm, down to 137 mm and up to 258 mm before it came down to the plate. The highest target Pi0.5 sent for that height is 272 mm above the table top (`action_summary` of the skill's result), so the first rise was sent by Pi0.5; the targets of the single actions are not stored, and which of the later turns Pi0.5 sent is not measured. The right tool point moved at 0.107 m/s or less in 95 % of the recorded 0.1 s steps. After the six closings the plate was lifted clear of the table twice and never higher than 54 mm | Open. The cause is not measured. A sample that stores every target Pi0.5 sends beside the pose the arm reaches would show whether the arm follows its targets during these turns |
| Pictures Pi0.5 receives | Pictures of the rig's three cameras in the authors' laboratory. RPent's guide: "This checkpoint is trained only on our in-house test environment (robot poses, cameras, workspace layout, and objects), so it is expected to generalize poorly to a different setup. To deploy on your own rig, collect demonstrations and fine-tune your own checkpoint" ([dual-Franka guide](../docs/source-en/rst_source/real_world_robots/dual_franka.rst)); the checkpoint's [model card](https://huggingface.co/RLinf/RLinf-Pi05-RealWorld-DualFranka-Clean_Desk) says the same. The pictures it was trained on are not published (no data set of RLinf on Hugging Face holds them, searched 21 December 2026) | Rendered pictures of the scene of [`world.toml`](dual_franka_sim/world.toml): no laboratory behind the table, no cables, rendered light and wood | Estimate: no source gives the training pictures, so this difference cannot be measured |
| Motor friction of the arms | Compensated for a commanded torque (libfranka, "External Controller") | franky-sim's arm model has 1.137 N m of dry friction per joint; the world takes it off for a commanded torque | Removed |
| Collision reflex of the arms | The arm stops above the thresholds RLinf sets: 80 and 11 N m at the joints, 100 N and 25 N m at the tool (libfranka, `setCollisionBehavior`) | franky-sim answers the command and trips no reflex ("Collision behavior is not simulated", `franka_robot_protocol.py`). RLinf's tracker itself pushes with 20 N and 12 N m at most (1000 N/m on 20 mm, 40 N m/rad on 0.3 rad) | Open |
| Load the arm's controller compensates | Set in the arm's own settings; not published for the rig | The mass of the simulated gripper | Estimate |
| Wrist camera picture | Lumos fisheye, 172.52 degrees in width and in height and 200 degrees across the diagonal, 1280 x 1280 resized to 640 x 480 (RLinf's `LumosCamera`; [Lumos's product page](https://www.lumosbot.tech/products/fastumi-pro): "DFOV=200°, HFOV=172.52°, VFOV=172.52°"). In Lumos's own recording of this camera type ([`example_data_fastumi_pro_raw`](https://huggingface.co/datasets/LumosRobotics-FastUMIPro/example_data_fastumi_pro_raw), `task1/session_1`, frames at 1 s, 6 s and 12 s) the picture fills the frame to its four edges and ends 709 px to 747 px from the middle along the diagonals; an equidistant lens with these two fields ends at 742 px | The same fields and size: the picture reaches 100 degrees from the axis and is black in the corners beyond it, 7 % of the frame. The gripper's body, 40 mm beside the lens, is drawn whole (near plane 5 mm). The lens is assumed equidistant. In the fourth to the thirteenth Pi0.5 sample the picture ended 75 degrees from the axis, inside a black surround that the rig's picture does not have, and the gripper's body was cut open by the renderer's near plane of 47 mm. The fourteenth sample is the first with the picture as it is now | Removed; estimate (lens). Found after the thirteenth sample: the diagonal field on Lumos's page was not used before |
| Place of the wrist camera on the gripper | Not published. A close-up of the same arms and mounts (`real-world-demo03.mp4` of RPent's guide, at 13.5 s): a plate is clamped between the flange and the gripper, and the camera's bar hangs flat under it, about 75 mm from the tool's axis, beside the gripper's body and parallel to the fingers' opening | The camera 75 mm from the tool's axis and 30 mm below the gripper's mounting face, tilted 21.5 degrees towards the axis | Estimate: the tilt, and which way up the picture is, are not determined by a source |
| Age of the pictures at a step | RLinf's camera thread reads a frame every 1/15 s and the environment takes the next one from its queue (`rlinf/robotics/parts/cameras/base.py`); the delay of the cameras themselves is not published | The same thread and queue. In the thirteenth sample, cameras on the Radeon: the `base` picture Pi0.5 received was 20 to 60 ms old (mean 40 ms, 10 pictures), the `right_wrist` picture 20 to 80 ms (mean 46 ms, 10 pictures), each matched against the stored states to 20 ms. That was measured with the one picture per wrist frame of the earlier renderer. With the five pictures per wrist frame each of the four cameras still gives 15.0 frames per second on the Radeon (12 s, without Pi0.5). On the CPU a wrist camera gives 0.8 frames per second | Same for the thirteenth sample; with the five pictures the age under Pi0.5 is not measured |
| Jitter of the environment's step | RLinf paces the step to 0.1 s by sleeping (`dual_base.py`, `step`); the rig is no real-time system either (`realtime_config: ignore` in RPent's example) and runs on two Ray nodes | 200 steps of the same drivers against the world on the CPU: 104.9 ms median, 106.0 ms at most; 4.5 ms of a step are the two grippers' Modbus reads | Same: 1 ms of jitter on a step of 105 ms |
| Place and direction of `base_camera` | The rig's own calibration of `base_camera` against the right arm's base, the easy_handeye file RPent's tests load ([`third_to_right_base_calib_eye_on_base.yaml`](../tests/unit_tests/robots/dual_franka/fixtures/third_to_right_base_calib_eye_on_base.yaml)): the camera stands at x = 0.218 m, y = 0.341 m, z = 0.789 m in the right arm's base, halfway between the arms, and looks across the table, 25.1 degrees below the horizontal and 2.6 degrees towards the left arm, its picture turned 2.5 degrees. Its line of sight passes 0.61 m above the arms' bases at the middle of the work area (x = 0.6 m), the height the grippers work at (the training states' mean tool height is 0.59 m for the left arm and 0.52 m for the right), and comes down to 0.20 m only 1.48 m from the arms' bases, beyond the table. RLinf's photos from behind the arms (`dual-franka.jpg`, `dual-franka-vr.jpg`) have the camera 0.59 m above the table top, read to 0.03 m with the camera's own length of 90 mm (RealSense's page of the D435). The photo from the left arm's side (`dual-franka-deploy.jpg` of RPent's guide) shows the end of the camera's housing, 25 px across: its top face slopes 34 degrees down towards the table and its back face, on the bracket, stands 62 degrees from the horizontal, so the camera looks 28 to 34 degrees below the horizontal, read to 8 degrees. That agrees with the file and not with 59 degrees | The same pose ([`world.toml`](dual_franka_sim/world.toml), `[cameras.fixed.base]`; `test_base_camera_has_the_pose_of_the_rigs_calibration` compares the calibration file the world writes with the rig's). The fourteenth sample is the first with this pose. In the eighth to the thirteenth sample the camera stood 0.13 m from that place (0.05 m further from the arms and 0.12 m higher) and looked 59 degrees below the horizontal at the middle of the work area, 34 degrees from the rig's line of sight; in the first seven it stood 0.70 m above the table top and 0.17 m before the table's edge. In the thirteenth sample Pi0.5 got a picture of the table top with the blue plate 200 px wide, where the rig's camera shows the far part of the table, what stands behind it and the grippers when they are raised | Removed, to the 0.1 mm and 0.01 degrees of the test. Found after the thirteenth sample: the file was not read before |
| Field of `base_camera` | A RealSense camera, 640 x 480 at 15 frames per second; its field of view is not published, nor is a picture it recorded | A vertical field of 42 degrees; no lens distortion, no noise | Estimate |
| Place, direction and field of `d455_camera` | Field: a D455's colour picture at 640 x 480, the size RPent opens it at, has a focal length of 386 px, a vertical field of 63.7 degrees (RealSense's help centre, "How to resample D455 RGB images from 1280*720 to 640*480?": the sensor's 1280 x 800 with 647 px, cropped to 1067 x 800 and scaled). Place and direction: the picture the rig's D455 recorded in RPent's run (`real-world-demo01.mp4`, 16 s; it fills x 188 to 1123 and y 236 to 937 of the frame) shows the left arm's second joint and column, the right arm's column, three edges of the table and the basket's rim, and RPent's configuration places the left arm 0.69 m from the right arm. The rig's calibration file of this camera in RPent's tests ([`d455_to_right_base_eye_on_base.yaml`](../tests/unit_tests/robots/dual_franka/fixtures/d455_to_right_base_eye_on_base.yaml)) is not the pose of that picture: from the file's place no direction shows these points closer than 25 px (root mean square), and the direction that fits is 20 degrees from the file's | The camera has that field, and the pose that shows these points where the picture has them, to 4.7 px (root mean square) of the picture's 935 px: x = 1.146 m, y = 0.001 m, z = 0.711 m in the right arm's base, looking 25 degrees below the horizontal ([`world.toml`](dual_franka_sim/world.toml), `[cameras.fixed.d455]`). Over readings moved by 3 px the place spreads by 0.03 m (standard deviation). Until the thirteenth sample the camera was fitted to the basket's rim and the cups alone, whose place was assumed: it had a field of 54 degrees and stood 0.14 m from this place. No lens distortion, no noise | Removed for the field; for place and direction to the 4.7 px of the fit. The picture alone does not give the focal length: with 608 px the fit is 2.4 px, and the basket then stands 0.13 m nearer the arms and 0.09 m nearer the right arm |
| Place and height of the blue plate | In the video of the demo (`real-world-demo01.mp4` of RPent's guide, at 0.9 s, before Pi0.5 grasps the plate) the plate lies off the basket's corner on the side of the arms and of the right arm, 0.31 m from the basket's middle (0.16 m towards the arms and 0.26 m towards the right arm; the plan of the frame from the basket's vanishing points gives 0.19 m and 0.25 m); it is 0.165 times as high as its rim is wide (next row). That frame is of the run with the frozen Pi0.5; RPent's run does not show the plate before the grasp | The plate lies there ([`world.toml`](dual_franka_sim/world.toml)) and is 33 mm high with a rim of 200 mm. It lay 0.52 m from the basket's middle, in front of the right arm, and was 40 mm high | Removed, to the 0.05 m and the 3 mm the frames can be read to |
| Wall of the plates, and how the closed gripper holds the blue plate | The outline of a wall of revolution was drawn over three views of the video, through the ellipse of the rim in each: the blue plate on the table at 0.9 s (rim 154.6 px across, seen 14.6 degrees from above), the blue plate held by a gripper at 5.5 s (166.6 px, 11 degrees from below; the ring of its foot is 100 px across) and the green plate in the basket at 5.5 s (179 px, 4.9 degrees from above). The wall whose outline lies on the plate's in all three is round: 2.0 mm inside the rim at 7.0 mm below it, 4.0 mm at 11.5 mm, 12.0 mm at 20.5 mm and 21.5 mm at 26.5 mm, read to 1.5 px (2 mm), on a plate 33 mm high with a foot of 61 mm radius, all for a rim of 200 mm. Between 7 mm and 20 mm below the rim it leans 37 degrees from upright. The rig's right gripper holds the lifted plate hanging 28 degrees from level. The video shows a cut of the rig's own D455 picture at 5 s to 8 s (inset "SURFACE CHECK / RECORDED VIEW", 1.103 frame px per D455 px, placed by the cardboard box's four front corners, which the fitted `d455` camera meets within 3.0 px). In it, at 7.0 s, the right gripper holds the plate at the rim with one finger inside, and the rim is an ellipse of 139.6 px by 98.0 px with its long axis 0.8 degrees from the picture's horizontal (56 edge points, 0.67 px rms); a level plate at that place would show 139.6 px by 39 px. A circle of 200 mm with that picture lies 275 mm above the table top and 27.9 degrees from level, its low side towards the camera (26.6 to 29.3 degrees over 2 px on each axis, 2 degrees of turn, 0.04 m of the camera's height and 3.5 degrees of its field). The gripper holds the rim 44 degrees round from its highest point; its tool axis is upright in the picture within 3 degrees, and its lean along the camera's line of sight is not shown. In the filmed frames the plate leaves the table between 1.57 s and 1.63 s: at 1.6 s its rim is turned 3 degrees against the rim on the table (read to 3 degrees), and at 1.87 s, 1.93 s and 2.00 s the lifted plate's upper edge is turned 17 to 21 degrees in the frame. The filming camera stands at the table's end on the left arm's side, so the arm in the foreground of the filmed frames is the left arm; how far the right tool leans when it closes on the plate is not shown. The gripper that holds the plate level at 5.0 s, in RPent's run, with its fingers about 30 degrees from upright in the picture (read to 8 degrees), is the left arm's. In the picture of the rig's own camera at 13 s the left gripper holds the plate over the box with its tool straight down and one finger inside the plate along the wall, and the plate hangs: its rim is turned about 20 degrees in the picture, read to 5 degrees | The wall follows these points ([`scene.py`](dual_franka_sim/scene.py), `outline`; `test_plates_have_the_round_wall_of_the_plates_in_the_video`). Until the twelfth Pi0.5 sample it was read at the plate's right end in the frame at 0.9 s alone, without the rim's ellipse, which is turned 1.6 degrees in that picture, and it lay further inside and leaned 50 degrees: 7.8 mm at 13 mm below the rim and 14.3 mm at 18.2 mm, where the plates' wall is 5.3 mm and 10.0 mm inside; the plate was 31 mm high. Measured on the CPU through RLinf's drivers with `robot.compliance`, the right gripper closed on the rim and the arm sent 0.10 m up: with the tool axis 0, 5 and 15 degrees from straight down the plate hangs 29.8, 27.4 and 18.6 degrees, its free side low (37.3, 34.2 and 25.4 degrees with the wall before); with it 25, 30 and 35 degrees from straight down 10.4, 6.9 and 1.9 degrees (17.6, 12.8 and 8.7 before); with it 40 and 50 degrees from straight down 2.2 and 12.3 degrees, its free side high (4.4 degrees low and 3.2 degrees high before). The plate turns until its wall lies along the pads, so the wall's direction sets the angle. The closed gripper reports an opening of 13.7 to 20.7 mm (13.7 to 23.7 mm before) | Wall: removed, to the 2 mm the three views can be read to; the rim of 200 mm is an assumed scale. The hang: no difference found, 28 degrees on the rig against 27 and 30 degrees here with the tool 5 and 0 degrees from straight down. Open: how far the rig's right tool leans at the plate. At 50 degrees each of the 6 orientation values of the right arm's state lies between the 1 % and the 99 % quantile of the training states (the z part of the tool's x axis is -0.766; quantiles -0.866 and 0.146, mean -0.243). In the 8 closings of the eighth and ninth sample Pi0.5 held the tool 9 to 19 degrees from straight down |
| Basket, cups, cardboard box and the table's edges in RPent's run | Measured in the picture the rig's D455 recorded in RPent's run (16 s), through `d455_camera` (three rows above), which the arms' own points in that picture tie to the arms' bases. In the right arm's base: the basket's middle at x = 0.70 m, y = 0.58 m, its rim 0.289 m by 0.215 m with the long sides across the table, away from the arms; the pink cup's foot at (0.80, 0.34), the blue cup's at (0.89, 0.36); the box's lower left corner at (0.67, 0.93) and its lower corner nearest the camera at (0.88, 0.97), the side between them turned 11 degrees against the basket's long sides; the table's edge on the arms' side at x = 0.19 m, its edge away from the arms at 1.02 m and its end on the left arm's side at y = 1.18 m. Over readings moved by 3 px these places spread by 0.03 m to 0.07 m (standard deviation). The cups are 67 and 66 mm across the rim, 90 and 91 mm high and 42 and 47 mm across the foot, read to 5 mm | The same ([`world.toml`](dual_franka_sim/world.toml), [`scene.py`](dual_franka_sim/scene.py)); the table's end stands at 1.20 m, under the box's far corner. Until the thirteenth sample the basket's place was assumed: the basket and the blue plate stood 0.09 m, the cups 0.05 m and the box 0.20 m from these places, and the table reached 0.20 m further on the left arm's side and 0.09 m less far from the arms | Removed, to the spread of the readings. Not measured and assumed: the basket's height, the box's other side and the table's end on the right arm's side |
| Bowls, the dishes in the basket, and the cups' height | In the filmed frame of RPent's run at 5.5 s a grey-blue bowl stands in the basket and the green plate lies on its rim; the rig's D455 picture at 16 s shows the bowl under the plate. With that plate's rim (179 px, 200 mm) as the scale the bowl is 115 mm across where it comes out under the plate, read to 6 mm (its rim is behind the plate), and 50 mm high, read to 4 mm, with a round wall: 1.2 mm inside the rim at 8.6 mm below it, 4.8 mm at 23.6 mm, 15.0 mm at 37.4 mm and 25.9 mm at 46.0 mm, read to 2.2 mm. At 27 s a green bowl stands in the cardboard box, and the left arm lowers the blue plate onto it; that bowl is 104 to 115 mm across, against the blue plate that lies on it at 32.5 s. The filmed frame at 5.5 s shows the foil cup of an egg tart in the green plate; the rig's D455 picture at 16 s shows that plate empty. In the filmed frame at 0.9 s the pink cup is 53 px across its rim and 76 px high, 1.44 times its rim, read to 2 px | Both bowls have this size and wall ([`scene.py`](dual_franka_sim/scene.py), kind `bowl`; `test_bowls_have_the_size_and_the_round_wall_of_the_bowl_in_the_video`); they were 140 mm across with a straight wall. The basket holds the bowl `blue_bowl` with the green plate on its rim, level, 50 mm above the basket's floor ([`world.toml`](dual_franka_sim/world.toml); `test_green_plate_lies_on_the_bowl_in_the_basket`); the plate lay on the basket's floor, and the basket held no bowl. The green plate is empty, as in the rig's picture. The cups are 1.34 times their rim high (90 mm for 67 mm, from the rig's D455 picture, read to 5 mm) | Bowls' size and wall, and the bowl in the basket: removed, to the stated reading errors. Estimates: where in the basket the bowl stands (its middle), the bowl's colour, and that the green bowl has the size of the grey-blue one. Cups' height: 96 mm in the filmed frame against 90 mm in the rig's picture, inside the two reading errors of 6 mm and 5 mm; not changed |
| Other objects, light, masses and friction of the objects | Not published; seen in the demo video and the photo of the rig | Shapes, sizes, masses, friction and colours read off the video and the photo | Estimate |
| Height of the right arm's tool point at a dish on the table | In the states Pi0.5 was trained on, 1 % lie below z = 0.336 m in the right arm's base (`q01` of value 12 of `state` in the checkpoint's `norm_stats.json`). The rig's table top lies 0.20 m above the arms' bases, measured in three ways, each read to 0.03 m: (1) the rig's calibration has `base_camera` 0.789 m above the right arm's base and RLinf's photos have it 0.59 m above the table top; (2) in `dual.jpeg` of RLinf's guide the arms and the table's legs stand on one platform, and with the floor's horizon at row 374 of the photo (where the lines of the table's two ends meet) the four legs in front are 0.19 m to 0.23 m long up to the table top, scaled by the 0.333 m from each arm's base to its second joint (275 px and 277 px); (3) in the picture the rig's D455 recorded, the arms' own points, the table's edges and the basket's rim fit best with the top at 0.20 m (4.7 px; 5.3 px at 0.14 m, 6.2 px at 0.32 m) | The table top lies 0.20 m above the arms' bases and the tool point at the flange ([`world.toml`](dual_franka_sim/world.toml)). With the right gripper standing on the table top, its tool axis 41 degrees from straight down, the right arm reports 0.322 m (measured through RLinf's `FrankyArm`); with the tool point between the finger pads it reports 0.211 m, and with the table top at 0.32 m 0.442 m. Until the thirteenth sample the table top stood at 0.32 m and the tool point 0.155 m from the flange, fitted together to that statistic: for one reported state the gripper, with its wrist camera, stood 0.155 m further back along the tool axis than now, and `base_camera` and the wrist cameras at `joint_reset_qpos` looked at the table top from 0.12 m nearer | Removed for the table top, to 0.03 m. The tool point is an estimate (row "Tool point of the arm"); 0.322 m lies 0.014 m below the statistic. The earlier reading of the table top (0.33 m, from `dual-franka-deploy-rlinf.jpg`) compared the table's edge with the arm's second joint across different distances from the camera and is withdrawn |
| The 20 state values Pi0.5 receives | Mean, standard deviation, 1 % and 99 % quantile of each value over the training states (`state` in the checkpoint's `norm_stats.json`, in the order of RLinf's `DualFrankaTcpRot6dInputs`). They are statistics of whole episodes: the training episodes are not published, and RLinf's public `RPent-memory` holds no dual-Franka run | Rebuilt from the simulator states recorded every 0.1 s in the eighth to the eleventh sample, from the first movement on (3662 rows; the rebuilt first state equals the first state each run recorded). The 10 values of the left arm stay between the quantiles in every row. Of the right arm's values, the tool point's z lies below the 1 % quantile (0.336 m) in 309 rows (8.4 %), lowest 0.326 m, in 272 of the 309 with the gripper open; its y lies below the quantile (-0.239 m) in 3.2 % of the rows, lowest -0.254 m, from the reset pose on (-0.249 m); the gripper's opening lies below the quantile (10.3 mm) in 4.6 %, with the empty gripper closed (8.7 mm); three orientation values pass their quantile by less than 0.003. The right gripper started to close 26 times, at z from 0.328 m to 0.377 m (median 0.338 m) and with the tool 5 to 21 degrees from straight down (median 13). Root mean square of the right tool's lean over all rows: 23.8 degrees, over the training states 34.2 degrees (from the mean and the standard deviation of the z components of the tool frame's x and y axis); of the left tool's: 39.2 and 41.4 degrees | Open for the height of the right tool point and for its y at the reset pose. The lean at the grasp is not compared: the statistics mix the grasp with the handover |
| Clock of the arms | 1 kHz, hard real time | 1 kHz; 195 of 60058 steps late in the fifth `vla_right_grasp` sample and 751 of 124954 (0.6 %) in the thirteenth, with Pi0.5 on the same Radeon | Open |

The gripper differs from the gripper model only in parameters of that model,
set in [`scene.py`](dual_franka_sim/scene.py): the force limit, the stiffness
and the damping of its actuator, the stop of its driver joints, the two ends
of the reported position, and its mass. The simulated rig has no control
logic of its own for the fingers beyond moving the requested position at the
speed of the speed byte. The rows of the gripper are tests of
[`test_robotiq_model.py`](dual_franka_sim/test_robotiq_model.py) and
[`test_robotiq_modbus.py`](dual_franka_sim/test_robotiq_modbus.py); they read
the force in the pads' contacts, the distance of the pads and the reported
position back from the compiled gripper model. Each parameter was changed
back once in a copy of the tree (10 changes), and each time a test failed.

Not compared yet: franky-sim's model of the FR3 (masses, joint limits, the
arm's own joint controller) against Franka's data, and the RealSense cameras
against Intel's data sheets.

### From the simulated rig to the real rig

- The robot configuration: in a copy of [`robot.yaml`](dual_franka_sim/robot.yaml),
  `robot.arms.<side>.ip`, `robot.arms.<side>.gripper.connection`, the camera
  entries (serial number, and the type RPent's example gives) and
  `perception.calibration` get the values of the real rig, and
  `robot.compliance` the block the real rig is run with. No other key
  differs from RPent's example;
  [`test_robot_config.py`](dual_franka_sim/test_robot_config.py) pins that.
- `world.py`, `sim_operator.py` and the variable `RLINF_EXT_MODULE` of
  `cluster.sh` are not used with the real rig: the arms, the grippers, the
  cameras and the person at the table take their places.
- The Ray nodes are started on the two control nodes of the real rig, as
  RPent's [dual-Franka guide](../docs/source-en/rst_source/real_world_robots/dual_franka.rst)
  describes. The same guide has the calibration of `base_camera` and
  `d455_camera` against the base of the right arm, and the safety rules: an
  operator at the emergency stop, and small displacements first.
- The Pi0.5 server, the SAM 3 server and RPent's commands stay as above.

## Tested

The history in short is in [`TESTING_LEDGER.md`](TESTING_LEDGER.md), the
lessons from it in [`RESEARCH.md`](RESEARCH.md).

### Tests that need no GPU

117 scenarios, 117 pass, 0 fail.

| Test | Scenarios | Command, from RPent's directory |
|---|---|---|
| [`test_check_no_nvidia.sh`](test_check_no_nvidia.sh) | 16 | `bash rocm/test_check_no_nvidia.sh` |
| [`test_sam3_reference_server.py`](test_sam3_reference_server.py), with a stand-in for the SAM 3 worker | 17 | `.venv-dual-franka/bin/python -m pytest rocm/test_sam3_reference_server.py -p no:cacheprovider` |
| [`test_pi05_checkpoint_layout.py`](test_pi05_checkpoint_layout.py) | 3 | `.venv-dual-franka/bin/python -m pytest rocm/test_pi05_checkpoint_layout.py -p no:cacheprovider` |
| [`dual_franka_sim/`](dual_franka_sim/) (`test_world.py`, `test_robotiq_model.py`, `test_robotiq_modbus.py`, `test_robot_config.py`), with RLinf's `FrankyArm` and `RobotiqGripper` as the clients and the cameras rendered on the CPU | 65 | `.venv-dual-franka/bin/python -m pytest rocm/dual_franka_sim/ -p no:cacheprovider` |
| [`duobench/test_run.sh`](duobench/test_run.sh) | 16 | `bash rocm/duobench/test_run.sh` |

`check_no_nvidia.sh` passes for `.venv-dual-franka` and for
`.venv-dual-franka-sim`.

### Runs on the Radeon 8060S

| Run | Result |
|---|---|
| SAM 3 server with the real worker (`smoke_sam3.py`) | 3 text prompts, 3 found; the point prompt is refused. 0.159 s for a repeated prompt; 19.6 s and 15.8 s for a prompt that builds the model. The worker held 8078 MiB of host memory at its peak |
| DuoBench `transfer_gate`, 10 episodes, seeds 1 to 10 | 1 completed handover (seed 7), 9 not completed. Details and the video: [`duobench/README.md`](duobench/README.md) |
| Simulated rig, cameras on the Radeon | 15.0 frames per second for each of the four cameras; 0 of 2001 steps of the arms' 1 kHz clock late, over 2 s, without Pi0.5. With the fisheye wrist cameras and Pi0.5's server on the same Radeon: 15.0 frames per second for each camera (over 4 s), and 632 of 121969 steps late over the fourth `vla_right_grasp` sample. Both were measured with one picture per wrist frame. With the five pictures per wrist frame of the lens's whole field: 15.0 frames per second for each of the four cameras and 0 of 12004 steps late, over 12 s, without Pi0.5. On the CPU `base` gives 4.2, `d455` 3.3 and the wrist cameras 0.8 frames per second (over 12 s) |
| RPent's manual call `move_delta`, left arm, 10 mm (no model, cameras on the CPU) | Exit status 0. The arm moved 8.2 mm; RPent reported `final_error_m` 0.0020. RPent stored the pictures of the four cameras and the depth of `d455` |
| Loading the published Pi0.5 checkpoint in RPent's server | Fails on this host. The process held 13.6 GiB when the model was built and 21.5 GiB after the file was read, and passed the limit of 25 GiB in RLinf's key conversion. Without a limit it filled the memory and the swap of the host |
| Loading the converted checkpoint (`pi05_checkpoint_layout.py`) | Conversion: 27.6 s wall clock, 11.3 GiB peak, 6.95 GB written. The server is ready after 21.3 s with a peak of 19.8 GiB of host memory. 7.5 GiB of VRAM were in use with the server and the four camera renderers |
| RPent's manual call `vla_right_grasp` with Pi0.5, first sample, tool frame at Franka's default | Exit status 0; 20 predictions, 400 actions, all finite; 94.5 s wall clock. The skill did not reach its goal (`ok: False`): the right gripper stopped about 10 cm above the blue plate and did not close. No object moved. In this run the arms reported a tool frame turned 135 degrees about the tool axis against the one Pi0.5 was trained on: 9 of the 12 orientation values of the first state lay outside the range of the training states (`id_0/norm_stats.json` of the checkpoint), and RLinf applies the model's steps in that frame |
| `vla_right_grasp`, second sample, with the tool frame and the gripper mounting fitted ([`world.toml`](dual_franka_sim/world.toml), `[gripper]`) | Exit status 0; 20 predictions, 400 actions; 77.5 s for the skill. All 20 values of the first state lay inside the range of the training states. The right arm brought the gripper to the rim of the blue plate (tool point 0.048 m above the table top). The skill did not reach its goal (`ok: False`): the lowest gripper action of Pi0.5 for the right arm was -0.277, and RLinf closes the gripper at -0.5 or below, so the gripper stayed open. No object moved. The plates of this run and of the first were flat |
| `vla_right_grasp`, third sample, with deep plates as in the demo video | Exit status 0; 20 predictions, 400 actions; 77.9 s for the skill. Pi0.5 closed the right gripper once, at step 133 of 400, with the tool point 0.144 m above the table top and no plate between the fingers, and opened it again. At the end the open fingers stood on both sides of the blue plate's rim, the tool point 0.073 m above the table top. The skill did not reach its goal (`ok: False`); no object moved |
| `vla_right_grasp`, fourth sample, with the fisheye wrist cameras, the plate wall of 2.5 mm and the light of the recorded picture | Exit status 0; 20 predictions, 400 actions; 81.1 s for the skill. Pi0.5 brought the right gripper down to the blue plate (lowest tool point 0.012 m above the table top) and closed it past half of its stroke 13 times. After 12 closings it opened the gripper again; in that time the plate moved 38 mm across the table and was once lifted 23 mm and dropped. After the 13th closing the gripper held the plate's rim (gripper position 233 of 255) and raised it until the plate's centre was 10 mm above its resting height; then the 400 steps were used up. The skill did not reach its goal (`ok: False`): RPent's stop rule `right_gripper_closed_then_lifted` asks for 0.15 m of lift after the first closing and counted 0.016 m. In this run the blue plate weighed 1.706 kg where the scene states 0.12 kg (see below); the arm could not lift it |
| `vla_right_grasp`, fifth sample, with the objects at their stated mass (blue plate 0.12 kg) | Exit status 0; the skill reached its goal (`ok: True`) after 9 predictions and 176 actions, 37.0 s. Pi0.5 closed the right gripper past half of its stroke 6 times, at the blue plate's rim. After 5 closings it opened the gripper again; in 3 of them the plate had come up 10 to 15 mm. After the 6th closing the arm lifted the plate 154 mm off the table and held it. RPent's stop rule `right_gripper_closed_then_lifted` counted 0.167 m of lift after the first closing (threshold 0.15 m). 195 of 60058 steps of the arms' 1 kHz clock were late |
| `vla_right_grasp`, sixth sample, with a drive written for the simulated fingers (79 N, fingers locked under load; since replaced by parameters of the gripper model) | Exit status 0; 20 predictions, 400 actions; 81.7 s for the skill. The skill did not reach its goal (`ok: False`). Pi0.5 closed the right gripper past half of its stroke 10 times, at the blue plate's rim. In 3 of the closings the arm lifted the plate clear of the table, its centre 47, 83 and 58 mm up, with the tool point 100, 132 and 106 mm above the table top; the plate stayed between the fingers until Pi0.5 opened the gripper again, 0.3 to 1 s after the top. RPent's stop rule needs the tool point 150 mm above its height at the first closing, which was 26 mm. The 400 actions ended with the plate in the closed gripper, tilted 10.5 degrees, its far edge on the table. The late steps of the arms' clock were not read in this run |
| `vla_right_grasp`, seventh sample, with the same drive | Exit status 0; 20 predictions, 400 actions; 80.8 s for the skill. The skill did not reach its goal (`ok: False`). Pi0.5 closed the right gripper past half of its stroke 12 times, 11 of them at the blue plate's rim. After the third closing the arm lifted the plate 143 mm off the table, with the tool point 192 mm above the table top, 177 mm above its height at the first closing; the plate stayed between the fingers. Pi0.5 then opened the gripper and the plate fell. The left gripper was not closed during the skill. RPent's stop rule did not count the lift, although it was above the rule's 0.15 m; why is not found. 982 of 153667 steps of the arms' 1 kHz clock were late. The run stored the state and the pictures of three cameras every 0.1 and 0.3 s (`~/rpent-sim-runs/pi05-8/`): at the top of the lift, the `base` camera shows the plate at the right edge of its picture and not the right gripper |
| `vla_right_grasp`, eighth sample: the first with the gripper model's parameters in place of the drive, with `base_camera` at the place of the photos, the blue plate where and as high as the demo video shows it, and the table top at 0.32 m | Exit status 0; the skill reached its goal (`ok: True`) after 17 predictions and 338 actions, 71.2 s. Pi0.5 closed the right gripper past half of its stroke 4 times, at the blue plate's rim, with the tool point 20 to 36 mm above the table top. After 3 closings it opened the gripper again; the plate had come up 8, 61 and 29 mm. After the 4th closing the arm lifted the plate 125 mm off the table and held it, tilted 11.6 degrees, until the skill ended. RPent's stop rule `right_gripper_closed_then_lifted` counted 0.156 m of lift after the first closing (threshold 0.15 m). The pink cup was pushed 44 mm. 1488 of 105821 steps of the arms' 1 kHz clock were late. Of the 730 recorded states of the skill (`~/rpent-sim-runs/pi05-9/`), 7.9 % have the right tool point below the 1 % quantile of the training states' height (0.336 m) and 0.3 % below that of their y; in the seventh sample these were 41.8 % and 19.8 % of 946. The pooled count stands in the row of the ninth sample |
| `vla_right_grasp`, ninth sample, on the same scene, as the first call of a chain of RPent's manual calls on one environment server (`reset`, `vla_right_grasp`, `vla_handoff`, `vla_left_place` with `--env-endpoint`; the chain stops at the first call that is not `ok`) | Exit status 0; 20 predictions, 400 actions; 80.0 s for the skill. The skill did not reach its goal (`ok: False`), so `vla_handoff` and `vla_left_place` were not called. Pi0.5 closed the right gripper past half of its stroke 4 times, with the tool point 20 to 39 mm above the table top. In the first two closings the fingers held the blue plate's rim (gripper position 212 and 215 of 255): the arm raised the tool point 20 mm in 0.8 s and 17 mm in 1.8 s, the plate's centre came up 2 mm and 11 mm with its far edge on the table, tilted up to 10 degrees, and Pi0.5 lowered the arm and opened the gripper again. In the last two closings the fingers closed on themselves (position 229), beside the rim. RPent's stop rule counted 0.008 m of lift (threshold 0.15 m). The plate ended 5 mm from its place. 643 of 119793 steps of the arms' 1 kHz clock were late (`~/rpent-sim-runs/pi05-10/`). Over the nine samples the skill reached its goal 2 times of 9: 1 of 7 before the blue plate and the table were set as the video and the training states give them, 1 of 2 with them. Two samples do not show a rate |
| `vla_right_grasp`, tenth sample, the first with the plate wall of the demo video, as the first call of the same chain (`~/rpent-sim-runs/pi05-11/`) | Exit status 0; 20 predictions, 400 actions; 81.2 s for the skill. The skill did not reach its goal (`ok: False`), so `vla_handoff` and `vla_left_place` were not called. Pi0.5 brought the right gripper to the blue cup, which stands 0.22 m from the blue plate, and closed it past half of its stroke twice, on the cup (gripper position 148 and 214 of 255), with the tool axis 21 to 22 degrees from straight down. After the second closing the arm lifted the cup 117 mm and set it down 46 mm from its place; the pink cup was pushed 24 mm. The gripper did not touch the blue plate, which did not move. RPent's stop rule counted 0.024 m of lift at the end (threshold 0.15 m). 787 of 118821 steps of the arms' 1 kHz clock were late. In RPent's run of the demo video both cups stand on the basket's right arm's side, further from the arms than the basket's middle (the rig's own picture at 16 s), 0.30 m and 0.38 m from where the blue plate lies here; in this sample they stood 0.14 m and 0.22 m from it |
| `vla_right_grasp`, `vla_handoff` and `vla_left_place`, eleventh sample of the chain, the first on the scene as the rig's own picture shows it (`~/rpent-sim-runs/pi05-12/`) | Exit status 0 for all three. RPent's stop rules ended `vla_right_grasp` (`ok: True`, 10 predictions, 198 actions, 42.5 s) and `vla_handoff` (`ok: True`, 1 prediction, 10 actions, 2.2 s); `vla_left_place` did not reach its goal (`ok: False`, 20 predictions, 400 actions, 77.1 s). The blue plate was in no gripper when the two rules ended their skills, and no Pi0.5 skill has handed the plate over or placed it yet. In `vla_right_grasp` Pi0.5 went to the blue plate and closed the right gripper on its rim (gripper position 213 of 255, tool point 21 mm above the table top, tool axis 5 degrees from straight down). In 3.1 s the arm raised the tool point 64 mm; the plate's centre came up 23 mm with its far edge on the table, the plate tilted 22 degrees. Pi0.5 then opened the gripper to position 158, the plate fell back, the gripper closed on itself (229) and the arm rose to 169 mm. RPent's stop rule `right_gripper_closed_then_lifted` reads the gripper and the tool point, not the plate: it counted 0.156 m of lift (threshold 0.15 m). In `vla_handoff` Pi0.5 opened the empty right gripper, and the rule `right_gripper_opened_then_delay` ended the skill 1.5 s later. In `vla_left_place` Pi0.5 went on with the right arm: 15 more closings of the right gripper, in 12 of which the plate's rim came up; in one of them the arm lifted the plate clear of the table, its centre 101 mm up, hanging 20 to 24 degrees with the tool axis 22 to 27 degrees from straight down, and Pi0.5 opened the gripper again after 4 s. The left gripper stayed open and the left tool point stayed 167 mm or more above the table top. The plate ended 0.27 m from its place; the cups did not move. 684 of 164200 steps of the arms' 1 kHz clock were late. Over the eleven samples RPent's rule ended `vla_right_grasp` with `ok: True` 3 times of 11; in 2 of the 3 the plate was in the gripper |
| `vla_right_grasp`, twelfth sample, the first with `robot.compliance` of RLinf's dual-Franka rig configurations, as the first call of the same chain (`~/rpent-sim-runs/pi05-13/`) | Exit status 0; 20 predictions, 400 actions; 81.4 s for the skill. The skill did not reach its goal (`ok: False`), so `vla_handoff` and `vla_left_place` were not called. Pi0.5 brought the open right gripper down onto the blue plate's rim, the tool point 7 mm above the table top: the plate stood tipped more than 20 degrees for 4.6 s before the first closing (up to 8 degrees in the four samples before, in which the tracker pushed with 8 N at most; now 20 N). Pi0.5 closed the right gripper past half of its stroke 8 times. In the first closing the tipped plate slipped out and the fingers closed on themselves (position 229 of 255). In 3 of the others the fingers held the plate's wall (position 210 to 216) and the arm lifted the plate, its centre 36, 41 and 63 mm up, tilted 16 to 26 degrees; each time Pi0.5 opened the gripper again and the plate fell. The largest rise of the tool point in 1.0 s was 105 mm (73 to 97 mm in the four samples before). RPent's stop rule counted 0.077 m of lift (threshold 0.15 m). The plate ended 149 mm from its place; no other object moved. 845 of 123297 steps of the arms' 1 kHz clock were late. Over the twelve samples RPent's rule ended `vla_right_grasp` with `ok: True` 3 times of 12; one sample does not show what the compliance changes |
| `vla_right_grasp`, thirteenth sample, the first with the plates' wall as measured in three views and with the bowl under the green plate in the basket, as the first call of the same chain (`~/rpent-sim-runs/pi05-14/`) | Exit status 0; 20 predictions, 400 actions; 79.1 s for the skill. The skill did not reach its goal (`ok: False`), so `vla_handoff` and `vla_left_place` were not called. Pi0.5 went to the blue plate and closed the right gripper past half of its stroke 6 times, each time on the plate's rim (position 205 to 221 of 255); the tool point came down to 9 mm above the table top. In 2 of the closings the arm lifted the plate clear of the table, its centre 47 and 54 mm up, hanging 17 to 22 degrees; in the first 5 closings Pi0.5 opened the gripper again after 2.2 to 3.8 s, and the plate fell or was set down. The sixth closing lasted until the skill's 400 actions were used up, 6.5 s: the fingers held the rim (position 221), the plate's centre 18 mm up and the plate tilted 16 degrees, its far side on the table. RPent's stop rule counted 0.064 m of lift (threshold 0.15 m). The plate ended 172 mm from its place; no other object moved. 751 of 124954 steps of the arms' 1 kHz clock were late. Over the thirteen samples RPent's rule ended `vla_right_grasp` with `ok: True` 3 times of 13; one sample does not show what the wall or the bowl changes |
| `vla_right_grasp`, fourteenth sample, the first with the table top at 0.20 m, the tool point at the flange, `base_camera` at the pose of the rig's calibration, the wrist cameras' whole field and the scene measured through the fitted `d455_camera`, as the first call of the same chain (`~/rpent-sim-runs/pi05-15/`) | Exit status 0; 20 predictions, 400 actions; 86.9 s for the skill. The skill did not reach its goal (`ok: False`), so `vla_handoff` and `vla_left_place` were not called. The right gripper never closed: the right flange moved 0.15 m towards the middle of the table, stayed 0.39 m to 0.46 m above the table top and came no nearer than 0.59 m to the blue plate, which did not move. Pi0.5 moved the left arm instead, from the first 20 s on: its flange went 0.42 m from its start, outwards to y = 1.09 m in the right arm's base and down to 0.155 m above the table top, with the open left gripper in the cardboard box at the green bowl. It pushed the box 67 mm and the green bowl 138 mm; the left arm ended near a singular pose (condition number of its Jacobian 4284, RPent's `joint_health` "critical"). 78.5 % of the 995 recorded states of the skill have the left tool point's z below the 1 % quantile of the training states (0.402 m) and 97.6 % its y above their 99 % quantile (0.131 m in the left arm's base); the first state lies inside the quantiles in its 18 values of place and direction, and its two openings are the open grippers' 0.084 m, the 99 % quantile. In the eighth to the thirteenth sample the right gripper closed in 6 of 6 and the left flange stayed 0.62 m or more above the arms' bases and between y = 0.48 m and 0.78 m in 6 of 6. The `base` picture Pi0.5 received shows the far 0.23 m of the table (from the camera's pose and its assumed field of 42 degrees), the cups, half the basket and the partition behind the table in its upper three quarters, and neither the blue plate nor an arm at `joint_reset_qpos`. Four things differ from the thirteenth sample at once (the `base` picture, the table's distance in the wrist pictures, the point of the gripper the 20 state values report, and the places of the objects), so this sample does not show which of them Pi0.5 followed. 1608 of 175645 steps of the arms' 1 kHz clock were late (0.9 %); the pictures were 53 ms old at the median and 198 ms at most (1074 stored frames). Over the fourteen samples RPent's rule ended `vla_right_grasp` with `ok: True` 3 times of 14 |

Why the plate comes down again was read from the stored states of the five
samples that have them (eighth to twelfth, `states.npz`). The right gripper's
fingers stopped on the blue plate with a pad touching it for 0.5 s or longer
20 times. 18 of these grasps ended because the fingers opened, 1 because the
plate left the closed fingers (3 mm above the table), and 1 lasted until the
skill ended (eighth sample). At the 12 openings that followed a lift of 15 mm
or more, each of the 20 state values Pi0.5 received lay between the 1 % and
the 99 % quantile of the training states. The runs did not store the gripper
commands; that Pi0.5 sent the opening is concluded from the fingers, which
run to fully open at the gripper's speed while the plate weighs 1.2 N.

The first three `vla_right_grasp` samples ran with pinhole wrist cameras of 90
degrees, which draw an object 1.13 times as wide and 1.51 times as high as the
fisheye picture of the rig's wrist cameras does at the picture's centre
(240 pixels per radian against 212.5 and 159.4). The fourth sample is the
only one with the fisheye wrist cameras; the plate wall, the light, the
colours and the place of the cups changed with them, so the sample does not
say which of these changes made Pi0.5 go down to the plate.

After the third sample, the arm's motion was checked on the CPU against the
positions MuJoCo holds: 4 scenarios, 4 pass, 0 fail. The tool point the arm
reports is the point of the MuJoCo model (0.0 mm apart). While the right arm
descends at 50 mm/s, the reported height is 1.0 to 2.9 mm above the commanded
one, and 0.8 mm at rest. Over the free table the gripper reaches the table top
with the tool point 6 mm above it. Over the blue plate, at the pose the third
sample ended in, the arm went down to a tool point 11 mm above the table top
with the rim between the open fingers. In the third sample the lowest height
Pi0.5 commanded was 72 mm above the table top: the arm went where Pi0.5 sent
it, and could have gone 62 mm lower.

After the fourth sample, the grasp was repeated on the CPU through RLinf's
drivers: the right gripper closed on the blue plate's rim at the pose of the
sample's last closing, and the arm was sent 150 mm up. The tool point stopped
23 mm up with the plate's far edge on the table. The cause was the plate's
mass: the mesh that is seen had a mass of its own (MuJoCo's default density),
so the plate weighed 1.706 kg, a cup 0.515 kg and the bowl 0.734 kg. RLinf's
Cartesian impedance tracker pulls with 8 N at most (1000 N/m on an error
clipped to 8 mm), and 1.706 kg weigh 16.7 N. With the stated 0.12 kg the plate
came up with the gripper, its centre 111 mm for 118 mm of the tool point,
hanging 16 degrees from level. Both are tests now
(`test_objects_weigh_what_their_kind_states`,
`test_right_arm_lifts_the_blue_plate_by_its_rim`). The fifth sample ran
with the stated masses. The 8 N are those of RLinf's default compliance, which
the first eleven samples ran with; with `robot.compliance` of `robot.yaml` the
tracker pulls with 20 N at most.

The first five samples ran with the fingers of the gripper model: a spring
that pressed the plate's rim of 2.5 mm with 19 N, where the rig's gripper
presses with 79 N, and that reported a closed gripper as an opening of 0 mm.
The sixth and the seventh sample ran with a drive written for the simulated
fingers. In both, the plate no longer left the closed gripper, and Pi0.5
opened the gripper during or after the lift. The skill reached its goal in 1
of 5 samples with the spring and in 0 of 2 with that drive; Pi0.5 is sampled,
and these counts do not show whether the goal is reached more or less often.

That drive was control logic of the simulated rig. It is replaced by
parameters of the gripper model (see "The simulated rig against the real
rig"). The eighth and the ninth sample ran with them; the skill reached its
goal in 1 of these 2. The tenth sample ran with them and with the plate
wall of the demo video; the skill has reached its goal in 2 of all 10 samples.

After the tenth sample, the scene was measured against the picture the rig's
own D455 recorded in RPent's run (see "The simulated rig against the real
rig"). `test_d455_shows_the_scene_where_the_rigs_picture_shows_it` followed 20
points of that picture through the compiled `d455` camera down to the table.
The eleventh sample ran on that scene: Pi0.5 went to the blue plate and not
to a cup. One sample does not show whether that is the scene or the sampling.

After the thirteenth sample, the same picture was measured again with the
arms' own points in it as the anchor (see "The simulated rig against the
real rig"): the camera got the field of a D455 and the pose that fits 29
points, the table top came down from 0.32 m to 0.20 m, the tool point went
to the flange, and basket, cups, box and the table's edges moved by 0.05 m
to 0.20 m. The test now follows the compiled scene's points through the
compiled camera into the picture and compares them there, in pixels. Put
back one at a time on a copy of the tree, each of these eight fails a test:
the table top at 0.32 m, the tool point between the pads, the field of 54
degrees, the camera's earlier pose, the table's left end, its far edge, the
box's place and the basket's place (8 scenarios, 8 caught). The fourteenth
Pi0.5 sample ran on this scene (see "Runs on the Radeon 8060S").

After the ninth sample, the hold of the blue plate was measured on the CPU
through RLinf's drivers: the right gripper closed on the plate's rim and the
arm was sent 0.10 m up. With the wall a quarter of an ellipse the plate hung
20 degrees from level at the pose of the fourth sample's last closing and 29
degrees with the tool straight down. The wall now follows the plate's
silhouette in the video (see "The simulated rig against the real rig"); with
the pads along that wall the plate hangs 3 to 5 degrees, and the closed
gripper reports an opening of 13 to 14 mm, where the lowest 1 % of the
openings Pi0.5 was trained on are at 10.5 mm. Both checks are tests now
(`test_plates_have_the_round_wall_of_the_plates_in_the_video`,
`test_pads_along_the_plates_wall_lift_the_plate_level`). In the tenth sample,
the first with this wall, Pi0.5 did not close the gripper on the plate.

After the twelfth sample the plates' wall was measured again, in three views
of the video with the ellipse of the rim drawn in each (row "Wall of the
plates" above). The wall of the tenth to the twelfth sample was read at one
end of the plate in one frame; the plates' wall is round and steeper, up to
8 mm further out, and the plate is 33 mm high, not 31 mm. With the tool 5
degrees from straight down the lifted plate now hangs 27 degrees where it
hung 34 degrees, against 28 degrees on the rig. The thirteenth sample is the
only one that ran with this wall.

An earlier version of this text said that the demo video shows the right
gripper holding the lifted plate level. That was read from one filmed frame,
at 1.6 s, in which the plate is leaving the table. The rig's own
picture at 7.0 s shows the plate hanging 28 degrees from level in the right
gripper; with the tool 15 and 5 degrees from straight down the simulated
plate hangs 25 and 34 degrees.

### Not working or not tested

- `"precision": "fp16"` in the `dual_franka` preset of RPent's Pi0.5 server:
  the first prediction fails with `mat1 and mat2 must have the same dtype,
  but got Float and Half`. The runs above use RPent's own precision
  (bfloat16 for Gemma and SigLIP, float32 for the norms and the heads).
- The skills `vla_handoff` and `vla_left_place`, SAM 3
  against the simulated cameras, and RPent's planner with the full task have
  not been run against the simulated rig.
- The rows marked "Open" in "The simulated rig against the real rig": the
  arms trip no collision reflex, and the arms' clock is late in 0.3 % of its
  steps while Pi0.5 runs on the same Radeon.
- The time of one Pi0.5 prediction alone has not been measured. The recipe of
  [pi05-pytorch-fast](https://github.com/ThomasGmeinder/pi05-pytorch-fast)
  (whole-model `torch.compile` for LeRobot's `PI05Policy`) has not been
  applied to RLinf's model class.

---

AMD, the AMD Arrow logo, Ryzen, Radeon, ROCm and combinations thereof are
trademarks of Advanced Micro Devices, Inc.
