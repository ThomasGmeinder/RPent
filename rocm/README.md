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
  cameras and the calibration files.
- [`world.toml`](dual_franka_sim/world.toml) holds the scene: the positions of
  the arms, the table, the objects, the cameras and the light. Values that
  RPent does not document for the authors' rig are marked there as estimates.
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

### From the simulated rig to the real rig

- The robot configuration: in a copy of [`robot.yaml`](dual_franka_sim/robot.yaml),
  `robot.arms.<side>.ip`, `robot.arms.<side>.gripper.connection`, the camera
  entries (serial number, and the type RPent's example gives) and
  `perception.calibration` get the values of the real rig. No other key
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

### Tests that need no GPU

85 scenarios, 85 pass, 0 fail.

| Test | Scenarios | Command, from RPent's directory |
|---|---|---|
| [`test_check_no_nvidia.sh`](test_check_no_nvidia.sh) | 16 | `bash rocm/test_check_no_nvidia.sh` |
| [`test_sam3_reference_server.py`](test_sam3_reference_server.py), with a stand-in for the SAM 3 worker | 17 | `.venv-dual-franka/bin/python -m pytest rocm/test_sam3_reference_server.py -p no:cacheprovider` |
| [`test_pi05_checkpoint_layout.py`](test_pi05_checkpoint_layout.py) | 3 | `.venv-dual-franka/bin/python -m pytest rocm/test_pi05_checkpoint_layout.py -p no:cacheprovider` |
| [`dual_franka_sim/`](dual_franka_sim/) (`test_world.py`, `test_robotiq_modbus.py`, `test_robot_config.py`), with RLinf's `FrankyArm` and `RobotiqGripper` as the clients and the cameras rendered on the CPU | 33 | `.venv-dual-franka/bin/python -m pytest rocm/dual_franka_sim/ -p no:cacheprovider` |
| [`duobench/test_run.sh`](duobench/test_run.sh) | 16 | `bash rocm/duobench/test_run.sh` |

`check_no_nvidia.sh` passes for `.venv-dual-franka` and for
`.venv-dual-franka-sim`.

### Runs on the Radeon 8060S

| Run | Result |
|---|---|
| SAM 3 server with the real worker (`smoke_sam3.py`) | 3 text prompts, 3 found; the point prompt is refused. 0.159 s for a repeated prompt; 19.6 s and 15.8 s for a prompt that builds the model. The worker held 8078 MiB of host memory at its peak |
| DuoBench `transfer_gate`, 10 episodes, seeds 1 to 10 | 1 completed handover (seed 7), 9 not completed. Details and the video: [`duobench/README.md`](duobench/README.md) |
| Simulated rig, cameras on the Radeon | 15.0 frames per second for each of the four cameras; 0 of 2001 steps of the arms' 1 kHz clock late, over 2 s. On the CPU the cameras give 5 to 8 frames per second |
| RPent's manual call `move_delta`, left arm, 10 mm (no model, cameras on the CPU) | Exit status 0. The arm moved 8.2 mm; RPent reported `final_error_m` 0.0020. RPent stored the pictures of the four cameras and the depth of `d455` |
| Loading the published Pi0.5 checkpoint in RPent's server | Fails on this host. The process held 13.6 GiB when the model was built and 21.5 GiB after the file was read, and passed the limit of 25 GiB in RLinf's key conversion. Without a limit it filled the memory and the swap of the host |
| Loading the converted checkpoint (`pi05_checkpoint_layout.py`) | Conversion: 27.6 s wall clock, 11.3 GiB peak, 6.95 GB written. The server is ready after 21.3 s with a peak of 19.8 GiB of host memory. 7.5 GiB of VRAM were in use with the server and the four camera renderers |
| RPent's manual call `vla_right_grasp` with Pi0.5, first sample, tool frame at Franka's default | Exit status 0; 20 predictions, 400 actions, all finite; 94.5 s wall clock. The skill did not reach its goal (`ok: False`): the right gripper stopped about 10 cm above the blue plate and did not close. No object moved. In this run the arms reported a tool frame turned 135 degrees about the tool axis against the one Pi0.5 was trained on: 9 of the 12 orientation values of the first state lay outside the range of the training states (`id_0/norm_stats.json` of the checkpoint), and RLinf applies the model's steps in that frame |
| `vla_right_grasp`, second sample, with the tool frame and the gripper mounting fitted ([`world.toml`](dual_franka_sim/world.toml), `[gripper]`) | Exit status 0; 20 predictions, 400 actions; 77.5 s for the skill. All 20 values of the first state lay inside the range of the training states. The right arm brought the gripper to the rim of the blue plate (tool point 0.048 m above the table top). The skill did not reach its goal (`ok: False`): the lowest gripper action of Pi0.5 for the right arm was -0.277, and RLinf closes the gripper at -0.5 or below, so the gripper stayed open. No object moved. The plates of this run and of the first were flat |
| `vla_right_grasp`, third sample, with deep plates as in the demo video | Exit status 0; 20 predictions, 400 actions; 77.9 s for the skill. Pi0.5 closed the right gripper once, at step 133 of 400, with the tool point 0.144 m above the table top and no plate between the fingers, and opened it again. At the end the open fingers stood on both sides of the blue plate's rim, the tool point 0.073 m above the table top. The skill did not reach its goal (`ok: False`); no object moved |

### Not working or not tested

- `"precision": "fp16"` in the `dual_franka` preset of RPent's Pi0.5 server:
  the first prediction fails with `mat1 and mat2 must have the same dtype,
  but got Float and Half`. The runs above use RPent's own precision
  (bfloat16 for Gemma and SigLIP, float32 for the norms and the heads).
- A successful grasp, the skills `vla_handoff` and `vla_left_place`, SAM 3
  against the simulated cameras, and RPent's planner with the full task have
  not been run against the simulated rig.
- The time of one Pi0.5 prediction alone has not been measured. The recipe of
  [pi05-pytorch-fast](https://github.com/ThomasGmeinder/pi05-pytorch-fast)
  (whole-model `torch.compile` for LeRobot's `PI05Policy`) has not been
  applied to RLinf's model class.

---

AMD, the AMD Arrow logo, Ryzen, Radeon, ROCm and combinations thereof are
trademarks of Advanced Micro Devices, Inc.
