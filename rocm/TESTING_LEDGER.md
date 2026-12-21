# Testing ledger

History of what was tested in this folder on an AMD Ryzen™ AI Max+ PRO 395
(Radeon 8060S, `gfx1151`), in the order it happened. One row per test, run or
finding, with the fix and the test that guards it. The lessons are in
[`RESEARCH.md`](RESEARCH.md); every measurement and its source are in
[`README.md`](README.md). State: commit `60227f6`, 21 December 2026.

## Totals

| What | Scenarios | Pass | Fail |
|---|---|---|---|
| Tests without a GPU (five suites, commands in [`README.md`](README.md), "Tested") | 117 | 117 | 0 |
| of these `dual_franka_sim/`, last run at `60227f6` | 65 | 65 | 0 |
| `vla_right_grasp` with Pi0.5 on the Radeon, `ok: True` by RPent's stop rule | 13 | 3 | 10 |
| `vla_handoff` (the rule ended it with an empty gripper) | 1 | 1 | 0 |
| `vla_left_place` | 1 | 0 | 1 |
| DuoBench `transfer_gate`, seeds 1 to 10 | 10 | 1 | 9 |
| RPent's planner with the task of the demo video | not run | | |

## Ledger

"Sample n" is the n-th run of RPent's manual call `vla_right_grasp` with
Pi0.5 on the Radeon against the simulated rig; a sample has 400 actions at
most and takes about 80 s.

| No. | Date | Tested or found | Result | Fix, commit | Guarding test |
|---|---|---|---|---|---|
| <a id="l01"></a>L01 | 20 Dec | Packages of RPent's `dual_franka` robot on ROCm 10.2.0 | The resolver pulled NVIDIA wheels | Overrides and excludes, `0952c04` | `test_check_no_nvidia.sh` (16) |
| <a id="l02"></a>L02 | 20 Dec | RPent's `sam3.segment` served by the SO-101 workshop's SAM 3 | 3 text prompts, 3 found; 0.159 s for a repeated prompt | `db87b7f` | `test_sam3_reference_server.py` (17) |
| <a id="l03"></a>L03 | 20 Dec | A scripted two-arm lift in MuJoCo | Not what was asked for: it replaced the policy model | Removed, `5124609` | none |
| <a id="l04"></a>L04 | 20 Dec | DuoBench `transfer_gate` with the Pi0.5 weights of its authors | 1 of 10 handovers completed (seed 7) | `89803f1` | `duobench/test_run.sh` (16) |
| <a id="l05"></a>L05 | 20 Dec | Simulated rig that RLinf's `FrankyArm`, `RobotiqGripper` and camera classes operate | `move_delta` of 10 mm moved the left arm 8.2 mm; four cameras at 15.0 frames per second on the Radeon. A script named `operator.py` had replaced Python's `operator` module | `e679eec` | `dual_franka_sim/`, `test_no_file_here_hides_a_module_of_pythons_library` |
| <a id="l06"></a>L06 | 20 Dec | Loading the published Pi0.5 checkpoint in RPent's server | Passed 25 GiB of host memory; the first start filled memory and swap | Checkpoint stored in RLinf's layout: 19.8 GiB at its peak, ready after 21.3 s, `d3332cf` | `test_pi05_checkpoint_layout.py` (3) |
| <a id="l07"></a>L07 | 20 Dec | Sample 1 | `ok: False`. The gripper stopped 10 cm above the plate. The arms reported a tool frame turned 135 degrees against the training states | Tool frame fitted, `75c13b7` | `test_arms_report_the_tool_frame_pi05_was_trained_on` |
| <a id="l08"></a>L08 | 20 Dec | Sample 2 | `ok: False`. The gripper reached the plate's rim and stayed open. The plates were flat; the video shows deep plates | Deep plates, `e829947` | `test_plates_have_the_round_wall_of_the_plates_in_the_video` |
| <a id="l09"></a>L09 | 20 Dec | Sample 3, then the arm's motion on the CPU (4 scenarios, 4 pass) | `ok: False`. One closing in the air. The arm went where Pi0.5 sent it. The wrist cameras were pinhole cameras of 90 degrees | Fisheye wrist cameras, plate wall of 2.5 mm, recorded light, `68264a6` | `test_fisheye_map_is_equidistant` |
| <a id="l10"></a>L10 | 20 Dec | Sample 4, then the lift on the CPU | `ok: False`. 13 closings, 16 mm of lift. The plate weighed 1.706 kg where the scene states 0.12 kg | Mass of the visible mesh removed, `178703c` | `test_objects_weigh_what_their_kind_states`, `test_right_arm_lifts_the_blue_plate_by_its_rim` |
| <a id="l11"></a>L11 | 20 Dec | Sample 5 | `ok: True` after 176 actions; the plate was lifted 154 mm and held | | |
| <a id="l12"></a>L12 | 20 Dec | Simulated Robotiq against its manual; samples 6 and 7 | The fingers pressed with 19 N, the gripper's with 79 N. A drive was written for them: both samples `ok: False`, Pi0.5 opened the gripper after the lift. The drive was control logic | Parameters of the gripper model only, `115f988`, `8f3a2d1` | `test_robotiq_model.py` (7), `test_robotiq_modbus.py` (7) |
| <a id="l13"></a>L13 | 20 Dec | `base` camera, blue plate and table against photos, video and training states | Camera and plate moved; table top set to 0.32 m (wrong, see [L22](#l22)) | `c4b6d77`, `ea493c3`, `db2c475` | `test_blue_plate_lies_off_the_corner_of_the_basket_as_in_the_video` |
| <a id="l14"></a>L14 | 21 Dec | Sample 8 | `ok: True` after 338 actions; the plate was lifted 125 mm and held | | |
| <a id="l15"></a>L15 | 21 Dec | Sample 9, then the hold of the plate on the CPU | `ok: False`. The plate came up 11 mm, tilted. On the CPU it hung 20 to 29 degrees from level | Plate wall after the video's silhouette, `042915c` | `test_pads_along_the_plates_wall_lift_the_plate_level` |
| <a id="l16"></a>L16 | 21 Dec | Sample 10, then the scene against the picture the rig's D455 recorded | `ok: False`. Pi0.5 went to the blue cup. Cups, basket, box and table edge stood elsewhere than on the rig | Scene measured in that picture, `57fb52c` | `test_d455_shows_the_scene_where_the_rigs_picture_shows_it` |
| <a id="l17"></a>L17 | 21 Dec | Sample 11, chain `vla_right_grasp`, `vla_handoff`, `vla_left_place` | `ok: True`, `ok: True`, `ok: False`. The plate was in no gripper when the two rules ended their skills: the rules read the gripper and the tool point, not the plate | | |
| <a id="l18"></a>L18 | 21 Dec | Stored states of samples 8 to 12: why the plate comes down | 20 grasps; 18 ended because the fingers opened, 1 because the plate slipped, 1 lasted. Every state value Pi0.5 received lay inside its training range | `d78820f` (record) | |
| <a id="l19"></a>L19 | 21 Dec | Speed of the arms; sample 12 | The arm followed at 0.125 m/s at most; the video shows 0.20 m/s. With the compliance of RLinf's rig configurations: 0.241 m/s. Sample 12 `ok: False`, 3 lifts of 36 to 63 mm | `72d4abd` | `test_compliance_is_the_one_of_rlinfs_dual_franka_rig_configurations`, `test_right_arm_rises_as_fast_as_the_rig_in_the_video` |
| <a id="l20"></a>L20 | 21 Dec | Plates and bowls measured in three views of the video; sample 13 | The wall was 13 degrees too shallow. Sample 13 `ok: False`: 6 closings on the rim, lifts of 47 and 54 mm; the tool point travelled 1.43 m to a plate 0.57 m away | `97b9a58`, `4c4ec8f` | `test_bowls_have_the_size_and_the_round_wall_of_the_bowl_in_the_video` |
| <a id="l21"></a>L21 | 21 Dec | Sample 13 beside the demo video; `base` camera | The rig's calibration file of `base_camera` lies in RPent's tests. The simulated camera stood 0.13 m from it and looked 34 degrees off its line of sight | Pose of the calibration file, `bb88c45` | `test_base_camera_has_the_pose_of_the_rigs_calibration` |
| <a id="l22"></a>L22 | 21 Dec | Table height, three measurements | 0.199 m, 0.19 to 0.23 m and 0.18 m above the arms' bases; the simulated table stood at 0.32 m, and the tool point of 0.155 m was fitted together with it | See [L26](#l26) | |
| <a id="l23"></a>L23 | 21 Dec | Timing of the control | RLinf's environment step: 104.9 ms median, 106.0 ms at most (200 steps, CPU). Sample 13: 751 of 124954 steps of the arms' 1 kHz clock late, pictures 20 to 80 ms old. Under Pi0.5 the arm moves at most 0.105 m/s | None needed; the arm's speed is open | `test_arms_keep_their_1_khz_clock` |
| <a id="l24"></a>L24 | 21 Dec | Wrist picture against Lumos's page and Lumos's own recording | The picture ended 75 degrees from the lens's axis where the lens reaches 100, and the renderer cut the gripper's body open. Samples 4 to 13 ran with it | Whole field from five pictures, near plane 5 mm, `02cbc33`; still 15.0 frames per second per camera on the Radeon | `test_wrist_camera_delivers_the_picture_of_the_lumos_fisheye` |
| <a id="l25"></a>L25 | 21 Dec | The rig's D455 calibration file in RPent's tests against the picture the rig's D455 recorded in the demo | The file is not the pose of that picture: from its place no direction shows the arms' own points, the table's edges and the basket's rim closer than 25 px; with the place free the fit is 4.7 px, 0.49 m from the file. The simulated `d455` had a fitted field of 54 degrees; a D455 at 640 x 480 has 63.7 | Camera with the D455's field at the pose of the fit, `60227f6` | `test_d455_shows_the_scene_where_the_rigs_picture_shows_it`, `test_world_names_every_calibration_file_of_the_rig` |
| <a id="l26"></a>L26 | 21 Dec | Table top and tool point ([L22](#l22)) | With the table top at 0.20 m and the tool point at the flange, the right arm reports 0.322 m with its gripper standing on the table; the training states' 1 % quantile is 0.336 m. It reports 0.442 m with the table top back at 0.32 m and 0.211 m with the tool point back between the pads. The tool point is an estimate: no source gives it | `60227f6` | `test_right_gripper_on_the_table_reports_the_lowest_height_pi05_was_trained_on`, `test_tool_point_is_the_configured_distance_from_the_flange` |
| <a id="l27"></a>L27 | 21 Dec | Scene against the same picture, through the camera of [L25](#l25) | The basket and the blue plate stood 0.09 m, the cups 0.05 m and the cardboard box 0.20 m from where the picture has them; the table reached 0.20 m too far on the left arm's side. Eight differences put back one at a time on a copy of the tree: 8 caught | Places set from the picture, `60227f6` | `test_d455_shows_the_scene_where_the_rigs_picture_shows_it` |
| <a id="l28"></a>L28 | 21 Dec | Sample 14, the first on the scene of [L21](#l21) and [L24](#l24) to [L27](#l27) | `ok: False`. The right gripper never closed and the right flange came no nearer than 0.59 m to the blue plate. Pi0.5 moved the left arm 0.42 m, out of the range of its training states, into the cardboard box at the green bowl, and pushed the box 67 mm. In samples 8 to 13 the right gripper closed in 6 of 6. Four inputs of Pi0.5 differ from sample 13 at once, so the sample does not name the one it followed | | |
| <a id="l29"></a>L29 | 21 Dec | Direction of `base_camera` in the calibration file ([L21](#l21)) against a photo of the camera from the side (`dual-franka-deploy.jpg`) | The housing's faces stand 34 and 62 degrees from the horizontal: the camera looks 28 to 34 degrees below the horizontal, read to 8 degrees; the file says 25.1, the camera of samples 8 to 13 looked 59 | None needed | |
| <a id="l30"></a>L30 | 21 Dec | Diagnostic run: four samples of `vla_right_grasp`, the scene of sample 14 unchanged (A) and with one group of values of sample 13 put back each (B `base_camera` on the work area, C objects and table edges, D table at 0.32 m with the tool point at 0.155 m); `~/rpent-sim-runs/diag-1/` | 4 scenarios, 0 `ok: True`, 4 `ok: False`. Right pads nearest to the plate: A 0.250 m, B 0.063 m (closed in 151 of 818 rows, plate lifted 34 mm), C 0.251 m, D 0.177 m. With the file's direction of `base_camera` the gripper came within 0.15 m of the plate in 0 of 4 samples (14, A, C, D), with the camera on the work area in 6 of 7 (8 to 13, B); Fisher's exact test, p = 0.015. The left arm's dive of sample 14 did not repeat in A | Direction of `base_camera` put back on the work area and marked as an estimate; its place stays the file's | `test_base_camera_stands_at_the_place_of_the_rigs_calibration`, `test_depth_and_calibration_locate_the_blue_plate[base]` |
| <a id="l31"></a>L31 | 21 Dec | The right arm's wandering in run B of [L30](#l30), from the stored states and results, on the CPU | The flange travelled 2.23 m for a plate 0.68 m away. The range of Pi0.5's targets and the range each tool point covered agree within 14 mm on 6 of 6 axes (17 mm in A): the arms follow, the wandering is in the targets. RLinf's `eval` mode is a Euler sampler of 5 steps from random noise; `noise_level` and `flow_sde` of RPent's preset are not used in it (`openpi/tasks/eval.py`, `openpi/env_io.py`). The 20 values of the state after `reset` lie within 2 standard deviations of the training mean, 20 of 20. Pi0.5 gets the middle 480 x 480 of each frame at 224 x 224 | None; cause of the targets not measured | |
| <a id="l32"></a>L32 | 21 Dec | A pass-through between RPent's manual call and RPent's two servers that stores every prediction, action and robot state with its time (`~/rpent-sim-runs/log-1/`), run on the CPU with a stand-in for the model | 2 predictions, 40 actions and 44 robot states stored; the stand-in's targets and the tool point reported after each action agree to 0.0 mm. One action took 0.188 s at the median (0.157 s for `env.chunk_step`; 0.187 s in the README's row "Rate of RPent's skill loop"); 20 actions therefore take 3.8 s of the 4.0 s per prediction of the Pi0.5 samples, which leaves about 0.3 s for a prediction. This is derived; the time of a prediction on the Radeon is not measured | Not run on the Radeon | |
| <a id="l33"></a>L33 | 21 Dec | The 20 state values Pi0.5 receives, on the stored runs of [L30](#l30) and [L32](#l32), on the CPU | Accurate: for the joint angles an arm reports, its reported tool pose is the flange pose of Franka's published Denavit-Hartenberg parameters of the FR3, turned 90.00 degrees about the flange axis (20 poses of 5 runs, 0.00 mm, 0.000 degrees); the 20 values sent to Pi0.5 equal the values rebuilt from MuJoCo's positions (2 requests at the reset pose: 0.00 mm, 0.00000; end states of runs A and B against the recorded row of the same moment: 0.22 mm and 0.49 mm). Against the training states' statistics, run B (782 rows): 19 of 20 values have at most 2 % of the rows outside the 1 % and 99 % quantiles; the right opening lies below in 2.3 % (empty gripper closed, 8.7 mm against 10.3 mm). Not aligned: with the open right gripper standing on the table top, 6 degrees from straight down, the arm reports z = 0.362 m; 1 % of the training states lie below 0.336 m. The right tool's lean over run B is 18.5 degrees (root mean square), over the training states 34.2 | None. The rig's tool frame (`F_T_EE`) and the table's height to better than 0.03 m are not published; 0.026 m of tool length or of table height would close the 26 mm | |

## Open

- Why Pi0.5's targets wander ([L31](#l31)): the targets of the single
  actions, the time of a prediction on the Radeon and how far Pi0.5's
  answers to one unchanged input lie apart are not stored by any run. The
  logged run of [L32](#l32) stores them.
- The direction of `base_camera`: the rig's file and a photo give 25 to 34
  degrees below the horizontal, Pi0.5 goes to the plate only with 59
  ([L29](#l29), [L30](#l30)). No picture of that camera is published.
- The focal length of the D455's picture is taken from the camera's data; the
  picture alone fits better with a longer one, which puts the scene 0.13 m
  nearer the arms ([L25](#l25)).
- The arm's speed under Pi0.5 ([L23](#l23)); the rate of RPent's loop on the
  rig is not published.
- `vla_handoff` and `vla_left_place` with the plate in a gripper, SAM 3
  against the simulated cameras, and RPent's planner with the full task.
- `"precision": "fp16"` fails in RPent's Pi0.5 server; the runs use bfloat16.
