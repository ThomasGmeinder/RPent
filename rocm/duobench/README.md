# DuoBench `transfer_gate` with Pi0.5 on an AMD Ryzen™ AI APU

Two Franka Research 3 arms in MuJoCo hand a box through a hoop: the DuoBench
task `transfer_gate`. The policy is Pi0.5 with the weights
`RobotControlStack/duobench-pi05-sim`, run through the evaluation loop of
DuoBench's authors (`python -m vlagents run-eval`). torch is
`2.14.0+rocm10.2.0`, the build for AMD ROCm™ 10.2.0.

## Video

https://github.com/user-attachments/assets/19762cd5-aabe-4756-b23d-ee39ca6e794f

The video is the episode with seed 7 of the run below: the head camera on
top, the left and the right wrist camera below. The right arm picks the box
up (2.8 s) and passes it through the hoop (4.9 s); the left arm grabs it
(13.0 s) and places it on the green mat (17.2 s). The same video is stored
here as `transfer_gate_seed7.mp4`.

## Run

```bash
EPISODES=10 SEED=1 OUT=$HOME/duobench-runs/run-4 bash rocm/duobench/run.sh
```

`run.sh` lists its settings in its first lines. It needs two environments,
because `rcs-core` requires `gymnasium~=0.29.1` and LeRobot requires
`gymnasium>=1.1.1`: `.venv-duobench-sim` with the packages of `sim.txt`, and
`.venv-duobench-policy` with the packages of `policy.txt`.
`bash rocm/duobench/test_run.sh` tests the launcher and starts nothing on the
GPU.

## Result

Measured on 20 December 2026 on an HP Z2 Mini G1a with a Radeon 8060S
(`gfx1151`), ROCm 10.2.0, kernel 7.0.0-44 and the driver `amdgpu-dkms` 7.2.3.

- 10 episodes, seeds 1 to 10, 523 steps each: 1 completed handover (seed 7),
  9 not completed. Of the 9, three reached stage 3 of 4 (seeds 2, 5 and 9),
  one reached stage 2 (seed 3), and five stayed at stage 0.
- The model card of the weights gives 23.3 % over 300 rollouts; 10 episodes
  are too few to compare with it.
- Wall-clock time: 460 s for the first episode, which includes loading the
  weights and `torch.compile`, and about 51 s for each later episode.

## Improving the result and moving to the real robot

Nothing in this chapter was run here. Every figure in it is from the source
linked beside it, except where it says "here" or "derived".

### Where the policy fails

- 1 of 10 agrees with what DuoBench's authors measured for these weights:
  23.3 % over 300 rollouts. At that rate 28 of 100 runs of 10 episodes end
  with no or one completed handover (binomial distribution). The run here
  uses the authors' setting of 30 actions per call of the model.
- The stage that fails is the first one, "pick up the box": five of the 10
  episodes here never left stage 0, and the authors give this stage a pass
  rate of 0.49 ([project page](https://duobench.github.io/)).
- The task allows more with the same 50 demonstrations: the authors' ACT
  weights, trained on `transfer_gate` alone, complete 42.7 % of 300 rollouts.

### In simulation

1. Measure every change on 300 episodes (seeds 0 to 299, as the authors do);
   10 episodes cannot show a difference. 300 episodes take about 4.4 hours
   here (derived: 460 s + 299 x 51 s).
2. Train Pi0.5 on more demonstrations. The weights saw 50 per task, which
   the [paper](https://arxiv.org/abs/2606.11901) calls a low-data regime.
   `examples/teleop/franka.py` of RCS records more in simulation, and
   `python -m duobench replay` renders recorded episodes again with other
   colours, lighting and backgrounds; the authors did not use the replay for
   their weights.
3. Continue the training with reinforcement learning in simulation. RLinf's
   [πRL](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/pi0.html)
   does this for Pi0.5 with PPO and reports 40.1 % to 90.9 % on ManiSkill3
   and 77.1 % to 97.9 % on LIBERO. DuoBench's reward (stage / 4 at every
   step) fits it. RLinf has no DuoBench environment and loads Pi0.5 through
   openpi, while these weights are in LeRobot's format, so this step starts
   with an environment adapter for RLinf.

### On the real robot

The model card of the weights says: "Trained on simulation data only; not
meant for the real robot." The authors trained on recordings of the real
robot for their real results. They published neither those weights nor real
recordings of `transfer_gate`; its hoop, box and mat are 3D-printable.

- Rig (paper and the RCS scripts): a Franka Research 3 Duo, two Robotiq
  grippers, a ZED Mini as `head` camera, two RealSense D405 as wrist cameras.
- Control PC: `rcs-fr3` (libfranka 0.20.3), `rcs-realsense` (Python 3.11,
  because `pyrealsense2` 2.55.1 has no wheel for 3.12) and
  [`rcs-zed`](https://robotcontrolstack.org/extensions/rcs_zed.html), which
  needs an NVIDIA GPU with CUDA 12.8. Franka recommends a PREEMPT_RT kernel.
- Policy PC: the HP Z2 Mini G1a of this run. `examples/inference/franka.py` of RCS
  reaches the policy server over the network (`vlagents_host`); it pins
  vlagents 0.3.0, and the environments here have 0.1.0.

1. Record about 50 demonstrations on the own rig (the authors used a VR
   headset with IRIS) and convert them with `python -m rcs lerobot-convert`.
   The authors do not claim that weights trained on their recordings work on
   another rig.
2. Train on the simulation and the real recordings together. In the DuoBench
   paper this lifted Pi0.5 on the real Transfer-Cube from 40 % to 53 % (15
   rollouts each), while the mean of its four real tasks stayed at 15 %. A
   [co-training study](https://arxiv.org/abs/2503.24361) reports 45.3 % with
   real data alone and 83.2 % with simulation data added (mean of six tasks),
   given many simulation demonstrations and similar camera views.
3. Run `examples/inference/franka.py` with an operator at the emergency stop.
4. Improve on the robot. A
   [report on Pi0.5 for a two-arm handover](https://dream-machines.eu/blog/pi05-fine-tuning)
   measured 28 % to 88 % from 240 rollouts with human corrections, and 76 % to
   93 % from the settings of
   [real-time chunking](https://huggingface.co/docs/lerobot/rtc) alone. RLinf
   documents the correction loop for two Franka arms as
   [HG-DAgger](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/dual_franka_pico_dagger.html).

### Compute for a fine-tuning of Pi0.5

Derived from the weights file and the training settings, not measured. TOPS
are 10^12 operations per second; here they are floating-point operations
(`bfloat16`), one multiply and one add per weight and token.

- One training sample costs about 1.9 x 10^13 operations: a forward pass of
  4.7 x 10^12, times 4 for the backward pass and gradient checkpointing. 82 %
  of the forward pass is the language model (1,982 million weights, 968
  tokens: 3 cameras x 256 image tokens and 200 text tokens).
- The total is fixed by the recipe; the TOPS follow from the time allowed:

| Recipe | Steps x batch size | Operations | TOPS, 1 day | TOPS, 1 week |
| --- | --- | --- | --- | --- |
| DuoBench authors ([model card](https://huggingface.co/RobotControlStack/duobench-pi05-sim)) | 40,000 x 16 | 1.2 x 10^19 | 139 | 20 |
| [LeRobot's guide](https://huggingface.co/docs/lerobot/pi05), LIBERO | 30,000 x 64 | 3.6 x 10^19 | 417 | 60 |
| [Report](https://dream-machines.eu/blog/pi05-fine-tuning), 21 hours of data | 30,000 x 256 | 1.4 x 10^20 | 1,666 | 238 |

- These are delivered operations. A chip's rated peak must be higher, and an
  NPU's TOPS rating counts 8-bit integer inference, which is not comparable.
  The training throughput of the Radeon 8060S is not measured.
