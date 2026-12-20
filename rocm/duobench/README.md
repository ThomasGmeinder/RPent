# DuoBench `transfer_gate` with Pi0.5 on an AMD GPU

Two Franka Research 3 arms in MuJoCo hand a box through a hoop: the DuoBench
task `transfer_gate`. The policy is Pi0.5 with the weights
`RobotControlStack/duobench-pi05-sim`, run through the evaluation loop of
DuoBench's authors (`python -m vlagents run-eval`). torch is
`2.14.0+rocm10.2.0`; no NVIDIA package is installed.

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
