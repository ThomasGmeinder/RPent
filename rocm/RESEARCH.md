# Research notes

What the work in this folder has taught so far: RPent's `dual_franka` stack
with Pi0.5 on an AMD Ryzen™ AI APU, against a simulated rig that prepares the
bring-up of a real dual-Franka rig. Each lesson links to the rows of
[`TESTING_LEDGER.md`](TESTING_LEDGER.md) it rests on. State: commit `02cbc33`,
21 December 2026.

## The question

Does the published Pi0.5 checkpoint of RPent's demo do the demo's task (blue
plate into the cardboard box) on a simulated copy of the authors' rig? Not
yet: `vla_right_grasp` ended `ok: True` in 3 of 18 samples, and the later
skills have not held the plate. With `base_camera` turned as the rig's
calibration file has it, Pi0.5 did not go to the plate in 4 of 4 samples;
with the camera on the work area it did in 6 of 7
([L28](TESTING_LEDGER.md#l28), [L30](TESTING_LEDGER.md#l30)). Where it goes
to the plate its path wanders, 2.23 m for 0.68 m, and the arms follow the
targets Pi0.5 sends ([L31](TESTING_LEDGER.md#l31)).

## Lessons

### The host

1. **ROCm needs no NVIDIA package.** Resolve an install without installing,
   refuse every package of NVIDIA's stack, and keep a check for it
   ([L01](TESTING_LEDGER.md#l01)).
2. **Count the model files as memory.** The first start of the Pi0.5 server
   exhausted the host; storing the checkpoint in RLinf's layout brought the
   peak from above 25 GiB to 19.8 GiB ([L06](TESTING_LEDGER.md#l06)).
3. **The Radeon carries the rig and the model together.** The four cameras
   render at 15.0 frames per second, and the control is not disturbed: 1 ms
   of jitter on a step of 105 ms, and 0.6 % of the arms' 1 ms steps late
   while Pi0.5 runs ([L23](TESTING_LEDGER.md#l23)). The wrist picture of the
   lens's whole field is measured without Pi0.5 only
   ([L24](TESTING_LEDGER.md#l24)).

### The stack

4. **Run the project's own entry points.** A scripted controller in place of
   the policy model proves nothing about the stack
   ([L03](TESTING_LEDGER.md#l03)). The simulated rig answers the drivers of
   the real rig, so the same commands go to either
   ([L05](TESTING_LEDGER.md#l05)).
5. **`ok: True` is not the task.** RPent's stop rules read the gripper and
   the tool point, not the object; one `vla_right_grasp` and one
   `vla_handoff` ended `ok: True` with an empty gripper. The verdict is read
   from the simulator's object poses ([L17](TESTING_LEDGER.md#l17)).

### The simulated rig

6. **This checkpoint needs its own rig.** RPent's guide says it "is expected
   to generalize poorly to a different setup". After each of these
   differences was removed, Pi0.5 acted differently in the next sample (one
   sample each, so the sampling is not separated from the change): the tool
   frame
   ([L07](TESTING_LEDGER.md#l07)), the plates' shape
   ([L08](TESTING_LEDGER.md#l08)), the wrist cameras
   ([L09](TESTING_LEDGER.md#l09)), the place of the cups
   ([L16](TESTING_LEDGER.md#l16)).
7. **What Pi0.5 sees comes first.** The direction of the `base` camera
   decided whether Pi0.5 went to the plate: 0 of 4 samples with the
   direction of the rig's calibration file, 6 of 7 with the camera on the
   work area ([L21](TESTING_LEDGER.md#l21), [L30](TESTING_LEDGER.md#l30)).
   The wrist picture showed 75 of the lens's 100 degrees
   ([L24](TESTING_LEDGER.md#l24)), and the wrist cameras stood beside the
   gripper's flat face, tilted 21.5 degrees, where the rig's lie beside a
   finger and look along the tool's axis ([L34](TESTING_LEDGER.md#l34)). The states Pi0.5 received were inside
   its training range all along ([L18](TESTING_LEDGER.md#l18)).
8. **Fix physics by parameters, not by control logic.** A drive written for
   the simulated fingers was replaced by parameters of the gripper model
   after Robotiq's manual ([L12](TESTING_LEDGER.md#l12)).
9. **Read every quantity back from the compiled model.** The plate weighed
   1.706 kg where the scene states 0.12 kg, and the arm could not lift it
   ([L10](TESTING_LEDGER.md#l10)). The audit placed the wrist camera
   "parallel to the fingers' opening"; the compiled scene had it at right
   angles to it ([L34](TESTING_LEDGER.md#l34)).
10. **Search the rig's own files before estimating.** The calibration of the
    `base` camera lay in RPent's tests while its pose was being read off
    photos ([L13](TESTING_LEDGER.md#l13), [L21](TESTING_LEDGER.md#l21)). A
    file that is found is checked against the picture it is to explain: the
    `d455` file is not the pose of the demo's picture
    ([L25](TESTING_LEDGER.md#l25)). The `base` file has no picture to check
    it against; its direction went into the scene together with three other
    changes, and it took four more samples to find that it was the one that
    kept Pi0.5 from the plate ([L28](TESTING_LEDGER.md#l28),
    [L30](TESTING_LEDGER.md#l30)). A change to what Pi0.5 sees gets a sample
    of its own.
11. **Measure in one named frame against a known length at the same
    distance, and never fit two unknown lengths to one figure.** That put the
    table 0.12 m too high ([L22](TESTING_LEDGER.md#l22),
    [L26](TESTING_LEDGER.md#l26)) and the plates' wall 13 degrees too
    shallow ([L20](TESTING_LEDGER.md#l20)). A camera fitted to a picture is
    anchored on points whose place is known, the arms' own joints, not on
    the objects it is to place ([L27](TESTING_LEDGER.md#l27)).
12. **A simulated sensor is compared with a recording of the real one**, and
    with every figure of the maker's specification
    ([L24](TESTING_LEDGER.md#l24)).

### Judging the result

13. **Put the run beside the video of the real rig first**, at the same
    speed. Thirteen samples were read in detail before the arm's wandering
    path, 1.43 m to a plate 0.57 m away, was set against the video
    ([L20](TESTING_LEDGER.md#l20), [L21](TESTING_LEDGER.md#l21)).
14. **Pi0.5 is sampled.** One run is not a gain or a fix; the pooled count is
    3 of 18, and no single change has been shown to raise it
    ([L11](TESTING_LEDGER.md#l11), [L14](TESTING_LEDGER.md#l14),
    [L17](TESTING_LEDGER.md#l17)).
15. **Find the cause on the CPU before a run on the Radeon.** The mass, the
    hold of the plate and the arm's speed were each found through RLinf's
    drivers on the CPU, without Pi0.5 ([L10](TESTING_LEDGER.md#l10),
    [L15](TESTING_LEDGER.md#l15), [L19](TESTING_LEDGER.md#l19)).

## Open questions

- Why do Pi0.5's targets wander? The arms follow them, and the states
  Pi0.5 receives are inside its training range; the single targets, the
  time of a prediction on the Radeon and the spread of Pi0.5's answers to
  one unchanged input are not stored by any run yet
  ([L31](TESTING_LEDGER.md#l31), [L32](TESTING_LEDGER.md#l32)). Every
  sample so far got its wrist pictures from the place before
  [L34](TESTING_LEDGER.md#l34): beside the gripper's flat face, tilted
  21.5 degrees. That is not the mount of RLinf's photos; whether it is
  the mount of demo video 03 is not checked
  ([L35](TESTING_LEDGER.md#l35)). No sample has run with the moved
  cameras.
- Which side of the wrist picture is the rig's gripper at? No picture taken
  by a wrist camera of the rig is published ([L34](TESTING_LEDGER.md#l34)).
- Which wrist camera mount did the rig have in demo video 01? RLinf's
  photos show the module beside one finger, demo video 03 beside the
  gripper's flat face; the simulation has the first
  ([L35](TESTING_LEDGER.md#l35)).
- Does the wrist lens follow Lumos's intrinsics file? It maps 8 % fewer
  pixels per radian near the axis than the simulated equidistant lens
  ([L35](TESTING_LEDGER.md#l35)).
- Where does the rig's `base_camera` look? Its calibration file and a photo
  give 25 to 34 degrees below the horizontal; Pi0.5 goes to the plate only
  with 59 ([L29](TESTING_LEDGER.md#l29), [L30](TESTING_LEDGER.md#l30)).
- Why does the arm move at 0.105 m/s under Pi0.5 where the video shows
  0.20 m/s? The rate of RPent's loop on the rig is not published
  ([L23](TESTING_LEDGER.md#l23)).
- How far do rendered pictures carry a checkpoint trained on one laboratory?
  The path the guide names is a fine-tuning on the own rig.
