# AGENTS.md

Rules of the user for every coding agent that works on the port in `rocm/`.
They stand beside RPent's [`AGENTS.md`](../AGENTS.md) and the agent's global
rules.

## Report progress and show a video after every run

A run is one job the agent starts: a test suite, a check on a copy of the
tree, a render, a simulation, a sample of a model, a benchmark. It does not
matter whether it runs on the CPU or on the GPU, or how long it takes.

1. After every run, reply to the user before the next run starts. One turn
   holds one run. Do not chain a second run behind the first.
2. The reply starts with the video of the state that run left:
   - first line: `xdg-open <absolute path of the .mp4>`;
   - second line: the video's small GIF, embedded.
   The video is made from that run's result. Making it is part of the run's
   report, not a run of its own. When the run writes no pictures (a test
   suite), the video shows the changed state, rendered on the CPU. When
   nothing that can be seen has changed since the last video, the reply shows
   the last video and says so in one sentence.
3. Then the progress report, in this order and nothing before it:
   - the run: what it was, with its command;
   - its result: for tests the total, the passes and the failures; for a
     sample of a model what it reached, in figures;
   - one line for each requirement of the active goal: done or not done, with
     the figure that shows it;
   - the next run, and what it is to show.
4. A question to the user, and a request for permission for an expensive run,
   come only after the video and the progress report of the same reply.

## Pictures of the rig as a source

1. A picture of the rig is named as the source of the place of a part only
   after the simulated part was rendered from the side the picture shows it
   from, once for each place that is in question, and the renders stand beside
   the picture. A picture that was only looked at is not named as a source.
2. Before pictures of two recordings go into one measurement, check that they
   show the same part: the same housing and the same bracket. RPent's and
   RLinf's material shows the rig in more than one state; every figure names
   the recording it was read from.

## Temporary pictures and videos

Pictures and videos the agent makes for the user (`.png`, `.jpg`, `.gif`,
`.mp4`) go to `rocm/tmp/`, the videos to `rocm/tmp/sim-videos/`. git ignores
that directory (`rocm/tmp/.gitignore`); nothing in it is committed. Do not
write such files into the directory above RPent.
