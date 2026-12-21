# Later improvements

Nothing in here is applied to the run that is training now.

## Hold the nudge after the jaw shuts

The gate in `grasp_residual/model.py` (`_ensemble_gate`) turns on near the bottom of a descent and turns off as soon as the newest chunk is a lift. A lift starts at the current height and goes up, so the drop test fails, and a jaw that is already shut fails the close test (`CLOSING_FROM` wants the chunk to start open). The extra term `shutting & at_close` adds no frames. `at_close` is 3 cm, and the band is already at least `BOTTOM`.

The setpoint then steps back by the whole nudge. The floating hand tracks a twist at 10 rad/s, so a yaw the residual just put on comes back off over a few frames, with the brick in the fingers. `GraspScorer.ready` has already ended the episode, so the search never pays for that.

The gate is also looking at the wrong pose. It compares the fresh chunk's z with the blended command. At coefficient 0.02 the oldest prediction of "now" outweighs the newest: across a full chunk of 100 the newest carries about a seventh of the oldest's weight, and a prediction from about 35 steps ago still has half of it. The hand is tracking that blend. The fresh chunk can say "lift" while the command is still on the brick, or say "grasp" while the command is still high.

A later run should latch the nudge once the hand has entered the grasp band, and keep that latch until the brick is clearly up off the tray. Fade it in and out over a few frames. A hard switch is a step in the mocap target. Judge the band from the command the hand is actually tracking.

The way into the bin is another descent, so the same gate opens on the place. Training never rolls that far, and a nudge fit only to the grasp is free to fire there.

## Charge the score for dropping the brick

`score.py` samples the frame the opening crosses `CLOSE`, then watches `held` for `HOLD` seconds. `held` is any pad contact. One touch clears the vertical gap and, inside `CENTER`, pays `GRIP_BONUS`. The hand can collect that and let go as it lifts.

After the contact window, keep the episode through the start of the lift the policy already commands. If the pads leave the brick, put the vertical gap back and take the grip bonus off. That is the failure the latch above is there to prevent, and it is the one the current number cannot see.

## Scale the noise to the activations that arrive

`noise_scale` divides by the fan-in so one sample moves a layer's pre-activation by about `--sigma` (0.1), which is true when that layer's input has unit RMS. This decoder is not pre-normalized (`pre_norm` is false), and the hidden ReLUs are not unit-scaled either. A probe is well past 0.1 at the output, and `tanh` sits on the rail: ±2 cm, ±4 cm, ±90°.

On the ensemble run through generation 7, probes swung the score by tens of millimeters. One pair on generation 6 was −75 mm and −43 mm. The weights that were kept were a bias of about a millimeter and a fraction of a degree. The first two layers were still at their Xavier init. The search was ranking saturated kicks. The averaged step could only learn a constant offset.

Measure the RMS of the decoder token and of each hidden layer on a real rollout, and set the per-weight scale from that, so a probe stays where `tanh` still has a slope. Until the last layer has left zero, perturb only that layer: 8 × 64 weights and 8 biases. The other weights do not change the action while the last layer is zero, and a population of 8 cannot direct them.

## Pick the checkpoint on seeds the step did not train on

Each generation draws four new seeds, and `residual_best.pt` keeps whichever generation's gain on its own seeds is the largest. Those gains are not the same measurement. Generation 7's +7.9 mm was one seed going from a high miss to a touch. The other three were flat or worse. A resume also starts `best_gain` back at 0, so the next positive draw replaces the file.

Hold out a fixed list, on the order of ten seeds, and roll the updated weights on it at the end of every generation. Write `residual_best.pt` from that mean. Leave the generation's own seeds for the evolution-strategy step only.

## Leave the quaternion alone when the yaw is zero

`_spin_jaw` divides by the quaternion's norm even when `dyaw` is 0. On a saved baseline the frozen ensemble's quaternions sit between about 1.002 and 1.016. That rollout disables the residual and keeps them. An enabled residual whose last layer is still zero normalizes them on every frame, so the two commands differ before any nudge has been learned. Skip the spin when the yaw nudge is zero.
