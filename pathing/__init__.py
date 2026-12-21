"""Scripted demonstrations that record like ``sim-record``.

A plan is a list of stages in an object's own frame: a height, a yaw, and a jaw
opening, planted on a brick or a bin when the episode is drawn. ``play`` sends
those poses to the env one row at a time and writes an episode only when the
task latches success. ``editor`` is the page that authors the plans.
"""
