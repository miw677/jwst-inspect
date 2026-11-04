"""Learned next-viewpoint chooser over the Scripted controller (G3-07).

The chooser replaces only the Total NBV goal choice (NBVPlanner.select_and_lock_goal). Flight control, safety,
abort and every replanning trigger stay the team's Scripted law and NBVPlanner rules. Read in order: features
(the candidate description shared by training and flight), surrogate (the decision-level training model calibrated
to the runtime), policy, ppo (training with resumable checkpoints), estimated_state, planner (flight inference).
"""
