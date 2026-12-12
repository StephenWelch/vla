# Key Questions
- Generalization to multiple viewpoints
- Failure recovery behavior
  - This should mostly come from DAgger, would be nice to discover w/ RL
- Manipulation in constrained scenarios
  - Repositioning part before grabbing for better affordance, etc.
- Convergence to robust behaviors
  - E.g. turn part upright to minimize risk of falling

# Ablations
For both single-task model training and VLA fine-tuning:
Diversity:
- Resets
- Speed
- Mistakes/corrections included in demonstrations
- Workspace usage
- Symmetry augmentations

Advantage filtering
Advantage conditioning

## Critic
Generalization for OOD:
- Failure scenarios
- Success scenarios
Different prediction targets:
- Pairwise ranking
- Time-to-success
- Success probability

? How should these differ for multi-stage tasks