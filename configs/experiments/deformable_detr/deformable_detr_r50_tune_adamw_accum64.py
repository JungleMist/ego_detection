_base_ = ["./deformable_detr_r50_tune_adamw_4x8.py"]

# The project runner resolves accumulative_counts = 64 / (4 * GPU count).
# Use run-baseline or prepare, then train the generated run config.
effective_batch_size = 64

# Keep the inherited linear LR policy: 2e-4 * 64 / 32 = 4e-4.
# Preparation resolves this using the effective batch, then disables Runner's
# microbatch-only scaling. Clipping and parameter-wise LR multipliers persist.
