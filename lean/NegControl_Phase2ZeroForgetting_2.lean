import Phase2ZeroForgetting
open Phase2ZeroForgetting

-- Falsified Negative Control 2: Claiming positive update decreases target logit (MUST BE REJECTED!)
theorem bad_local_update_direction :
    dot (localRowUpdate [0] [1] 1 1) [1] < dot [0] [1] := by
  decide
