import Phase2ZeroForgetting
open Phase2ZeroForgetting

-- Falsified Negative Control 1: Claiming plateau extinguishes already in 10 un-gated steps (MUST BE REJECTED!)
theorem bad_extinction_10_steps :
    ungatedDecaySteps 10 SCALE = 0 := by
  decide
