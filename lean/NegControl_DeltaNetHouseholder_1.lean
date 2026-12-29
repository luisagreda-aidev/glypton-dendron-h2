import DeltaNetHouseholder
open DeltaNetHouseholder

-- Falsified Negative Control 1: Claiming contraction still holds for β = 3 > 2 (MUST BE REJECTED!)
theorem bad_contraction_beta3 :
    normSq (deltaOp 1 3 [1] [1]) ≤ 1 * 1 * normSq [1] := by
  decide
