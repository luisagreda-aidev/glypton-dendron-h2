import DeltaNetHouseholder
open DeltaNetHouseholder

-- Falsified Negative Control 2: Claiming β = 1/2 yields a negative sign-flip eigenvalue (MUST BE REJECTED!)
theorem bad_sign_flip_beta_half :
    (10 - 5 < (0 : Int)) := by
  omega
