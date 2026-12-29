import HybridKVCacheScaling
open HybridKVCacheScaling

-- Falsified Negative Control 1: Claiming crossover happens already at L = 72 (MUST BE REJECTED!)
theorem bad_crossover_at_72 :
    totalStateDendron 72 < kvBytesTransformer 72 := by
  unfold totalStateDendron kvBytesDendron kvBytesTransformer o1StateBytes
    recurrentMatrixBytes convDelayRingBytes GLOBAL_LAYERS N_LAYERS DENDRON_LAYERS
    DENDRON_HEADS DENDRON_HEAD_DIM WIDTH FP16_BYTES
  omega
