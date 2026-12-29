import HybridKVCacheScaling
open HybridKVCacheScaling

-- Falsified Negative Control 2: Claiming KV ratio is 1/5 instead of 1/4 (MUST BE REJECTED!)
theorem bad_kv_ratio_one_fifth :
    5 * kvBytesDendron 1024 = kvBytesTransformer 1024 := by
  decide
