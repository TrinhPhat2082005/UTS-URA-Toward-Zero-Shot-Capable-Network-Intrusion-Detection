"""Settings of the explanation layer, as used for the reports in the paper."""
K_VOTE = 5                                       # the reference label is the vote of the 5 nearest precedents
K_NOVELTY = 10                                   # s(q) = mean L2 distance to the 10 nearest precedents

KB_PROFILE = "cicids2018_corrected"              # label mapping and feature definitions of the corrected dataset release
KB_PARTS = ("M", "B", "H1", "H2", "G")           # passage groups sent to the VLM

VLM_MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct"      # bfloat16, greedy decoding
VLM_MAX_NEW_TOKENS = 3072
VLM_MIN_PIXELS = 256 * 28 * 28                   # vision tokens per image are bounded by the image size
VLM_MAX_PIXELS = 768 * 28 * 28
