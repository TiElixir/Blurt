# arXiv 2608.04048: Recurrent Residual Quantization (RRQ)

Luo, Dong, Cheng, Shen (Intel), submitted 4 August 2026, v1. Read in full in its HTML version on 24 December 2026,
except from Appendix E onwards, which was only searched.

**What it does.** Stores weights as a low-bit base plus quantised residuals, so one file serves several precisions.
Its layout is 2+2+2+2 bits (operating points 2, 4, 6 and 8), group size 128, symmetric, with each stage quantised by
round-to-nearest (RTN). It needs no calibration data. A variant swaps the 2-bit base for a learned one (SignRoundV2).

**What it reports.**
- 8 and 6 bits stay close to 16-bit on six 8B to 14B models. 4-bit depends on the model.
- 2-bit alone is weak. On Llama-3.1-8B the task average falls from 74.52 to 52.85 with RTN, or 63.29 with the learned base.
- Residuals beat direct quantisation only when a few outliers dominate a group. In its own example with a milder
  outlier, residual 4-bit has about twice the error of direct 4-bit.
- An appendix runs prefill at 16-bit and decode at low precision on GSM8K and recovers most of the accuracy.

**What it does not cover.** Loading in stages, time to first token, changing precision partway through an answer,
reusing a KV cache across precisions, or kernels. It lists end-to-end deployment as future work. The prefill/decode
split is the nearest result, but it goes from high to low precision; this project goes from low to high.

**Code.** None released. The abstract says it "will be made publicly available upon publication". The authors'
AutoRound library is public and was used for their fake-quantised models.

**A probable error in the paper.** In Table 5, the 2-bit RRQ (sym) entry for Qwen3-14B (9.38 / 75.22) is identical to
its 4-bit entry, and better than that model's 8-bit accuracy. It looks like a copying mistake, so it is not used here.

**Differences in this project.** 2+2+4 bits rather than 2+2+2+2, group size 64, embeddings and `lm_head` quantised
from 4 bits, and a base scale chosen with the 4-bit stage in mind.
